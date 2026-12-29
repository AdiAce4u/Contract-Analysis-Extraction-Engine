"""CLI runner for evaluating baseline and single-pass pipeline runs on CUAD_v1 splits.

Protects the held-out official test split: --split test is refused unless --allow-test
is passed explicitly. Supports JSONL checkpointing, master_clauses.csv core value
scoring, and side-by-side comparison reports.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import random
from pathlib import Path
import shutil
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

from src import config
from src.cache import PipelineCache
from src.fields import FIELDS, FIELDS_BY_CUAD_LABEL
from src.models import NormalizedDocument, PageText
from src.pipeline import analysis as analysis_mod
from eval.baseline import run_baseline_on_text
from eval.scorer import format_markdown_report, score_run
from eval.split import DEFAULT_CUAD_DIR, DEFAULT_CUAD_JSON, DEFAULT_SPLITS_PATH, _norm_stem, load_splits

DEFAULT_MASTER_CSV = DEFAULT_CUAD_DIR / "master_clauses.csv"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"

_CORE_CSV_COLS = {
    "parties": "Parties-Answer",
    "agreement_date": "Agreement Date-Answer",
    "effective_date": "Effective Date-Answer",
    "expiry_or_term": "Expiration Date-Answer",
    "governing_law": "Governing Law-Answer",
}


def load_cuad_subset(
    titles: Sequence[str],
    cuad_json_path: Path = DEFAULT_CUAD_JSON,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, List[str]]]]:
    """Load canonical context text and gold spans for the requested CUAD titles."""
    wanted = set(titles)
    raw = json.loads(cuad_json_path.read_text(encoding="utf-8"))
    context_by_title: Dict[str, str] = {}
    gold_by_title: Dict[str, Dict[str, List[str]]] = {}

    for entry in raw["data"]:
        title = entry["title"]
        if title not in wanted:
            continue
        para = entry["paragraphs"][0]
        context_by_title[title] = para["context"]
        gold_fields: Dict[str, List[str]] = {f.id: [] for f in FIELDS}
        for qa in para["qas"]:
            cuad_label = qa["id"].split("__")[-1]
            spec = FIELDS_BY_CUAD_LABEL.get(cuad_label)
            if spec is None:
                continue
            if qa.get("is_impossible"):
                continue
            spans = [a["text"] for a in qa.get("answers", []) if a.get("text", "").strip()]
            gold_fields[spec.id] = spans
        gold_by_title[title] = gold_fields

    missing = [t for t in titles if t not in context_by_title]
    if missing:
        raise ValueError(f"Titles missing from {cuad_json_path}: {missing[:5]}")
    return context_by_title, gold_by_title


def load_core_answers(
    titles: Sequence[str],
    csv_path: Path = DEFAULT_MASTER_CSV,
) -> Dict[str, Dict[str, str]]:
    """Load core *-Answer values from master_clauses.csv keyed by CUAD title."""
    if not csv_path.is_file():
        return {}

    by_norm_stem: Dict[str, Dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            stem = Path(row.get("Filename", "")).stem
            norm_key = _norm_stem(stem)
            by_norm_stem[norm_key] = {
                fid: (row.get(col) or "").strip()
                for fid, col in _CORE_CSV_COLS.items()
            }

    out: Dict[str, Dict[str, str]] = {}
    for title in titles:
        tk = _norm_stem(title)
        if tk in by_norm_stem:
            out[title] = by_norm_stem[tk]
        else:
            # Handle rare filename suffixes such as "_Option Agreement"
            match_key = next((k for k in by_norm_stem if k.startswith(tk) or tk.startswith(k)), None)
            if match_key is not None:
                out[title] = by_norm_stem[match_key]
    return out


def select_titles(
    split_name: str,
    limit: Optional[int],
    sample_seed: int,
    splits_path: Path = DEFAULT_SPLITS_PATH,
) -> List[str]:
    splits = load_splits(splits_path)
    pool = list(splits[split_name])
    if limit is not None and limit < len(pool):
        rng = random.Random(sample_seed)
        return sorted(rng.sample(pool, limit))
    return pool


def load_jsonl_checkpoint(path: Path, mode: str = "baseline") -> Dict[str, Dict[str, object]]:
    """Load latest fully-completed records from an existing JSONL checkpoint file.

    In pipeline mode, PARTIALLY_COMPLETED and FAILED documents are NOT treated
    as complete so a rerun retries only their failed chunks via the persistent
    SQLite chunk cache.
    """
    latest: Dict[str, Dict[str, object]] = {}
    if not path.is_file():
        return latest
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        title = str(rec.get("title", ""))
        if not title:
            continue
        if mode == "pipeline":
            if rec.get("pipeline_status") == "COMPLETED":
                latest[title] = rec
            else:
                latest.pop(title, None)
        else:
            if rec.get("status") == "ok":
                latest[title] = rec
    return latest


def _run_pipeline_doc_instrumented(
    title: str,
    contract_text: str,
    provider: str,
    api_key: str,
    model_id: str,
    cache: PipelineCache,
) -> Dict[str, object]:
    """Run the real single-pass pipeline on canonical text, counting calls and tokens."""
    t0 = time.monotonic()
    doc_sha = hashlib.sha256(contract_text.encode("utf-8")).hexdigest()
    norm_doc = NormalizedDocument(
        pages=[
            PageText(
                page_number=1,
                text=contract_text,
                raw_text=contract_text,
                extraction_method="cuad_context",
                extraction_quality=1.0,
                is_blank=not contract_text.strip(),
            )
        ],
        full_text=contract_text,
    )

    real_gen = analysis_mod.generate_structured
    lock = threading.Lock()
    stats = {"calls": 0, "tokens": 0, "retries": 0}

    def _counting_gen(*args, **kwargs):
        res = real_gen(*args, **kwargs)
        with lock:
            stats["calls"] += 1
            stats["tokens"] += int(getattr(res, "estimated_input_tokens", 0))
            stats["retries"] += int(getattr(res, "retries_used", 0))
        return res

    try:
        with patch.object(analysis_mod, "generate_structured", side_effect=_counting_gen):
            res = analysis_mod.run_analysis_pipeline(
                file_bytes=b"",
                api_key=api_key,
                provider=provider,
                model=model_id,
                enable_validation=True,
                max_concurrency=1,
                cache=cache,
                precomputed_doc=norm_doc,
                document_sha256=doc_sha,
            )

        predictions: Dict[str, List[str]] = {}
        pred_values: Dict[str, str] = {}
        spans_detail: Dict[str, List[Dict[str, object]]] = {}
        field_review: Dict[str, Dict[str, object]] = {}
        conflict_fields: List[str] = []
        failed_fields: List[str] = []

        for spec in FIELDS:
            fr = res.field_results.get(spec.id)
            if not fr:
                predictions[spec.id] = []
                spans_detail[spec.id] = []
                continue
            field_review[spec.id] = {
                "status": fr.status,
                "review_status": fr.review_status,
                "confidence_band": fr.confidence_band,
                "review_reasons": list(fr.review_reasons),
                "quote_match_method": fr.quote_match_method,
                "quote_char_start": fr.quote_char_start,
                "quote_char_end": fr.quote_char_end,
                "value_supported": fr.value_supported,
                "is_derived_value": fr.is_derived_value,
            }
            if fr.status == "conflict":
                conflict_fields.append(spec.id)
            elif fr.status == "failed":
                failed_fields.append(spec.id)
            spans = fr.spans or []
            span_cids = fr.span_chunk_ids or []
            quotes: List[str] = []
            details: List[Dict[str, object]] = []
            for idx_s, sp in enumerate(spans):
                q = (sp.quote or sp.value or "").strip()
                if q:
                    quotes.append(q)
                    details.append({
                        "chunk_id": span_cids[idx_s] if idx_s < len(span_cids) else (fr.chunk_ids[0] if fr.chunk_ids else None),
                        "value": sp.value,
                        "quote": sp.quote,
                        "page": sp.page,
                    })
            if not quotes and (fr.quote or fr.value):
                q = (fr.quote or fr.value or "").strip()
                if q:
                    quotes = [q]
                    details.append({
                        "chunk_id": fr.chunk_ids[0] if fr.chunk_ids else None,
                        "value": fr.value,
                        "quote": fr.quote,
                        "page": fr.page,
                    })
            predictions[spec.id] = quotes
            spans_detail[spec.id] = details
            if fr.value:
                pred_values[spec.id] = fr.value

        status = "ok" if res.status in ("COMPLETED", "PARTIALLY_COMPLETED") else "error"
        return {
            "title": title,
            "status": status,
            "pipeline_status": res.status,
            "predictions": predictions,
            "pred_values": pred_values,
            "spans_detail": spans_detail,
            "field_review": field_review,
            "provider": res.provider,
            "requested_model": res.requested_model,
            "model_version": ",".join(res.reported_models) or "unknown",
            "prompt_version": res.prompt_version,
            "schema_version": res.schema_version,
            "parser_version": res.parser_version,
            "chunker_version": res.chunker_version,
            "actual_input_tokens": res.actual_input_tokens,
            "actual_output_tokens": res.actual_output_tokens,
            "actual_total_tokens": res.actual_total_tokens,
            "unread_pages": list(res.unread_pages),
            "stopped_reason": res.stopped_reason,
            "char_count": len(contract_text),
            "split_count": res.total_chunks,
            "successful_chunks": res.successful_chunks,
            "failed_chunks": res.failed_chunks,
            "calls_made": stats["calls"],
            "retries_used": max(stats["retries"], res.retry_count),
            "estimated_input_tokens": stats["tokens"],
            "discarded_findings": res.discarded_findings,
            "discarded_reasons": res.discarded_reasons,
            "conflict_fields": conflict_fields,
            "failed_fields": failed_fields,
            "validated_findings": res.coverage.validated_findings,
            "unvalidated_findings": res.coverage.unvalidated_findings,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "error": res.error_summary or ("; ".join(res.failed_chunk_errors) if res.failed_chunk_errors else None),
        }
    except Exception as exc:
        return {
            "title": title,
            "status": "error",
            "pipeline_status": "FAILED",
            "predictions": {},
            "pred_values": {},
            "provider": provider,
            "requested_model": model_id,
            "model_version": "",
            "char_count": len(contract_text),
            "split_count": 0,
            "successful_chunks": 0,
            "failed_chunks": [],
            "calls_made": stats["calls"],
            "retries_used": stats["retries"],
            "estimated_input_tokens": stats["tokens"],
            "discarded_findings": 0,
            "discarded_reasons": {},
            "conflict_fields": [],
            "failed_fields": [],
            "validated_findings": 0,
            "unvalidated_findings": 0,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_eval(
    mode: str = "baseline",
    split_name: str = "train",
    limit: Optional[int] = 20,
    sample_seed: int = 42,
    provider: str = config.PROVIDER_GEMINI,
    model: Optional[str] = None,
    run_name: Optional[str] = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    cuad_json_path: Path = DEFAULT_CUAD_JSON,
    master_csv_path: Path = DEFAULT_MASTER_CSV,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    resume: bool = True,
) -> Dict[str, object]:
    """Execute baseline or pipeline evaluation over a split subset, checkpoint, and score."""
    api_key = config.get_api_key(provider)
    if not api_key:
        raise RuntimeError(
            f"Backend API key for provider '{provider}' is not configured in environment/.env."
        )

    titles = select_titles(split_name, limit, sample_seed, splits_path)
    context_by_title, gold_by_title = load_cuad_subset(titles, cuad_json_path)
    core_answers = load_core_answers(titles, master_csv_path)

    pcfg = config.get_provider_config(provider)
    resolved_model = (model or "").strip() or pcfg.default_model
    safe_model = resolved_model.replace("/", "_")
    ts_name = run_name or f"{mode}_{provider}_{safe_model}_{split_name}_{len(titles)}"

    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / f"{ts_name}.jsonl"
    summary_path = results_dir / f"{ts_name}_summary.json"
    report_path = results_dir / f"{ts_name}_report.md"

    existing = load_jsonl_checkpoint(jsonl_path, mode=mode) if resume else {}
    persisted: Dict[str, Dict[str, object]] = dict(existing)
    records: List[Dict[str, object]] = []

    # Persistent per-run SQLite chunk cache inside gitignored CACHE_DIR so reruns retry ONLY failed chunks
    cache_dir = Path(config.CACHE_DIR) / f"eval_{ts_name}"
    if not resume and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    eval_cache = PipelineCache(str(cache_dir))

    for idx, title in enumerate(titles, 1):
        if title in existing:
            rec = existing[title]
            records.append(rec)
            print(f"[{idx:2d}/{len(titles)}] CACHED  {title[:68]}")
            continue

        if mode == "baseline":
            res = run_baseline_on_text(
                title=title,
                contract_text=context_by_title[title],
                provider=provider,
                api_key=api_key,
                model=resolved_model,
            )
            rec = asdict(res)
        else:
            rec = _run_pipeline_doc_instrumented(
                title=title,
                contract_text=context_by_title[title],
                provider=provider,
                api_key=api_key,
                model_id=resolved_model,
                cache=eval_cache,
            )

        records.append(rec)
        persisted[title] = rec
        # Persist checkpoint immediately without losing cached entries for later titles
        jsonl_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in persisted.values()) + "\n",
            encoding="utf-8",
        )

        status_tag = "OK     " if rec.get("status") == "ok" else "ERROR  "
        if mode == "pipeline" and rec.get("pipeline_status") == "PARTIALLY_COMPLETED":
            status_tag = "PARTIAL"
        extra = (
            f"calls={rec.get('calls_made', 0)} splits={rec.get('split_count', 0)} "
            f"tok={rec.get('estimated_input_tokens', 0)} {rec.get('elapsed_seconds', 0):.1f}s"
        )
        if mode == "pipeline":
            extra += (
                f" disc={rec.get('discarded_findings', 0)}"
                f" conf={len(rec.get('conflict_fields') or [])}"
                f" failf={len(rec.get('failed_fields') or [])}"
            )
        if rec.get("error"):
            extra += f" err={str(rec['error'])[:80]}"
        print(f"[{idx:2d}/{len(titles)}] {status_tag} {title[:52]:<52} | {extra}")

    summary = score_run(
        records,
        gold_by_title,
        context_by_title=context_by_title,
        core_answers_by_title=core_answers,
    )
    summary["meta"] = {
        "run_name": ts_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "split": split_name,
        "split_version": load_splits(splits_path).get("split_version"),
        "sample_seed": sample_seed,
        "provider": provider,
        "requested_model": resolved_model,
        "reported_models": sorted({str(r.get("model_version", "")) for r in records if r.get("model_version")}),
        "total_calls_made": sum(int(r.get("calls_made", 0)) for r in records),
        "total_retries_used": sum(int(r.get("retries_used", 0)) for r in records),
        "total_split_docs": sum(1 for r in records if int(r.get("split_count", 1)) > 1 or int(r.get("calls_made", 0)) > 1),
        "total_est_input_tokens": sum(int(r.get("estimated_input_tokens", 0)) for r in records),
        "total_discarded_findings": sum(int(r.get("discarded_findings", 0)) for r in records),
        "total_conflict_fields": sum(len(r.get("conflict_fields") or []) for r in records),
        "total_failed_fields": sum(len(r.get("failed_fields") or []) for r in records),
        "total_partial_docs": sum(1 for r in records if r.get("pipeline_status") == "PARTIALLY_COMPLETED"),
        "total_elapsed_seconds": round(sum(float(r.get("elapsed_seconds", 0.0)) for r in records), 2),
        "core_answer_docs_matched": len(core_answers),
        "fields_count": len(FIELDS),
        "matching_rules_version": "1.2.0",
        "auto_accept_rules_version": "1.0.0",
        "prompt_version": config.PROMPT_VERSION,
        "schema_version": config.SCHEMA_VERSION,
        "parser_version": config.PARSER_VERSION,
        "chunker_version": config.CHUNKER_VERSION,
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_md = format_markdown_report(
        summary,
        title=f"{mode.title()} Evaluation — {provider} / {resolved_model} ({split_name}, n={len(titles)})",
    )
    report_path.write_text(report_md, encoding="utf-8")
    print("\n" + report_md)
    print(f"Saved: {summary_path}\nSaved: {report_path}")
    return summary


# Backward-compatible alias
run_eval_baseline = run_eval


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run and score contract extraction evaluation.")
    parser.add_argument("--mode", choices=["baseline", "pipeline"], default="baseline")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--allow-test", action="store_true", help="Required guard to evaluate on held-out test split.")
    parser.add_argument("--limit", type=int, default=20, help="Number of contracts to sample (0 = all).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--provider", choices=list(config.SUPPORTED_PROVIDERS), default=config.PROVIDER_GEMINI)
    parser.add_argument("--model", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args(argv)

    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to run on held-out test split without --allow-test.")

    limit = None if args.limit == 0 else args.limit
    run_eval(
        mode=args.mode,
        split_name=args.split,
        limit=limit,
        sample_seed=args.seed,
        provider=args.provider,
        model=args.model,
        run_name=args.run_name,
        results_dir=args.results_dir,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

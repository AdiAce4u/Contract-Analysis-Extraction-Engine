"""End-to-end PDF evaluation runner using the exact production pipeline and PDF highlighter."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import pymupdf

from eval.runner import (
    DEFAULT_MASTER_CSV,
    DEFAULT_RESULTS_DIR,
    load_core_answers,
    load_cuad_subset,
    load_jsonl_checkpoint,
    select_titles,
)
from eval.scorer import format_markdown_report, score_core_value, score_field_instance, score_run
from eval.split import DEFAULT_CUAD_JSON, DEFAULT_SPLITS_PATH, build_file_index, load_splits, resolve_contract_paths
from src import config
from src.cache import PipelineCache
from src.fields import FIELDS
from src.pipeline import analysis as analysis_mod
from src.ui.pdf_viewer import render_pdf_page_with_highlight_status


def check_highlightable(
    pdf_bytes: bytes,
    page_number: Optional[int],
    quote: Optional[str],
) -> Tuple[bool, int, str]:
    """Check whether the app's exact PDF highlighter locates `quote` on `page_number`.

    Returns (highlightable, rect_count, mode) where mode is 'full', 'partial', or 'none'.
    """
    q = (quote or "").strip()
    if not q:
        return False, 0, "none"
    pg = int(page_number) if (page_number is not None and page_number >= 1) else 1
    try:
        _png, _total, matches, mode = render_pdf_page_with_highlight_status(
            pdf_bytes, pg, highlight_query=q, dpi=36
        )
        return matches > 0, matches, mode
    except Exception:
        return False, 0, "none"


def run_pdf_eval(
    split_name: str = "train",
    limit: Optional[int] = 20,
    sample_seed: int = 42,
    provider: str = config.PROVIDER_GEMINI,
    model: Optional[str] = None,
    run_name: str = "pdf_v4_pipeline_12k_prompt31_gemini_train_20",
    results_dir: Path = DEFAULT_RESULTS_DIR,
    resume: bool = True,
) -> Dict[str, object]:
    api_key = config.get_api_key(provider)
    if not api_key:
        raise RuntimeError(f"Backend API key for provider '{provider}' is not configured.")

    titles = select_titles(split_name, limit, sample_seed, DEFAULT_SPLITS_PATH)
    context_by_title, gold_by_title = load_cuad_subset(titles, DEFAULT_CUAD_JSON)
    core_answers = load_core_answers(titles, DEFAULT_MASTER_CSV)
    pdf_index, _ = build_file_index()

    pcfg = config.get_provider_config(provider)
    model_id = (model or "").strip() or pcfg.default_model

    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / f"{run_name}.jsonl"
    summary_path = results_dir / f"{run_name}_summary.json"
    report_path = results_dir / f"{run_name}_report.md"

    existing = load_jsonl_checkpoint(jsonl_path, mode="pipeline") if resume else {}
    persisted: Dict[str, Dict[str, object]] = dict(existing)
    records: List[Dict[str, object]] = []

    cache_dir = Path(config.CACHE_DIR) / f"eval_{run_name}"
    if not resume and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    eval_cache = PipelineCache(str(cache_dir))

    real_gen = analysis_mod.generate_structured

    for idx, title in enumerate(titles, 1):
        if title in existing:
            rec = existing[title]
            records.append(rec)
            print(f"[{idx:2d}/{len(titles)}] CACHED  {title[:60]}")
            continue

        pdf_path, _ = resolve_contract_paths(title, pdf_index, {})
        if pdf_path is None or not pdf_path.is_file():
            rec = {
                "title": title,
                "status": "error",
                "pipeline_status": "FAILED",
                "predictions": {},
                "pred_values": {},
                "error": "PDF file not found on disk.",
            }
            records.append(rec)
            persisted[title] = rec
            print(f"[{idx:2d}/{len(titles)}] ERROR   {title[:52]:<52} | PDF missing")
            continue

        pdf_bytes = pdf_path.read_bytes()
        t0 = time.monotonic()
        lock = threading.Lock()
        stats = {"calls": 0, "est_tok": 0, "retries": 0}

        def _count_gen(*args, **kwargs):
            r = real_gen(*args, **kwargs)
            with lock:
                stats["calls"] += 1
                stats["est_tok"] += int(getattr(r, "estimated_input_tokens", 0))
                stats["retries"] += int(getattr(r, "retries_used", 0))
            return r

        try:
            with patch.object(analysis_mod, "generate_structured", side_effect=_count_gen):
                res = analysis_mod.run_analysis_pipeline(
                    file_bytes=pdf_bytes,
                    api_key=api_key,
                    provider=provider,
                    model=model_id,
                    enable_validation=True,
                    max_concurrency=1,
                    cache=eval_cache,
                )

            predictions: Dict[str, List[str]] = {}
            pred_values: Dict[str, str] = {}
            spans_detail: Dict[str, List[Dict[str, object]]] = {}
            field_review: Dict[str, Dict[str, object]] = {}
            conflict_fields: List[str] = []
            failed_fields: List[str] = []
            hl_checked = 0
            hl_ok = 0
            hl_failures: List[Dict[str, object]] = []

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
                    "page": fr.page,
                }
                if fr.status == "conflict":
                    conflict_fields.append(spec.id)
                elif fr.status == "failed":
                    failed_fields.append(spec.id)

                spans = fr.spans or []
                span_cids = fr.span_chunk_ids or []
                quotes: List[str] = []
                details: List[Dict[str, object]] = []
                for s_i, sp in enumerate(spans):
                    q = (sp.quote or sp.value or "").strip()
                    if q:
                        quotes.append(q)
                        can_hl, n_rects, hl_mode = check_highlightable(pdf_bytes, sp.page or fr.page, sp.quote or q)
                        hl_checked += 1
                        if can_hl:
                            hl_ok += 1
                        else:
                            hl_failures.append({
                                "field_id": spec.id,
                                "page": sp.page or fr.page,
                                "match_method": fr.quote_match_method,
                                "quote": q[:180],
                            })
                        details.append({
                            "chunk_id": span_cids[s_i] if s_i < len(span_cids) else (fr.chunk_ids[0] if fr.chunk_ids else None),
                            "value": sp.value,
                            "quote": sp.quote,
                            "page": sp.page,
                            "highlightable": can_hl,
                            "highlight_mode": hl_mode,
                            "highlight_rects": n_rects,
                        })
                predictions[spec.id] = quotes
                spans_detail[spec.id] = details
                if fr.value:
                    pred_values[spec.id] = fr.value

            rec = {
                "title": title,
                "status": "ok" if res.status in ("COMPLETED", "PARTIALLY_COMPLETED") else "error",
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
                "total_pages": res.coverage.total_pages,
                "extracted_pages": res.coverage.extracted_pages,
                "unread_pages": list(res.unread_pages),
                "split_count": res.total_chunks,
                "successful_chunks": res.successful_chunks,
                "failed_chunks": res.failed_chunks,
                "calls_made": stats["calls"],
                "retries_used": max(stats["retries"], res.retry_count),
                "estimated_input_tokens": stats["est_tok"],
                "actual_input_tokens": res.actual_input_tokens,
                "actual_output_tokens": res.actual_output_tokens,
                "actual_total_tokens": res.actual_total_tokens,
                "discarded_findings": res.discarded_findings,
                "discarded_reasons": res.discarded_reasons,
                "conflict_fields": conflict_fields,
                "failed_fields": failed_fields,
                "validated_findings": res.coverage.validated_findings,
                "unvalidated_findings": res.coverage.unvalidated_findings,
                "hl_checked": hl_checked,
                "hl_ok": hl_ok,
                "hl_failures": hl_failures,
                "elapsed_seconds": round(time.monotonic() - t0, 3),
                "stopped_reason": res.stopped_reason,
                "error": res.error_summary or ("; ".join(res.failed_chunk_errors) if res.failed_chunk_errors else None),
            }
        except Exception as exc:
            rec = {
                "title": title,
                "status": "error",
                "pipeline_status": "FAILED",
                "predictions": {},
                "pred_values": {},
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": round(time.monotonic() - t0, 3),
            }

        records.append(rec)
        persisted[title] = rec
        jsonl_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in persisted.values()) + "\n",
            encoding="utf-8",
        )
        tag = "OK     " if rec.get("status") == "ok" else "ERROR  "
        if rec.get("pipeline_status") == "PARTIALLY_COMPLETED":
            tag = "PARTIAL"
        print(
            f"[{idx:2d}/{len(titles)}] {tag} {title[:46]:<46} | "
            f"p={rec.get('extracted_pages', 0)}/{rec.get('total_pages', 0)} "
            f"c={rec.get('successful_chunks', 0)}/{rec.get('split_count', 0)} "
            f"tok={rec.get('actual_total_tokens', 0)} "
            f"hl={rec.get('hl_ok', 0)}/{rec.get('hl_checked', 0)} "
            f"failf={len(rec.get('failed_fields') or [])} "
            f"{rec.get('elapsed_seconds', 0):.1f}s"
            + (f" err={str(rec['error'])[:60]}" if rec.get("error") else "")
        )

    summary = score_run(
        records,
        gold_by_title,
        context_by_title=context_by_title,
        core_answers_by_title=core_answers,
    )

    # Compute auto-accept v2.0.0 metrics directly from the PDF run's own field_review!
    aa_groups: Dict[str, Dict[str, object]] = {
        "core": {"tot": 0, "aa": 0, "sc": 0, "ok": 0, "err": 0, "un": 0, "nr": 0, "fail": 0, "reasons": Counter()},
        "clause": {"tot": 0, "aa": 0, "sc": 0, "ok": 0, "err": 0, "un": 0, "nr": 0, "fail": 0, "reasons": Counter()},
    }
    for r in records:
        if r.get("status") != "ok":
            continue
        t = r["title"]
        fr_map = r.get("field_review") or {}
        for spec in FIELDS:
            b = aa_groups[spec.group]
            b["tot"] += 1
            rev = fr_map.get(spec.id) or {}
            rst = rev.get("review_status", "failed")
            if rst == "auto_accepted":
                b["aa"] += 1
                if spec.group == "core":
                    pv = (r.get("pred_values") or {}).get(spec.id) or "; ".join(r["predictions"].get(spec.id) or [])
                    ga = (core_answers.get(t) or {}).get(spec.id, "")
                    vs = score_core_value(spec, pv, ga, gold_spans=gold_by_title[t][spec.id])
                    if not vs["applicable"]:
                        b["un"] += 1
                    else:
                        b["sc"] += 1
                        if vs["exact"]:
                            b["ok"] += 1
                        else:
                            b["err"] += 1
                else:
                    fi = score_field_instance(r["predictions"].get(spec.id) or [], gold_by_title[t][spec.id], spec, source_text=context_by_title[t])
                    b["sc"] += 1
                    if fi["gold_present"] and fi["doc_partial_hit"]:
                        b["ok"] += 1
                    else:
                        b["err"] += 1
            elif rst == "failed":
                b["fail"] += 1
                for rsn in rev.get("review_reasons") or []:
                    b["reasons"][rsn] += 1
            else:
                b["nr"] += 1
                for rsn in rev.get("review_reasons") or []:
                    b["reasons"][rsn] += 1

    hl_total_chk = sum(int(r.get("hl_checked", 0)) for r in records)
    hl_total_ok = sum(int(r.get("hl_ok", 0)) for r in records)
    summary["meta"] = {
        "run_name": run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_source": "pdf",
        "split": split_name,
        "split_version": load_splits(DEFAULT_SPLITS_PATH).get("split_version"),
        "sample_seed": sample_seed,
        "provider": provider,
        "requested_model": model_id,
        "reported_models": sorted({str(r.get("model_version", "")) for r in records if r.get("model_version")}),
        "prompt_version": config.PROMPT_VERSION,
        "schema_version": config.SCHEMA_VERSION,
        "parser_version": config.PARSER_VERSION,
        "chunker_version": config.CHUNKER_VERSION,
        "matching_rules_version": "1.2.0",
        "auto_accept_rules_version": "2.0.0",
        "total_calls_made": sum(int(r.get("calls_made", 0)) for r in records),
        "total_retries_used": sum(int(r.get("retries_used", 0)) for r in records),
        "total_split_docs": sum(1 for r in records if int(r.get("split_count", 1)) > 1),
        "total_pages": sum(int(r.get("total_pages", 0)) for r in records),
        "extracted_pages": sum(int(r.get("extracted_pages", 0)) for r in records),
        "unread_pages_total": sum(len(r.get("unread_pages") or []) for r in records),
        "total_actual_input_tokens": sum(int(r.get("actual_input_tokens", 0)) for r in records),
        "total_actual_output_tokens": sum(int(r.get("actual_output_tokens", 0)) for r in records),
        "total_actual_total_tokens": sum(int(r.get("actual_total_tokens", 0)) for r in records),
        "total_est_input_tokens": sum(int(r.get("estimated_input_tokens", 0)) for r in records),
        "total_discarded_findings": sum(int(r.get("discarded_findings", 0)) for r in records),
        "total_conflict_fields": sum(len(r.get("conflict_fields") or []) for r in records),
        "total_failed_fields": sum(len(r.get("failed_fields") or []) for r in records),
        "total_partial_docs": sum(1 for r in records if r.get("pipeline_status") == "PARTIALLY_COMPLETED"),
        "highlight_checked": hl_total_chk,
        "highlight_ok": hl_total_ok,
        "highlight_rate": round(hl_total_ok / hl_total_chk, 4) if hl_total_chk else None,
        "total_elapsed_seconds": round(sum(float(r.get("elapsed_seconds", 0.0)) for r in records), 2),
        "auto_accept": {
            grp: {
                "total": b["tot"],
                "auto_accepted": b["aa"],
                "share": round(b["aa"] / b["tot"], 4) if b["tot"] else 0.0,
                "scorable": b["sc"],
                "correct": b["ok"],
                "errors": b["err"],
                "unscorable": b["un"],
                "error_rate": round(b["err"] / b["sc"], 4) if b["sc"] else None,
                "needs_review": b["nr"],
                "failed": b["fail"],
                "review_reasons": dict(b["reasons"].most_common()),
            }
            for grp, b in aa_groups.items()
        },
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_md = format_markdown_report(
        summary,
        title=f"PDF Evaluation — {provider} / {model_id} ({split_name}, n={len(titles)})",
    )
    report_path.write_text(report_md, encoding="utf-8")
    print("\n" + report_md)
    print(f"Highlight success: {hl_total_ok}/{hl_total_chk} ({summary['meta']['highlight_rate']})")
    print(f"Auto-accept summary: {json.dumps(summary['meta']['auto_accept'], indent=2)}")
    print(f"Saved: {summary_path}\nSaved: {report_path}")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end PDF evaluation.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--provider", choices=list(config.SUPPORTED_PROVIDERS), default=config.PROVIDER_GEMINI)
    parser.add_argument("--model", default=None)
    parser.add_argument("--run-name", default="pdf_v4_pipeline_12k_prompt31_gemini_train_20")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to run on held-out test split without --allow-test.")
    run_pdf_eval(
        split_name=args.split,
        limit=None if args.limit == 0 else args.limit,
        sample_seed=args.seed,
        provider=args.provider,
        model=args.model,
        run_name=args.run_name,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

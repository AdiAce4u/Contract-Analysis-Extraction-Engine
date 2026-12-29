"""CLI runner for evaluating contract extraction runs on CUAD_v1 splits.

Protects the held-out test split: --split test is refused unless --allow-test
is passed explicitly. Supports JSONL checkpointing for resumable runs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from src import config
from src.fields import FIELDS, FIELDS_BY_CUAD_LABEL
from eval.baseline import run_baseline_on_text
from eval.scorer import format_markdown_report, score_run
from eval.split import DEFAULT_CUAD_JSON, DEFAULT_SPLITS_PATH, load_splits

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"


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
        chosen = rng.sample(pool, limit)
        return sorted(chosen)
    return pool


def load_jsonl_checkpoint(path: Path) -> Dict[str, Dict[str, object]]:
    """Load completed 'ok' records from an existing JSONL checkpoint file."""
    done: Dict[str, Dict[str, object]] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("status") == "ok":
            done[str(rec["title"])] = rec
    return done


def run_eval_baseline(
    split_name: str = "train",
    limit: Optional[int] = 20,
    sample_seed: int = 42,
    provider: str = config.PROVIDER_GEMINI,
    model: Optional[str] = None,
    run_name: Optional[str] = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    cuad_json_path: Path = DEFAULT_CUAD_JSON,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    resume: bool = True,
) -> Dict[str, object]:
    """Execute baseline extraction over a split subset, checkpoint, and score."""
    api_key = config.get_api_key(provider)
    if not api_key:
        raise RuntimeError(
            f"Backend API key for provider '{provider}' is not configured in environment/.env."
        )

    titles = select_titles(split_name, limit, sample_seed, splits_path)
    context_by_title, gold_by_title = load_cuad_subset(titles, cuad_json_path)

    pcfg = config.get_provider_config(provider)
    resolved_model = (model or "").strip() or pcfg.default_model
    safe_model = resolved_model.replace("/", "_")
    ts_name = run_name or f"baseline_{provider}_{safe_model}_{split_name}_{len(titles)}"

    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / f"{ts_name}.jsonl"
    summary_path = results_dir / f"{ts_name}_summary.json"
    report_path = results_dir / f"{ts_name}_report.md"

    existing = load_jsonl_checkpoint(jsonl_path) if resume else {}
    records: List[Dict[str, object]] = []

    mode = "a" if (resume and jsonl_path.exists()) else "w"
    with jsonl_path.open(mode, encoding="utf-8") as fh:
        for idx, title in enumerate(titles, 1):
            if title in existing:
                rec = existing[title]
                records.append(rec)
                print(f"[{idx:2d}/{len(titles)}] CACHED  {title[:68]}")
                continue

            res = run_baseline_on_text(
                title=title,
                contract_text=context_by_title[title],
                provider=provider,
                api_key=api_key,
                model=resolved_model,
            )
            rec = asdict(res)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            records.append(rec)

            status_tag = "OK     " if res.status == "ok" else "ERROR  "
            extra = f"calls={res.calls_made} splits={res.split_count} {res.elapsed_seconds:.1f}s"
            if res.error:
                extra += f" err={res.error[:90]}"
            print(f"[{idx:2d}/{len(titles)}] {status_tag} {title[:58]:<58} | {extra}")

    summary = score_run(records, gold_by_title, context_by_title)
    summary["meta"] = {
        "run_name": ts_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "baseline_single_call",
        "split": split_name,
        "sample_seed": sample_seed,
        "provider": provider,
        "requested_model": resolved_model,
        "reported_models": sorted({str(r.get("model_version", "")) for r in records if r.get("model_version")}),
        "total_calls_made": sum(int(r.get("calls_made", 0)) for r in records),
        "total_retries_used": sum(int(r.get("retries_used", 0)) for r in records),
        "total_split_docs": sum(1 for r in records if int(r.get("split_count", 1)) > 1 or int(r.get("calls_made", 0)) > 1),
        "total_est_input_tokens": sum(int(r.get("estimated_input_tokens", 0)) for r in records),
        "total_elapsed_seconds": round(sum(float(r.get("elapsed_seconds", 0.0)) for r in records), 2),
        "fields_count": len(FIELDS),
        "matching_rules_version": "1.0.0",
    }

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_md = format_markdown_report(
        summary,
        title=f"Baseline Evaluation — {provider} / {resolved_model} ({split_name}, n={len(titles)})",
    )
    report_path.write_text(report_md, encoding="utf-8")
    print("\n" + report_md)
    print(f"Saved: {summary_path}\nSaved: {report_path}")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run and score contract extraction evaluation.")
    parser.add_argument("--mode", choices=["baseline"], default="baseline")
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
    run_eval_baseline(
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

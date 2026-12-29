"""Deterministic auto-accept evaluation implementing eval/AUTO_ACCEPT_RULES.md.

Evaluates saved frozen v3.1.0 pipeline JSONL checkpoints with ZERO new LLM calls.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Dict, List, Tuple

from eval.runner import load_core_answers, load_cuad_subset
from eval.scorer import score_core_value, score_field_instance
from src.fields import FIELDS
from src.models import NormalizedDocument, PageText
from src.pipeline.validator import (
    check_value_supported_by_quote,
    evaluate_field_review,
    locate_quote_with_offsets,
)


def evaluate_auto_accept(jsonl_path: Path, show_errors: bool = False) -> Dict[str, object]:
    recs = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    titles = [r["title"] for r in recs]
    ctx, gold = load_cuad_subset(titles)
    core_ans = load_core_answers(titles)

    groups: Dict[str, Dict[str, object]] = {
        "core": _empty_bucket(),
        "clause": _empty_bucket(),
    }
    errors_detail: List[Tuple[str, str, str, str, str]] = []

    for rec in recs:
        title = rec["title"]
        source_text = ctx[title]
        doc = NormalizedDocument(
            pages=[PageText(page_number=1, text=source_text, raw_text=source_text)],
            full_text=source_text,
        )
        full_coverage = (
            rec.get("pipeline_status") == "COMPLETED"
            and not rec.get("failed_chunks")
            and not rec.get("unread_pages")
        )
        conflicts = set(rec.get("conflict_fields") or [])
        failed_f = set(rec.get("failed_fields") or [])
        spans_detail = rec.get("spans_detail") or {}
        pred_values = rec.get("pred_values") or {}

        for spec in FIELDS:
            b = groups[spec.group]
            b["total_fields"] += 1

            details = spans_detail.get(spec.id) or []
            pred_quotes = rec["predictions"].get(spec.id) or []

            if spec.id in failed_f:
                status = "failed"
            elif spec.id in conflicts:
                status = "conflict"
            elif details or pred_quotes:
                status = "found"
            else:
                status = "not_found"

            if status in ("found", "conflict"):
                check_items = details if details else [
                    {"value": pred_values.get(spec.id), "quote": q, "page": 1}
                    for q in pred_quotes
                ]
                all_verbatim = True
                first_method = "exact"
                all_sup = True
                any_drv = False
                first_rsn = None

                for idx_i, item in enumerate(check_items):
                    q = item.get("quote") or ""
                    v = item.get("value")
                    ok, meth, _sc, _pg, _cs, _ce = locate_quote_with_offsets(q, doc, hint_page=1)
                    if idx_i == 0:
                        first_method = meth
                    if not ok or meth not in ("exact", "normalized"):
                        all_verbatim = False
                        first_method = meth
                    sup, drv, rsn = check_value_supported_by_quote(spec.id, spec.field_type, v, q)
                    if not sup:
                        all_sup = False
                        first_rsn = first_rsn or rsn
                    if drv:
                        any_drv = True

                # On merged multi-span parties, combined pred_value also checked against joined quotes if present
                rev_status, band, reasons = evaluate_field_review(
                    status=status,
                    quote_match_method=first_method if all_verbatim else first_method,
                    value_supported=all_sup,
                    is_derived_value=any_drv,
                    full_coverage=full_coverage,
                    support_reason=first_rsn,
                    field_id=spec.id,
                    field_group=spec.group,
                )
            else:
                rev_status, band, reasons = evaluate_field_review(
                    status=status,
                    quote_match_method=None,
                    value_supported=None,
                    is_derived_value=False,
                    full_coverage=full_coverage,
                    field_id=spec.id,
                    field_group=spec.group,
                )

            if rev_status == "auto_accepted":
                b["auto_accepted"] += 1
                if spec.group == "core":
                    pv = pred_values.get(spec.id) or "; ".join(pred_quotes)
                    ga = (core_ans.get(title) or {}).get(spec.id, "")
                    vs = score_core_value(spec, pv, ga, gold_spans=gold[title][spec.id])
                    if not vs["applicable"]:
                        b["auto_unscorable"] += 1
                    else:
                        b["auto_scorable"] += 1
                        if vs["exact"]:
                            b["auto_correct"] += 1
                        else:
                            b["auto_errors"] += 1
                            if show_errors:
                                errors_detail.append((spec.id, title[:40], str(vs["reason"]), str(pv)[:60], str(ga)[:40]))
                else:
                    fi = score_field_instance(pred_quotes, gold[title][spec.id], spec, source_text=source_text)
                    b["auto_scorable"] += 1
                    if fi["gold_present"] and fi["doc_partial_hit"]:
                        b["auto_correct"] += 1
                        if fi["doc_strict_hit"]:
                            b["auto_strict_hits"] += 1
                    else:
                        b["auto_errors"] += 1
                        if show_errors:
                            reason = "FP_absent" if not fi["gold_present"] else f"wrong_span(tier={fi['best_tier']},nc={fi['numeric_conflicts']})"
                            errors_detail.append((spec.id, title[:40], reason, str(pred_quotes[:1])[:60], ""))
            elif rev_status == "failed":
                b["failed"] += 1
                for r in reasons:
                    b["review_reasons"][r] += 1
            else:
                b["needs_review"] += 1
                for r in reasons:
                    b["review_reasons"][r] += 1

    out: Dict[str, object] = {
        "auto_accept_rules_version": "2.0.0",
        "source": str(jsonl_path),
        "docs": len(recs),
        "groups": {},
    }
    all_tot = all_aa = all_sc = all_ok = all_err = all_un = all_nr = all_fail = 0
    all_reasons: Counter = Counter()
    for grp in ("core", "clause"):
        b = groups[grp]
        tot = b["total_fields"]
        aa = b["auto_accepted"]
        sc = b["auto_scorable"]
        err = b["auto_errors"]
        out["groups"][grp] = {
            "total_fields": tot,
            "auto_accepted": aa,
            "auto_accepted_share": round(aa / tot, 4) if tot else 0.0,
            "auto_scorable": sc,
            "auto_correct": b["auto_correct"],
            "auto_errors": err,
            "auto_unscorable": b["auto_unscorable"],
            "auto_accept_error_rate": round(err / sc, 4) if sc else None,
            "auto_strict_hits": b["auto_strict_hits"],
            "needs_review": b["needs_review"],
            "failed": b["failed"],
            "review_reasons": dict(b["review_reasons"].most_common()),
        }
        all_tot += tot
        all_aa += aa
        all_sc += sc
        all_ok += b["auto_correct"]
        all_err += err
        all_un += b["auto_unscorable"]
        all_nr += b["needs_review"]
        all_fail += b["failed"]
        all_reasons.update(b["review_reasons"])
    out["groups"]["all_15"] = {
        "total_fields": all_tot,
        "auto_accepted": all_aa,
        "auto_accepted_share": round(all_aa / all_tot, 4) if all_tot else 0.0,
        "auto_scorable": all_sc,
        "auto_correct": all_ok,
        "auto_errors": all_err,
        "auto_unscorable": all_un,
        "auto_accept_error_rate": round(all_err / all_sc, 4) if all_sc else None,
        "needs_review": all_nr,
        "failed": all_fail,
        "review_reasons": dict(all_reasons.most_common()),
    }
    if show_errors:
        out["errors_detail"] = errors_detail
    return out


def _empty_bucket() -> Dict[str, object]:
    return {
        "total_fields": 0,
        "auto_accepted": 0,
        "auto_scorable": 0,
        "auto_correct": 0,
        "auto_errors": 0,
        "auto_unscorable": 0,
        "auto_strict_hits": 0,
        "needs_review": 0,
        "failed": 0,
        "review_reasons": Counter(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--show-errors", action="store_true")
    args = parser.parse_args()
    res = evaluate_auto_accept(args.jsonl, show_errors=args.show_errors)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

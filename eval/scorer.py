"""Deterministic CUAD field-extraction scorer implementing eval/MATCHING_RULES.md.

Uses Python standard library only.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, asdict
import re
import unicodedata
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.fields import FIELDS, FIELDS_BY_ID, FieldSpec

_QUOTE_TRANS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_MONTH_MAP = {
    "jan": "january", "january": "january",
    "feb": "february", "february": "february",
    "mar": "march", "march": "march",
    "apr": "april", "april": "april",
    "may": "may",
    "jun": "june", "june": "june",
    "jul": "july", "july": "july",
    "aug": "august", "august": "august",
    "sep": "september", "sept": "september", "september": "september",
    "oct": "october", "october": "october",
    "nov": "november", "november": "november",
    "dec": "december", "december": "december",
}
_JURISDICTION_STOPWORDS = frozenset({
    "the", "laws", "law", "of", "state", "commonwealth", "republic", "kingdom",
    "province", "district", "territory", "country", "governed", "by", "construed",
    "interpreted", "enforced", "in", "accordance", "with", "without", "regard",
    "to", "its", "conflict", "conflicts", "choice", "principles", "rules",
    "internal", "substantive", "applicable", "and", "or", "for", "under",
    "this", "agreement", "contract", "shall", "be", "is", "are", "any",
    "giving", "effect", "thereof", "excluding", "therein", "including",
    "not", "other", "than", "jurisdiction", "venue", "courts", "located",
    "exclusive", "non", "a", "an", "as", "if", "made", "performed", "within",
    "united", "states", "america", "us", "usa", "u", "s",
})


def normalize_text(text: str) -> str:
    """Normalize text per MATCHING_RULES.md section 2."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text).translate(_QUOTE_TRANS).lower()
    norm = re.sub(r"\s+", " ", norm).strip()
    norm = norm.strip(" \t\r\n.,;:()[]\"'-*")
    return norm


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(normalize_text(text))


def _normalize_number(raw: str) -> str:
    # Strip thousands commas like "1,000,000" -> "1000000", preserve decimal point
    cleaned = raw.replace(",", "")
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".") or "0"
    # Strip leading zeros on integers (e.g. "05" -> "5")
    if cleaned.isdigit():
        cleaned = cleaned.lstrip("0") or "0"
    return cleaned


def extract_numbers(text: str) -> Counter:
    norm = normalize_text(text)
    return Counter(_normalize_number(m) for m in _NUMBER_RE.findall(norm))


def extract_months(text: str) -> set:
    return {_MONTH_MAP[t] for t in tokenize(text) if t in _MONTH_MAP}


def extract_jurisdiction_tokens(text: str) -> set:
    raw = normalize_text(text)
    tokens = tokenize(raw)
    # Preserve "united states" distinction when no specific US state is present
    filtered = {t for t in tokens if t not in _JURISDICTION_STOPWORDS and not t.isdigit()}
    if not filtered and ("united states" in raw or "u.s." in raw):
        return {"united_states"}
    return filtered


def token_f1(pred: str, gold: str) -> Tuple[float, float, float]:
    """Return (f1, precision, recall) over normalized alphanumeric tokens."""
    p_toks = tokenize(pred)
    g_toks = tokenize(gold)
    if not p_toks and not g_toks:
        return 1.0, 1.0, 1.0
    if not p_toks or not g_toks:
        return 0.0, 0.0, 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    f1 = (2 * prec * rec) / (prec + rec)
    return f1, prec, rec


def quote_is_grounded(quote: str, source_text: str) -> bool:
    """Return True if quote appears verbatim in source_text after whitespace/case normalization."""
    nq = normalize_text(quote)
    if not nq:
        return False
    ns = normalize_text(source_text)
    return nq in ns


@dataclass(frozen=True)
class SpanMatchResult:
    tier: str  # "exact" | "strict" | "partial" | "no_match"
    f1: float
    containment: float
    numeric_conflict: bool
    reason: str


def match_span_pair(pred: str, gold: str, field_spec: FieldSpec) -> SpanMatchResult:
    """Compare a single predicted span against a gold span with domain guards."""
    np = normalize_text(pred)
    ng = normalize_text(gold)
    if not np or not ng:
        return SpanMatchResult("no_match", 0.0, 0.0, False, "empty_span")

    if np == ng:
        return SpanMatchResult("exact", 1.0, 1.0, False, "exact_normalized")

    f1, _prec, rec = token_f1(pred, gold)
    p_toks = tokenize(pred)
    g_toks = tokenize(gold)

    # Numeric / Date guard
    numeric_conflict = False
    p_nums = extract_numbers(pred)
    g_nums = extract_numbers(gold)

    if field_spec.field_type == "date":
        g_months = extract_months(gold)
        p_months = extract_months(pred)
        if g_nums and g_nums != p_nums:
            # Allow MM/DD/YYYY vs Month D, YYYY if numeric day & year match
            if not (g_nums and all(p_nums[k] >= v for k, v in g_nums.items()) and set(p_nums.keys()) == set(g_nums.keys())):
                numeric_conflict = True
        if g_months and p_months and g_months != p_months:
            numeric_conflict = True
        if g_months and not p_months and not p_nums:
            numeric_conflict = True
        if numeric_conflict:
            return SpanMatchResult("no_match", round(f1, 4), round(rec, 4), True, "date_mismatch")
    elif field_spec.field_type == "jurisdiction":
        g_jur = extract_jurisdiction_tokens(gold)
        p_jur = extract_jurisdiction_tokens(pred)
        if g_jur and not p_jur:
            return SpanMatchResult("no_match", round(f1, 4), round(rec, 4), False, "jurisdiction_missing")
        if g_jur and g_jur != p_jur:
            if not g_jur.issubset(p_jur):
                return SpanMatchResult("no_match", round(f1, 4), round(rec, 4), False, "jurisdiction_mismatch")
            # Extra unrelated jurisdiction token (e.g. "Delaware and New York") -> only partial if high F1
            extra = p_jur - g_jur
            if extra and f1 < 0.80:
                return SpanMatchResult("no_match", round(f1, 4), round(rec, 4), False, "jurisdiction_extra_token")
    elif field_spec.field_type == "clause_spans":
        if g_nums and f1 >= 0.50:
            missing_nums = g_nums - p_nums
            if missing_nums:
                numeric_conflict = True
                return SpanMatchResult("no_match", round(f1, 4), round(rec, 4), True, "numeric_mismatch")

    if f1 >= 0.80:
        return SpanMatchResult("strict", round(f1, 4), round(rec, 4), False, "token_f1>=0.80")

    # Jurisdiction exact-token agreement qualifies as strict when boilerplate differs
    if field_spec.field_type == "jurisdiction":
        g_jur = extract_jurisdiction_tokens(gold)
        p_jur = extract_jurisdiction_tokens(pred)
        if g_jur and g_jur == p_jur:
            return SpanMatchResult("strict", round(f1, 4), round(rec, 4), False, "jurisdiction_exact_tokens")

    if f1 >= 0.50:
        return SpanMatchResult("partial", round(f1, 4), round(rec, 4), False, "token_f1>=0.50")

    if (
        field_spec.field_type == "clause_spans"
        and len(g_toks) >= 6
        and rec >= 0.80
        and len(p_toks) <= 4 * len(g_toks)
    ):
        return SpanMatchResult("partial", round(f1, 4), round(rec, 4), False, "gold_contained_in_pred")

    if field_spec.field_type == "date":
        # e.g., "January 1, 2020" vs "01/01/2020" or "2020-01-01" matching handled only if exact numbers+months agree
        g_months = extract_months(gold)
        p_months = extract_months(pred)
        if g_nums and g_nums == p_nums and (not g_months or not p_months or g_months == p_months):
            return SpanMatchResult("partial", round(f1, 4), round(rec, 4), False, "date_numbers_match")

    return SpanMatchResult("no_match", round(f1, 4), round(rec, 4), False, "below_threshold")


_TIER_RANK = {"no_match": 0, "partial": 1, "strict": 2, "exact": 3}


def score_field_instance(
    pred_spans: Sequence[str],
    gold_spans: Sequence[str],
    field_spec: FieldSpec,
    source_text: str = "",
) -> Dict[str, object]:
    """Score a single (document, field) prediction against gold spans."""
    preds = [s.strip() for s in (pred_spans or []) if isinstance(s, str) and s.strip()]
    golds = [s.strip() for s in (gold_spans or []) if isinstance(s, str) and s.strip()]

    gold_present = len(golds) > 0
    pred_present = len(preds) > 0

    grounded_count = 0
    if source_text and preds:
        grounded_count = sum(1 for p in preds if quote_is_grounded(p, source_text))

    best_tier = "no_match"
    best_span_f1 = 0.0
    numeric_conflicts = 0

    if gold_present and pred_present:
        per_gold_best_f1: List[float] = []
        for g in golds:
            g_best_f1 = 0.0
            g_best_tier = "no_match"
            for p in preds:
                res = match_span_pair(p, g, field_spec)
                if res.numeric_conflict:
                    numeric_conflicts += 1
                if res.f1 > g_best_f1:
                    g_best_f1 = res.f1
                if _TIER_RANK[res.tier] > _TIER_RANK[g_best_tier]:
                    g_best_tier = res.tier
            per_gold_best_f1.append(g_best_f1)
            if _TIER_RANK[g_best_tier] > _TIER_RANK[best_tier]:
                best_tier = g_best_tier
        best_span_f1 = sum(per_gold_best_f1) / len(per_gold_best_f1)
    elif not gold_present and not pred_present:
        best_span_f1 = 1.0

    # Presence confusion label
    if gold_present and pred_present:
        presence = "TP"
    elif not gold_present and pred_present:
        presence = "FP"
    elif gold_present and not pred_present:
        presence = "FN"
    else:
        presence = "TN"

    return {
        "field_id": field_spec.id,
        "group": field_spec.group,
        "gold_present": gold_present,
        "pred_present": pred_present,
        "presence": presence,
        "gold_count": len(golds),
        "pred_count": len(preds),
        "grounded_count": grounded_count,
        "best_tier": best_tier,
        "doc_exact_hit": gold_present and best_tier == "exact",
        "doc_strict_hit": gold_present and best_tier in ("exact", "strict"),
        "doc_partial_hit": gold_present and best_tier in ("exact", "strict", "partial"),
        "best_span_f1": round(best_span_f1, 4),
        "numeric_conflicts": numeric_conflicts,
    }


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * prec * rec, prec + rec)
    return round(prec, 4), round(rec, 4), round(f1, 4)


def score_run(
    records: Sequence[Mapping[str, object]],
    gold_by_title: Mapping[str, Mapping[str, List[str]]],
    context_by_title: Optional[Mapping[str, str]] = None,
    fields: Sequence[FieldSpec] = FIELDS,
) -> Dict[str, object]:
    """Aggregate document-level records into per-field and macro/micro summaries.

    Each record in `records` must contain:
      - "title": str
      - "status": "ok" | "error"
      - "predictions": dict[field_id, list[str]]
    """
    field_stats: Dict[str, Dict[str, object]] = {
        f.id: {
            "field_id": f.id,
            "name": f.name,
            "group": f.group,
            "cuad_label": f.cuad_label,
            "TP": 0, "FP": 0, "FN": 0, "TN": 0,
            "gold_pos_docs": 0,
            "doc_exact_hits": 0,
            "doc_strict_hits": 0,
            "doc_partial_hits": 0,
            "span_f1_sum": 0.0,
            "pred_quotes": 0,
            "grounded_quotes": 0,
            "numeric_conflicts": 0,
        }
        for f in fields
    }

    error_docs: List[str] = []
    scored_docs = 0
    per_doc_results: List[Dict[str, object]] = []

    for rec in records:
        title = str(rec["title"])
        if rec.get("status") != "ok":
            error_docs.append(title)
            continue
        scored_docs += 1
        gold_fields = gold_by_title.get(title, {})
        pred_fields = rec.get("predictions") or {}
        source_text = (context_by_title or {}).get(title, "")

        doc_fields: Dict[str, object] = {}
        for f in fields:
            res = score_field_instance(
                pred_spans=pred_fields.get(f.id, []),  # type: ignore[arg-type]
                gold_spans=gold_fields.get(f.id, []),
                field_spec=f,
                source_text=source_text,
            )
            doc_fields[f.id] = res
            st = field_stats[f.id]
            st[res["presence"]] = int(st[res["presence"]]) + 1  # type: ignore[index]
            if res["gold_present"]:
                st["gold_pos_docs"] = int(st["gold_pos_docs"]) + 1  # type: ignore[arg-type]
                st["span_f1_sum"] = float(st["span_f1_sum"]) + float(res["best_span_f1"])  # type: ignore[arg-type]
                if res["doc_exact_hit"]:
                    st["doc_exact_hits"] = int(st["doc_exact_hits"]) + 1  # type: ignore[arg-type]
                if res["doc_strict_hit"]:
                    st["doc_strict_hits"] = int(st["doc_strict_hits"]) + 1  # type: ignore[arg-type]
                if res["doc_partial_hit"]:
                    st["doc_partial_hits"] = int(st["doc_partial_hits"]) + 1  # type: ignore[arg-type]
            st["pred_quotes"] = int(st["pred_quotes"]) + int(res["pred_count"])  # type: ignore[arg-type]
            st["grounded_quotes"] = int(st["grounded_quotes"]) + int(res["grounded_count"])  # type: ignore[arg-type]
            st["numeric_conflicts"] = int(st["numeric_conflicts"]) + int(res["numeric_conflicts"])  # type: ignore[arg-type]

        per_doc_results.append({"title": title, "fields": doc_fields})

    per_field_summary: Dict[str, Dict[str, object]] = {}
    tot_tp = tot_fp = tot_fn = tot_tn = 0
    tot_gold_pos = tot_exact = tot_strict = tot_partial = 0
    tot_span_f1_sum = 0.0
    tot_pred_q = tot_grounded_q = tot_num_conflicts = 0
    macro_f1_all: List[float] = []
    macro_f1_core: List[float] = []
    macro_f1_clause: List[float] = []

    for f in fields:
        st = field_stats[f.id]
        tp, fp, fn, tn = int(st["TP"]), int(st["FP"]), int(st["FN"]), int(st["TN"])
        prec, rec, f1 = _prf(tp, fp, fn)
        gp = int(st["gold_pos_docs"])
        pq = int(st["pred_quotes"])
        gq = int(st["grounded_quotes"])
        nc = int(st["numeric_conflicts"])

        per_field_summary[f.id] = {
            "field_id": f.id,
            "name": f.name,
            "group": f.group,
            "cuad_label": f.cuad_label,
            "support_pos": gp,
            "pred_pos": tp + fp,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "presence_precision": prec,
            "presence_recall": rec,
            "presence_f1": f1,
            "mean_best_span_f1": round(_safe_div(float(st["span_f1_sum"]), gp), 4),
            "doc_exact_recall": round(_safe_div(int(st["doc_exact_hits"]), gp), 4),
            "doc_strict_recall": round(_safe_div(int(st["doc_strict_hits"]), gp), 4),
            "doc_partial_recall": round(_safe_div(int(st["doc_partial_hits"]), gp), 4),
            "pred_quotes": pq,
            "grounded_quotes": gq,
            "grounded_quote_rate": round(_safe_div(gq, pq), 4) if pq else None,
            "numeric_conflicts": nc,
        }

        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        tot_tn += tn
        tot_gold_pos += gp
        tot_exact += int(st["doc_exact_hits"])
        tot_strict += int(st["doc_strict_hits"])
        tot_partial += int(st["doc_partial_hits"])
        tot_span_f1_sum += float(st["span_f1_sum"])
        tot_pred_q += pq
        tot_grounded_q += gq
        tot_num_conflicts += nc

        macro_f1_all.append(f1)
        if f.group == "core":
            macro_f1_core.append(f1)
        else:
            macro_f1_clause.append(f1)

    micro_p, micro_r, micro_f1 = _prf(tot_tp, tot_fp, tot_fn)
    aggregate = {
        "total_docs_requested": len(records),
        "scored_docs": scored_docs,
        "error_docs_count": len(error_docs),
        "error_docs": error_docs,
        "macro_presence_f1": round(_safe_div(sum(macro_f1_all), len(macro_f1_all)), 4),
        "core_presence_f1": round(_safe_div(sum(macro_f1_core), len(macro_f1_core)), 4),
        "clause_presence_f1": round(_safe_div(sum(macro_f1_clause), len(macro_f1_clause)), 4),
        "micro_presence_precision": micro_p,
        "micro_presence_recall": micro_r,
        "micro_presence_f1": micro_f1,
        "gold_positive_instances": tot_gold_pos,
        "mean_best_span_f1": round(_safe_div(tot_span_f1_sum, tot_gold_pos), 4),
        "doc_exact_recall": round(_safe_div(tot_exact, tot_gold_pos), 4),
        "doc_strict_recall": round(_safe_div(tot_strict, tot_gold_pos), 4),
        "doc_partial_recall": round(_safe_div(tot_partial, tot_gold_pos), 4),
        "total_pred_quotes": tot_pred_q,
        "total_grounded_quotes": tot_grounded_q,
        "grounded_quote_rate": round(_safe_div(tot_grounded_q, tot_pred_q), 4) if tot_pred_q else None,
        "numeric_conflict_count": tot_num_conflicts,
    }

    return {
        "aggregate": aggregate,
        "per_field": per_field_summary,
        "per_doc": per_doc_results,
    }


def format_markdown_report(summary: Mapping[str, object], title: str = "Evaluation Report") -> str:
    """Format a score_run() output dict into a compact Markdown report."""
    agg = summary["aggregate"]  # type: ignore[index]
    per_field = summary["per_field"]  # type: ignore[index]
    lines = [
        f"# {title}",
        "",
        f"- **Scored docs:** {agg['scored_docs']} / {agg['total_docs_requested']} (errors: {agg['error_docs_count']})",
        f"- **Macro Presence F1 (all 15):** {agg['macro_presence_f1']:.4f}",
        f"- **Core-5 Presence F1:** {agg['core_presence_f1']:.4f}",
        f"- **Clause-10 Presence F1:** {agg['clause_presence_f1']:.4f}",
        f"- **Micro Presence P / R / F1:** {agg['micro_presence_precision']:.4f} / {agg['micro_presence_recall']:.4f} / {agg['micro_presence_f1']:.4f}",
        f"- **Mean Best-Span F1 (gold+):** {agg['mean_best_span_f1']:.4f}",
        f"- **Doc Hit Recall (exact / strict / partial):** {agg['doc_exact_recall']:.4f} / {agg['doc_strict_recall']:.4f} / {agg['doc_partial_recall']:.4f}",
        f"- **Grounded Quote Rate:** {agg['grounded_quote_rate'] if agg['grounded_quote_rate'] is not None else 'N/A'} ({agg['total_grounded_quotes']}/{agg['total_pred_quotes']})",
        f"- **Numeric/Date Conflicts Blocked:** {agg['numeric_conflict_count']}",
        "",
        "| Field | Group | Pos | Pred+ | P | R | F1 | Span F1 | Exact | Strict | Partial | Grounded | Conflicts |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for f in FIELDS:
        row = per_field[f.id]
        gr = f"{row['grounded_quote_rate']:.2f}" if row["grounded_quote_rate"] is not None else "-"
        lines.append(
            f"| {row['field_id']} | {row['group']} | {row['support_pos']} | {row['pred_pos']} | "
            f"{row['presence_precision']:.2f} | {row['presence_recall']:.2f} | {row['presence_f1']:.2f} | "
            f"{row['mean_best_span_f1']:.2f} | {row['doc_exact_recall']:.2f} | {row['doc_strict_recall']:.2f} | "
            f"{row['doc_partial_recall']:.2f} | {gr} | {row['numeric_conflicts']} |"
        )
    if agg["error_docs"]:
        lines.extend(["", "## Errors", ""])
        for doc_title in agg["error_docs"]:
            lines.append(f"- `{doc_title}`")
    lines.append("")
    return "\n".join(lines)

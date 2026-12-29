"""Independent evidence grounding, value-support, review-gating, and coverage validator."""

import difflib
import re
from typing import List, Optional, Tuple
import unicodedata

from src.models import (
    ConfidenceBand,
    CoverageReport,
    Finding,
    FindingValidation,
    NormalizedDocument,
    ReviewStatus,
    TextChunk,
)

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
_DATE_MDY_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
_DATE_ISO_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10,
    "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MONTH_PAT = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_DATE_MONTH_FIRST_RE = re.compile(
    rf"\b({_MONTH_PAT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE
)
_DATE_DAY_FIRST_RE = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?({_MONTH_PAT})\.?,?\s+(\d{{4}})\b", re.IGNORECASE
)
_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "twenty-one": 21, "twenty-two": 22,
    "twenty-three": 23, "twenty-four": 24, "twenty-five": 25, "thirty": 30,
    "thirty-five": 35, "forty": 40, "forty-five": 45, "fifty": 50, "sixty": 60,
    "ninety": 90, "hundred": 100,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
}
_UNIT_NORM = {
    "day": "day", "days": "day", "day(s)": "day",
    "week": "week", "weeks": "week", "week(s)": "week",
    "month": "month", "months": "month", "month(s)": "month",
    "year": "year", "years": "year", "year(s)": "year", "yr": "year", "yrs": "year",
    "anniversary": "year",
}
_WORD_NUM_PAT = "|".join(sorted(_WORD_NUMBERS.keys(), key=len, reverse=True))
_DURATION_RE = re.compile(
    rf"\b(?:(?P<word>{_WORD_NUM_PAT})\s*\(\s*(?P<paren>\d+)(?:st|nd|rd|th)?\s*\)|(?P<num>\d+)|(?P<word_only>{_WORD_NUM_PAT}))"
    r"(?:st|nd|rd|th)?\s*[-\s]?\s*(?P<unit>day\(s\)|days?|week\(s\)|weeks?|month\(s\)|months?|year\(s\)|years?|yrs?|anniversary)\b",
    re.IGNORECASE,
)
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
})
_CLAUSE_STOPWORDS = frozenset({
    "the", "and", "or", "of", "to", "in", "a", "an", "by", "for", "with", "is",
    "are", "be", "shall", "may", "not", "any", "this", "that", "as", "on", "at",
    "from", "under", "party", "parties", "agreement", "contract", "section",
})


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _norm_ws_with_offsets(text: str) -> Tuple[str, List[int]]:
    """Collapse whitespace and lowercase while mapping each output char index back to `text`."""
    out_chars: List[str] = []
    offsets: List[int] = []
    in_space = True  # strips leading spaces
    for i, ch in enumerate(text or ""):
        if ch.isspace():
            if not in_space:
                out_chars.append(" ")
                offsets.append(i)
                in_space = True
        else:
            out_chars.append(ch.lower())
            offsets.append(i)
            in_space = False
    while out_chars and out_chars[-1] == " ":
        out_chars.pop()
        offsets.pop()
    return "".join(out_chars), offsets


def _norm_ocr_tolerant(text: str) -> str:
    """Normalize common OCR confusions and punctuation for fuzzy quote detection only."""
    s = _norm_ws(text).translate(_QUOTE_TRANS)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _expand_year(year: int) -> int:
    if year < 100:
        return 2000 + year if year <= 35 else 1900 + year
    return year


def _extract_all_dates(text: str) -> List[Tuple[int, int, int]]:
    if not text:
        return []
    s = unicodedata.normalize("NFKC", text).translate(_QUOTE_TRANS)
    found: List[Tuple[int, int, int]] = []
    for rx, order in (
        (_DATE_ISO_RE, "ymd"),
        (_DATE_MDY_RE, "mdy"),
        (_DATE_MONTH_FIRST_RE, "mname_d_y"),
        (_DATE_DAY_FIRST_RE, "d_mname_y"),
    ):
        for m in rx.finditer(s):
            try:
                if order == "ymd":
                    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                elif order == "mdy":
                    mo, d, y = int(m.group(1)), int(m.group(2)), _expand_year(int(m.group(3)))
                elif order == "mname_d_y":
                    mo = _MONTH_MAP[m.group(1).lower()]
                    d, y = int(m.group(2)), int(m.group(3))
                else:
                    d = int(m.group(1))
                    mo = _MONTH_MAP[m.group(2).lower()]
                    y = int(m.group(3))
                if 1 <= mo <= 12 and 1 <= d <= 31 and 1900 <= y <= 2150:
                    found.append((y, mo, d))
            except (KeyError, ValueError):
                continue
    return found


def _extract_durations(text: str) -> List[Tuple[int, str]]:
    if not text:
        return []
    s = unicodedata.normalize("NFKC", text).translate(_QUOTE_TRANS).lower()
    out: List[Tuple[int, str]] = []
    for m in _DURATION_RE.finditer(s):
        unit = _UNIT_NORM.get(m.group("unit").lower())
        if not unit:
            continue
        if m.group("paren"):
            num = int(m.group("paren"))
        elif m.group("num"):
            num = int(m.group("num"))
        else:
            w = (m.group("word") or m.group("word_only") or "").lower()
            num = _WORD_NUMBERS.get(w, 0)
        if num > 0:
            out.append((num, unit))
    return out


def _normalize_number(raw: str) -> str:
    cleaned = raw.replace(",", "")
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".") or "0"
    if cleaned.isdigit():
        cleaned = cleaned.lstrip("0") or "0"
    return cleaned


def _extract_numbers_set(text: str) -> set:
    return {_normalize_number(m) for m in _NUMBER_RE.findall(_norm_ws(text))}


def _extract_jurisdiction_tokens(text: str) -> set:
    norm = unicodedata.normalize("NFKC", text or "").translate(_QUOTE_TRANS).lower()
    toks = _TOKEN_RE.findall(norm)
    return {t for t in toks if t not in _JURISDICTION_STOPWORDS and not t.isdigit()}


def _split_party_names(text: str) -> List[str]:
    if not text or not text.strip():
        return []
    raw_parts = [p for p in re.split(r"[;\n]+", text) if p.strip()]
    if len(raw_parts) == 1 and re.search(r"\band\b", raw_parts[0], re.IGNORECASE) and len(raw_parts[0]) <= 180:
        raw_parts = re.split(r"\s+\band\b\s+", raw_parts[0], flags=re.IGNORECASE)
    out: List[str] = []
    for part in raw_parts:
        s = re.sub(r"\([^)]*\)", " ", unicodedata.normalize("NFKC", part).translate(_QUOTE_TRANS))
        s = re.sub(r"[.,;:!?'\"`]", " ", s.lower())
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            out.append(s)
    return out


def locate_quote_with_offsets(
    quote: Optional[str],
    doc: NormalizedDocument,
    hint_page: Optional[int] = None,
) -> Tuple[bool, str, float, Optional[int], Optional[int], Optional[int]]:
    """
    Verify whether a quote exists in the extracted document text and return offsets.
    Returns (verified, match_method, match_score, matched_page, char_start, char_end).

    Only 'exact' and 'normalized' (strict whitespace/case-only normalization) set
    verified=True. OCR-tolerant / punctuation-stripped and fuzzy matches ALWAYS
    return match_method='fuzzy' and verified=False so they go to human review.
    """
    if not quote or not quote.strip():
        return False, "missing_quote", 0.0, None, None, None

    q_raw = quote.strip()
    q_norm = _norm_ws(q_raw)
    q_ocr = _norm_ocr_tolerant(q_raw)
    if len(q_ocr) < 2:
        return False, "missing_quote", 0.0, None, None, None

    ordered_pages = sorted(
        doc.pages,
        key=lambda p: (0 if p.page_number == hint_page else 1, p.page_number),
    )

    # 1. Exact verbatim match (preferred — exact page character offsets)
    for page in ordered_pages:
        p_text = page.text or ""
        p_raw = page.raw_text or ""
        idx = p_text.find(q_raw)
        if idx >= 0:
            return True, "exact", 1.0, page.page_number, idx, idx + len(q_raw)
        idx_raw = p_raw.find(q_raw)
        if idx_raw >= 0:
            return True, "exact", 1.0, page.page_number, idx_raw, idx_raw + len(q_raw)

    # 2. Strict whitespace/case-only normalized match (verbatim passage with line-wrap/space diffs)
    for page in ordered_pages:
        for src in (page.text or "", page.raw_text or ""):
            if not src:
                continue
            p_norm, offsets = _norm_ws_with_offsets(src)
            pos = p_norm.find(q_norm)
            if pos >= 0 and offsets:
                start_off = offsets[pos]
                end_idx = min(pos + len(q_norm) - 1, len(offsets) - 1)
                end_off = offsets[end_idx] + 1
                return True, "normalized", 0.96, page.page_number, start_off, end_off

    # 3. Cross-page whitespace/case-only normalized match
    full_norm, full_offsets = _norm_ws_with_offsets(doc.full_text or "")
    pos_full = full_norm.find(q_norm)
    if pos_full >= 0 and full_offsets:
        start_off = full_offsets[pos_full]
        end_idx = min(pos_full + len(q_norm) - 1, len(full_offsets) - 1)
        end_off = full_offsets[end_idx] + 1
        return True, "normalized", 0.93, hint_page, start_off, end_off

    # 4. OCR-tolerant / punctuation-stripped match -> FUZZY (never auto-accepted)
    if len(q_ocr) >= 6:
        for page in ordered_pages:
            if q_ocr in _norm_ocr_tolerant(page.text or "") or q_ocr in _norm_ocr_tolerant(page.raw_text or ""):
                return False, "fuzzy", 0.90, page.page_number, None, None
        if q_ocr in _norm_ocr_tolerant(doc.full_text or ""):
            return False, "fuzzy", 0.88, hint_page, None, None

    # 5. Bounded fuzzy window check using ratio() -> FUZZY (never auto-accepted)
    best_score = 0.0
    best_page: Optional[int] = None
    q_len = len(q_ocr)
    if q_len >= 6:
        for page in ordered_pages:
            p_ocr = _norm_ocr_tolerant(page.text or page.raw_text or "")
            if not p_ocr or len(p_ocr) < 6:
                continue
            q_tokens = [t for t in q_ocr.split() if len(t) >= 3]
            if not q_tokens:
                continue
            overlap = sum(1 for t in set(q_tokens) if t in p_ocr) / len(set(q_tokens))
            if overlap < 0.65:
                continue
            anchor = max(q_tokens, key=len)
            anchor_idx = p_ocr.find(anchor)
            if anchor_idx >= 0:
                q_anchor_pos = q_ocr.find(anchor)
                est_start = max(0, anchor_idx - q_anchor_pos)
                est_end = min(len(p_ocr), est_start + q_len)
                window = p_ocr[est_start:est_end]
                ratio = difflib.SequenceMatcher(None, q_ocr, window).ratio()
                if ratio > best_score:
                    best_score = ratio
                    best_page = page.page_number

    if best_score >= 0.82:
        return False, "fuzzy", round(best_score, 3), best_page, None, None

    return False, "not_found", round(best_score, 3), None, None, None


def locate_quote_in_document(
    quote: Optional[str],
    doc: NormalizedDocument,
    hint_page: Optional[int] = None,
) -> Tuple[bool, str, float, Optional[int]]:
    """Backward-compatible wrapper returning (verified, match_method, match_score, matched_page)."""
    verified, method, score, page, _s, _e = locate_quote_with_offsets(
        quote, doc, hint_page=hint_page
    )
    return verified, method, score, page


def check_value_supported_by_quote(
    field_id: str,
    field_type: str,
    value: Optional[str],
    quote: Optional[str],
) -> Tuple[bool, bool, Optional[str]]:
    """
    Deterministically check whether `quote` actually supports `value`.
    Returns (supported, is_derived, reason_code).
    """
    clean_q = (quote or "").strip()
    clean_v = (value or "").strip()
    if not clean_q:
        return False, False, "missing_quote"
    if not clean_v:
        return True, False, None

    q_norm = unicodedata.normalize("NFKC", clean_q).translate(_QUOTE_TRANS).lower()
    q_norm_ws = re.sub(r"\s+", " ", q_norm).strip()
    q_tokens = set(_TOKEN_RE.findall(q_norm_ws))

    if field_type == "date":
        v_dates = _extract_all_dates(clean_v)
        q_dates = set(_extract_all_dates(clean_q))
        if v_dates:
            if all(d in q_dates for d in v_dates):
                return True, False, None
            # Value contains a calendar date missing from quote while quote states a term duration -> derived!
            if _extract_durations(clean_q):
                return False, True, "derived_calculated_date"
            return False, False, "value_not_supported_by_quote"

        v_durs = _extract_durations(clean_v)
        if v_durs:
            q_durs = set(_extract_durations(clean_q))
            if v_durs[0] in q_durs:
                return True, False, None
            return False, False, "value_not_supported_by_quote"

        # Indirect / relative date phrases (e.g. "the date and year first above written",
        # "upon execution") resolve to another date and must always go to human review.
        return False, True, "indirect_date_reference"

    if field_type == "entity_list":
        parties = _split_party_names(clean_v)
        if not parties:
            return False, False, "value_not_supported_by_quote"
        q_clean = re.sub(r"[.,;:!?'\"`]", " ", q_norm_ws)
        q_clean = re.sub(r"\s+", " ", q_clean).strip()
        q_tok_set = set(_TOKEN_RE.findall(q_clean))
        for party in parties:
            if party in q_clean:
                continue
            p_toks = [t for t in _TOKEN_RE.findall(party) if len(t) >= 2]
            if not p_toks or not all(t in q_tok_set for t in p_toks):
                return False, False, "value_not_supported_by_quote"
        return True, False, None

    if field_type == "jurisdiction":
        v_jur = _extract_jurisdiction_tokens(clean_v)
        if not v_jur:
            return False, False, "value_not_supported_by_quote"
        q_jur = _extract_jurisdiction_tokens(clean_q)
        if v_jur.issubset(q_jur):
            return True, False, None
        return False, False, "value_not_supported_by_quote"

    # Clause fields: numeric values must be backed by the quote + token overlap >= 0.50
    v_nums = _extract_numbers_set(clean_v)
    if v_nums:
        q_nums = _extract_numbers_set(clean_q)
        if not v_nums.issubset(q_nums):
            return False, False, "value_not_supported_by_quote"
    sig_toks = [t for t in _TOKEN_RE.findall(clean_v.lower()) if t not in _CLAUSE_STOPWORDS and len(t) >= 3]
    if sig_toks:
        uniq = set(sig_toks)
        overlap = sum(1 for t in uniq if t in q_tokens) / len(uniq)
        if overlap < 0.50:
            return False, False, "value_not_supported_by_quote"
    return True, False, None


def evaluate_field_review(
    *,
    status: str,
    quote_match_method: Optional[str],
    value_supported: Optional[bool],
    is_derived_value: bool,
    full_coverage: bool,
    support_reason: Optional[str] = None,
    field_id: Optional[str] = None,
    field_group: Optional[str] = None,
) -> Tuple[ReviewStatus, ConfidenceBand, List[str]]:
    """
    Set deterministic review_status, confidence_band, and review_reasons.
    Never uses any model-reported confidence number.
    Per AUTO_ACCEPT_RULES.md v2.0.0, `parties` and all clause fields always need review.
    """
    reasons: List[str] = []

    if status == "failed":
        reasons.append("field_failed")
        if not full_coverage:
            reasons.append("incomplete_coverage")
        return "failed", "low", reasons

    if status == "not_found":
        reasons.append("field_not_found")
        if not full_coverage:
            reasons.append("incomplete_coverage")
        return "needs_review", "low", reasons

    if status == "conflict":
        reasons.append("conflict_across_chunks")

    if not full_coverage:
        reasons.append("incomplete_coverage")

    if quote_match_method == "missing_quote" or quote_match_method is None:
        reasons.append("missing_quote")
    elif quote_match_method == "not_found":
        reasons.append("quote_not_found")
    elif quote_match_method == "fuzzy":
        reasons.append("fuzzy_quote_match")

    if is_derived_value:
        reasons.append(support_reason or "derived_calculated_date")
    elif value_supported is False:
        reasons.append(support_reason or "value_not_supported_by_quote")

    if field_id == "parties":
        reasons.append("parties_always_review")
    elif field_group == "clause":
        reasons.append("clause_always_review")

    if not reasons and status == "found" and quote_match_method in ("exact", "normalized"):
        return "auto_accepted", "high", []

    if (
        status == "conflict"
        or quote_match_method in (None, "missing_quote", "not_found")
    ):
        band: ConfidenceBand = "low"
    else:
        band = "medium"
    return "needs_review", band, list(dict.fromkeys(reasons))


def validate_findings(
    findings: List[Finding],
    doc: NormalizedDocument,
) -> List[FindingValidation]:
    """Validate every finding's quoted evidence against the extracted document text."""
    results: List[FindingValidation] = []
    for f in findings:
        verified, method, score, matched_page, char_start, char_end = locate_quote_with_offsets(
            f.source_quote, doc, hint_page=f.source_page
        )
        note: Optional[str] = None
        if method == "missing_quote":
            note = "No verbatim source quote provided."
        elif method == "not_found":
            note = "Quoted evidence could not be located in the extracted document text."
        elif method == "fuzzy":
            note = "Fuzzy match only — needs human review (not auto-accepted)."
        results.append(
            FindingValidation(
                finding_id=f.finding_id,
                verified=verified,
                match_method=method,  # type: ignore[arg-type]
                match_score=score,
                matched_page=matched_page,
                char_start=char_start,
                char_end=char_end,
                note=note,
            )
        )
    return results


def build_coverage_report(
    doc: NormalizedDocument,
    chunks: List[TextChunk],
    successful_chunks: int,
    failed_chunks: List[int],
    findings: List[Finding],
    validation_enabled: bool = True,
) -> CoverageReport:
    """Compute complete page, chunk, unread-page, and evidence-validation coverage statistics."""
    total_pages = len(doc.pages)
    failed_pages: List[int] = []
    ocr_unavailable_pages: List[int] = []
    extracted_pages = 0

    for p in doc.pages:
        method = p.extraction_method or ""
        if method == "ocr_unavailable":
            ocr_unavailable_pages.append(p.page_number)
        elif method.startswith("ocr_failed"):
            failed_pages.append(p.page_number)
        elif not p.is_blank and p.text.strip():
            extracted_pages += 1
        elif p.is_blank:
            extracted_pages += 1

    unread_pages = sorted(set(failed_pages + ocr_unavailable_pages))
    validations = validate_findings(findings, doc) if validation_enabled else []
    validated_count = sum(1 for v in validations if v.verified)
    unvalidated_count = len(validations) - validated_count if validation_enabled else 0

    warnings = list(doc.warnings)
    if ocr_unavailable_pages:
        warnings.append(
            f"OCR unavailable for page(s): {', '.join(map(str, ocr_unavailable_pages))}."
        )
    if failed_pages:
        warnings.append(f"Extraction failed for page(s): {', '.join(map(str, failed_pages))}.")
    if failed_chunks:
        warnings.append(f"LLM processing failed for chunk(s): {', '.join(map(str, failed_chunks))}.")
    if unvalidated_count > 0:
        warnings.append(
            f"{unvalidated_count} finding(s) have missing or unverifiable source quotations."
        )

    return CoverageReport(
        total_pages=total_pages,
        extracted_pages=extracted_pages,
        failed_pages=failed_pages,
        ocr_unavailable_pages=ocr_unavailable_pages,
        unread_pages=unread_pages,
        total_chunks=len(chunks),
        successful_chunks=successful_chunks,
        failed_chunks=list(failed_chunks),
        total_findings=len(findings),
        validated_findings=validated_count,
        unvalidated_findings=unvalidated_count,
        validation_enabled=validation_enabled,
        warnings=list(dict.fromkeys(warnings)),
        finding_validations=validations,
    )

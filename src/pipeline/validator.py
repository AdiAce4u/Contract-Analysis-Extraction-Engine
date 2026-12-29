"""Independent evidence grounding and document coverage validator."""

import difflib
import re
from typing import List, Optional, Tuple

from src.models import (
    CoverageReport,
    Finding,
    FindingValidation,
    NormalizedDocument,
    TextChunk,
)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _norm_ocr_tolerant(text: str) -> str:
    """Normalize common OCR confusions and punctuation for fuzzy quote verification."""
    s = _norm_ws(text)
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def locate_quote_in_document(
    quote: Optional[str],
    doc: NormalizedDocument,
    hint_page: Optional[int] = None,
) -> Tuple[bool, str, float, Optional[int]]:
    """
    Verify whether a quote actually exists in the extracted document text.
    Returns (verified, match_method, match_score, matched_page).
    """
    if not quote or not quote.strip():
        return False, "missing_quote", 0.0, None

    q_raw = quote.strip()
    q_norm = _norm_ws(q_raw)
    q_ocr = _norm_ocr_tolerant(q_raw)
    if len(q_ocr) < 6:
        return False, "missing_quote", 0.0, None

    # Prefer checking the hinted page first, then all remaining pages
    ordered_pages = sorted(
        doc.pages,
        key=lambda p: (0 if p.page_number == hint_page else 1, p.page_number),
    )

    for page in ordered_pages:
        if not page.text and not page.raw_text:
            continue
        p_text = page.text or ""
        p_raw = page.raw_text or ""
        if q_raw in p_text or q_raw in p_raw:
            return True, "exact", 1.0, page.page_number
        if q_norm in _norm_ws(p_text) or q_norm in _norm_ws(p_raw):
            return True, "normalized", 0.96, page.page_number
        if q_ocr in _norm_ocr_tolerant(p_text) or q_ocr in _norm_ocr_tolerant(p_raw):
            return True, "normalized", 0.90, page.page_number

    # Check across page boundaries in full normalized text
    if q_norm in _norm_ws(doc.full_text):
        return True, "normalized", 0.93, hint_page
    if q_ocr in _norm_ocr_tolerant(doc.full_text):
        return True, "normalized", 0.88, hint_page

    # Bounded fuzzy window check (for minor OCR character errors only)
    best_score = 0.0
    best_page: Optional[int] = None
    q_len = len(q_ocr)
    for page in ordered_pages:
        p_ocr = _norm_ocr_tolerant(page.text or page.raw_text or "")
        if not p_ocr or len(p_ocr) < 6:
            continue
        # Fast prefilter using first few significant tokens
        q_tokens = [t for t in q_ocr.split() if len(t) >= 3]
        if not q_tokens:
            continue
        overlap = sum(1 for t in set(q_tokens) if t in p_ocr) / len(set(q_tokens))
        if overlap < 0.65:
            continue
        # Slide a quote-length window around the best matching anchor token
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
        # Every fuzzy match is flagged as needs review and never auto-accepted.
        return False, "fuzzy", round(best_score, 3), best_page

    return False, "not_found", round(best_score, 3), None


def validate_findings(
    findings: List[Finding],
    doc: NormalizedDocument,
) -> List[FindingValidation]:
    """Validate every finding's quoted evidence against the extracted document text."""
    results: List[FindingValidation] = []
    for f in findings:
        verified, method, score, matched_page = locate_quote_in_document(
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
    """Compute complete page, chunk, and evidence-validation coverage statistics."""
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

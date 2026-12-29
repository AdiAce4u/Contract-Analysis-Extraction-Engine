"""Document normalization: header/footer stripping, line-wrap/hyphen repair, and offset mapping."""

from collections import Counter
import re
from typing import List, Tuple

from src.models import NormalizedDocument, OffsetMapping, PageText, TableData

_PAGE_NUM_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|\d+\s*/\s*\d+|-\s*\d+\s*-|\d+)\s*$",
    re.IGNORECASE,
)
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\n([a-z])")
_INLINE_SPACES_RE = re.compile(r"[ \t\u00a0]+")
_EXCESS_BLANKS_RE = re.compile(r"\n{3,}")
_HEADING_LIKE_RE = re.compile(
    r"^(?:ARTICLE\s+[IVXLC0-9]+|SECTION\s+\d+|EXHIBIT\s+[A-Z0-9]+|SCHEDULE\s+[A-Z0-9]+|"
    r"APPENDIX\s+[A-Z0-9]+|\d+(?:\.\d+)*[.)]?\s+[A-Z]|[A-Z][A-Z0-9\s,&/\-]{2,60}$)"
)
_TABLE_MARKER_RE = re.compile(r"^\[TABLE\s+|^\|")


def _normalize_line_key(line: str) -> str:
    """Canonicalize a candidate header/footer line by replacing digits for repeat matching."""
    stripped = _INLINE_SPACES_RE.sub(" ", line.strip()).lower()
    return re.sub(r"\d+", "#", stripped)


def _detect_repeated_margins(
    pages: List[PageText],
    min_pages: int = 3,
    min_share: float = 0.5,
) -> Tuple[set[str], set[str]]:
    """Detect repeated headers (first non-empty line) and footers (last non-empty line)."""
    content_pages = [p for p in pages if not p.is_blank and p.text.strip()]
    if len(content_pages) < min_pages:
        return set(), set()

    threshold = max(min_pages, int(len(content_pages) * min_share))
    header_counts: Counter[str] = Counter()
    footer_counts: Counter[str] = Counter()

    for page in content_pages:
        lines = [ln.strip() for ln in page.text.splitlines() if ln.strip()]
        if not lines:
            continue
        first = lines[0]
        last = lines[-1]
        if not _TABLE_MARKER_RE.match(first) and len(first) <= 120:
            header_counts[_normalize_line_key(first)] += 1
        if len(lines) > 1 and not _TABLE_MARKER_RE.match(last) and len(last) <= 120:
            footer_counts[_normalize_line_key(last)] += 1

    repeated_headers = {k for k, c in header_counts.items() if c >= threshold and k}
    repeated_footers = {k for k, c in footer_counts.items() if c >= threshold and k}
    return repeated_headers, repeated_footers


def _repair_line_wraps(text: str) -> str:
    """Join broken mid-sentence wraps and hyphenated words without flattening headings or tables."""
    # Join hyphenated words split across a single newline (e.g., "confiden-\ntial").
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", text)

    lines = text.splitlines()
    if not lines:
        return ""

    rebuilt: List[str] = []
    for line in lines:
        stripped = _INLINE_SPACES_RE.sub(" ", line).strip()
        if not stripped:
            if rebuilt and rebuilt[-1] != "":
                rebuilt.append("")
            continue

        if not rebuilt or rebuilt[-1] == "":
            rebuilt.append(stripped)
            continue

        prev = rebuilt[-1]
        # Never merge across table rows, headings, or lines ending with sentence punctuation.
        if (
            _TABLE_MARKER_RE.match(prev)
            or _TABLE_MARKER_RE.match(stripped)
            or _HEADING_LIKE_RE.match(prev)
            or _HEADING_LIKE_RE.match(stripped)
            or prev.endswith((".", ":", ";", "!", "?"))
        ):
            rebuilt.append(stripped)
        elif stripped[0].islower() or stripped[0] in (",", ")", "]", ";"):
            rebuilt[-1] = f"{prev} {stripped}"
        else:
            rebuilt.append(stripped)

    return _EXCESS_BLANKS_RE.sub("\n\n", "\n".join(rebuilt)).strip()


def normalize_document(pages: List[PageText]) -> NormalizedDocument:
    """
    Normalize extracted PageText objects while preserving page boundaries,
    table structures, warnings, and normalized-to-raw offset mappings.
    """
    repeated_headers, repeated_footers = _detect_repeated_margins(pages)
    removed_headers_log: List[str] = []
    removed_footers_log: List[str] = []
    all_warnings: List[str] = []
    all_tables: List[TableData] = []
    normalized_pages: List[PageText] = []
    offset_mappings: List[OffsetMapping] = []

    full_parts: List[str] = []
    cursor = 0

    for page in pages:
        page_warnings = list(page.warnings)
        all_tables.extend(page.tables)

        if page.is_blank or not page.text.strip():
            all_warnings.extend(page_warnings)
            normalized_pages.append(
                page.model_copy(update={"text": "", "warnings": page_warnings})
            )
            continue

        raw_lines = page.text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
        # Strip repeated header/footer or standalone page numbers
        non_empty_indices = [i for i, ln in enumerate(raw_lines) if ln.strip()]
        drop_indices: set[int] = set()
        if non_empty_indices:
            first_i = non_empty_indices[0]
            first_line = raw_lines[first_i].strip()
            if (
                _normalize_line_key(first_line) in repeated_headers
                or _PAGE_NUM_RE.match(first_line)
            ):
                drop_indices.add(first_i)
                removed_headers_log.append(f"p.{page.page_number}: {first_line}")

            last_i = non_empty_indices[-1]
            if last_i != first_i:
                last_line = raw_lines[last_i].strip()
                if (
                    _normalize_line_key(last_line) in repeated_footers
                    or _PAGE_NUM_RE.match(last_line)
                ):
                    drop_indices.add(last_i)
                    removed_footers_log.append(f"p.{page.page_number}: {last_line}")

        filtered_lines = [
            ln for idx, ln in enumerate(raw_lines) if idx not in drop_indices
        ]
        cleaned = _repair_line_wraps("\n".join(filtered_lines))

        if cleaned:
            if full_parts:
                cursor += 2  # "\n\n" separator between pages
            norm_start = cursor
            norm_end = norm_start + len(cleaned)
            full_parts.append(cleaned)
            offset_mappings.append(
                OffsetMapping(
                    page_number=page.page_number,
                    norm_start=norm_start,
                    norm_end=norm_end,
                    raw_text=page.raw_text or page.text,
                )
            )
            cursor = norm_end

        if page.extraction_quality is not None and page.extraction_quality < 0.7:
            page_warnings.append(
                f"low_extraction_quality: page {page.page_number} quality={page.extraction_quality:.2f}"
            )

        all_warnings.extend(page_warnings)
        is_effectively_blank = page.is_blank or (
            not cleaned.strip()
            and not page.tables
            and page.extraction_method == "pymupdf_text"
        )
        normalized_pages.append(
            page.model_copy(
                update={
                    "text": cleaned,
                    "is_blank": is_effectively_blank,
                    "warnings": page_warnings,
                }
            )
        )

    return NormalizedDocument(
        pages=normalized_pages,
        full_text="\n\n".join(full_parts),
        removed_headers=removed_headers_log,
        removed_footers=removed_footers_log,
        warnings=all_warnings,
        tables=all_tables,
        offset_mappings=offset_mappings,
    )

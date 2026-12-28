"""Hierarchical legal document structure and amendment-metadata detection."""

import re
from typing import Dict, List, Optional, Tuple

from src.models import DocumentMetadata, NormalizedDocument, SectionNode, TableData

# Ordered from coarsest (level 1) to finest (level 3)
_ARTICLE_RE = re.compile(
    r"^\s*(ARTICLE|PART)\s+([IVXLC0-9]+)(?:\s*[-–:.]\s*(.+))?$",
    re.IGNORECASE,
)
_EXHIBIT_RE = re.compile(
    r"^\s*(EXHIBIT|SCHEDULE|APPENDIX|ANNEX|ADDENDUM)\s+([A-Z0-9\-]+)(?:\s*[-–:.]\s*(.+))?$",
    re.IGNORECASE,
)
_SECTION_WORD_RE = re.compile(
    r"^\s*SECTION\s+(\d+(?:\.\d+)*)(?:\s*[-–:.]\s*(.+))?$",
    re.IGNORECASE,
)
_NUMBERED_SECTION_RE = re.compile(
    r"^\s*(\d+(?:\.\d+){1,3})\.?\s+([A-Z][^\n]{1,90})$"
)
_SUBSECTION_ALPHA_RE = re.compile(
    r"^\s*(\d+\.\d+\([a-z0-9]+\)|\([a-z]\))\s+([A-Z][^\n]{1,90})$"
)
_TOP_NUMBERED_RE = re.compile(r"^\s*(\d+)\.\s+([A-Z][A-Za-z0-9\s,&/\-()]{2,80})$")
_ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9\s,&/\-()]{2,65}$")

_DEFINITIONS_RE = re.compile(
    r"\b(definitions?|defined\s+terms|interpretation)\b",
    re.IGNORECASE,
)
_AMENDMENT_TITLE_RE = re.compile(
    r"\b(first|second|third|fourth|fifth|amendment\s*(?:no\.?|#)?\s*(\d+)?|addendum)\b",
    re.IGNORECASE,
)
_ORDINAL_MAP = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_SUPERSEDES_RE = re.compile(
    r"\b(?:supersedes?|replaces?|amends?\s+and\s+restates?|modifies?|overrides?)\s+"
    r"([^.;\n]{4,120})",
    re.IGNORECASE,
)
_REF_RE = re.compile(
    r"\b(?:pursuant\s+to|as\s+amended\s+by|dated\s+as\s+of|original\s+agreement|master\s+services\s+agreement)\s*"
    r"([^.;\n]{0,90})",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},?\s+\d{4}|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{4}\b",
    re.IGNORECASE,
)


def normalize_heading(heading: str) -> str:
    """Normalize a heading string by stripping numbering prefixes and collapsing punctuation."""
    cleaned = re.sub(
        r"^(?:article|part|section|exhibit|schedule|appendix|annex|addendum)\s+[ivxlc0-9a-z.\-]+[\s\-–:.]*",
        "",
        heading.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"^\d+(?:\.\d+)*(?:\([a-z0-9]+\))?[\s.\-–:]*", "", cleaned)
    cleaned = re.sub(r"^\([a-z0-9]+\)\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned.lower())
    return re.sub(r"\s+", " ", cleaned).strip() or re.sub(r"\s+", " ", heading.lower()).strip()


def _classify_heading(line: str) -> Optional[Tuple[int, bool]]:
    """Return (hierarchy_level, is_exhibit_or_schedule) if line looks like a legal heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 110:
        return None
    # Skip table markers and sentences ending in periods (unless numbered heading)
    if stripped.startswith(("[TABLE ", "|")):
        return None

    if _EXHIBIT_RE.match(stripped):
        return 1, True
    if _ARTICLE_RE.match(stripped):
        return 1, False
    if _SECTION_WORD_RE.match(stripped):
        m = _SECTION_WORD_RE.match(stripped)
        depth = m.group(1).count(".") + 2 if m else 2
        return min(3, depth), False
    if _NUMBERED_SECTION_RE.match(stripped) and not stripped.endswith("."):
        m = _NUMBERED_SECTION_RE.match(stripped)
        depth = m.group(1).count(".") + 2 if m else 2
        return min(3, depth), False
    if _SUBSECTION_ALPHA_RE.match(stripped) and not stripped.endswith("."):
        return 3, False
    if _TOP_NUMBERED_RE.match(stripped) and not stripped.endswith("."):
        # Reject full prose sentences mistakenly starting with "1. The company shall..."
        word_count = len(stripped.split())
        if word_count <= 10:
            return 2, False
    if (
        _ALL_CAPS_HEADING_RE.match(stripped)
        and any(ch.isalpha() for ch in stripped)
        and len(stripped.split()) <= 8
        and stripped not in ("N/A", "TBD", "USA", "LLC", "INC")
    ):
        return 1, False
    return None


def _page_for_offset(offset: int, doc: NormalizedDocument) -> int:
    for m in doc.offset_mappings:
        if m.norm_start <= offset <= m.norm_end:
            return m.page_number
    if doc.offset_mappings:
        return doc.offset_mappings[-1].page_number
    return 1


def detect_structure(doc: NormalizedDocument) -> List[SectionNode]:
    """
    Build a hierarchical list of SectionNodes from a NormalizedDocument.
    Falls back to a single/page-based structure when no recognizable headings exist.
    """
    full_text = doc.full_text
    if not full_text.strip():
        return []

    # Collect (line_start_offset, line_end_offset, raw_line, level, is_exhibit)
    headings: List[Tuple[int, int, str, int, bool]] = []
    pos = 0
    for line in full_text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        # Require headings to stand alone (preceded by start or blank line or short block)
        classified = _classify_heading(stripped)
        if classified is not None:
            level, is_exhibit = classified
            headings.append((pos, pos + len(stripped), stripped.strip(), level, is_exhibit))
        pos += len(line)

    if not headings:
        # Fallback for headingless documents: emit one node per non-blank page
        nodes: List[SectionNode] = []
        for idx, m in enumerate(doc.offset_mappings, start=1):
            page_text = full_text[m.norm_start : m.norm_end].strip()
            if not page_text:
                continue
            page_tables = [t for t in doc.tables if t.page_number == m.page_number]
            section_path = [f"Page {m.page_number}"]
            for t in page_tables:
                t.section_path = list(section_path)
            nodes.append(
                SectionNode(
                    section_id=f"sec_p{m.page_number}_{idx}",
                    heading_raw=f"Page {m.page_number}",
                    heading_normalized=f"page {m.page_number}",
                    level=1,
                    section_path=section_path,
                    page_start=m.page_number,
                    page_end=m.page_number,
                    start_offset=m.norm_start,
                    end_offset=m.norm_end,
                    text=page_text,
                    is_definitions=bool(_DEFINITIONS_RE.search(page_text[:300])),
                    is_exhibit_or_schedule=False,
                    tables=page_tables,
                )
            )
        return nodes

    nodes = []
    stack: List[Tuple[int, str]] = []
    seen_ids: Dict[str, int] = {}

    # Preserve preamble text before the first detected heading
    first_start = headings[0][0]
    if first_start > 0 and full_text[:first_start].strip():
        preamble_text = full_text[:first_start].strip()
        p_start = _page_for_offset(0, doc)
        p_end = _page_for_offset(max(0, first_start - 1), doc)
        nodes.append(
            SectionNode(
                section_id="sec_preamble_0",
                heading_raw="Preamble",
                heading_normalized="preamble",
                level=1,
                section_path=["Preamble"],
                page_start=p_start,
                page_end=p_end,
                start_offset=0,
                end_offset=first_start,
                text=preamble_text,
                is_definitions=False,
                is_exhibit_or_schedule=False,
            )
        )

    for i, (h_start, _h_end, raw_heading, level, is_exhibit) in enumerate(headings):
        next_start = headings[i + 1][0] if i + 1 < len(headings) else len(full_text)
        section_text = full_text[h_start:next_start].strip()
        if not section_text:
            continue

        # Update hierarchy stack: pop levels >= current level
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, raw_heading))
        section_path = [entry[1] for entry in stack]

        norm = normalize_heading(raw_heading)
        # Disambiguate repeated headings using parent path + ordinal index
        path_key = " > ".join(normalize_heading(p) for p in section_path)
        count = seen_ids.get(path_key, 0) + 1
        seen_ids[path_key] = count
        slug = re.sub(r"[^a-z0-9]+", "_", path_key).strip("_")[:48] or "section"
        section_id = f"sec_{i + 1}_{slug}_{count}"

        p_start = _page_for_offset(h_start, doc)
        p_end = _page_for_offset(max(h_start, next_start - 1), doc)
        is_defs = bool(_DEFINITIONS_RE.search(raw_heading))

        nodes.append(
            SectionNode(
                section_id=section_id,
                heading_raw=raw_heading,
                heading_normalized=norm,
                level=level,
                section_path=section_path,
                page_start=p_start,
                page_end=p_end,
                start_offset=h_start,
                end_offset=next_start,
                text=section_text,
                is_definitions=is_defs,
                is_exhibit_or_schedule=is_exhibit,
            )
        )

    # Attach each structured table to the section whose page/offset contains its marker
    table_lookup: Dict[str, TableData] = {t.table_id: t for t in doc.tables}
    for node in nodes:
        for table_id in re.findall(r"\[TABLE\s+([^\s|\]]+)", node.text):
            tbl = table_lookup.get(table_id)
            if tbl:
                tbl.section_path = list(node.section_path)
                node.tables.append(tbl)

    return nodes


def detect_document_metadata(
    doc: NormalizedDocument,
    sections: List[SectionNode],
) -> DocumentMetadata:
    """Detect document type, date, amendment number, and explicit superseding references."""
    sample = doc.full_text[:3_000]
    first_lines = sample[:600]

    doc_type = "agreement"
    amendment_number: Optional[int] = None
    m_amend = _AMENDMENT_TITLE_RE.search(first_lines)
    if m_amend and ("amendment" in m_amend.group(0).lower() or "addendum" in m_amend.group(0).lower() or m_amend.group(1).lower() in _ORDINAL_MAP):
        if "addendum" in m_amend.group(0).lower():
            doc_type = "addendum"
        else:
            doc_type = "amendment"
        ordinal_word = m_amend.group(1).lower()
        if ordinal_word in _ORDINAL_MAP:
            amendment_number = _ORDINAL_MAP[ordinal_word]
        elif m_amend.group(2):
            amendment_number = int(m_amend.group(2))
    elif re.search(r"\bnon[-\s]?disclosure\s+agreement\b|\bNDA\b", first_lines, re.IGNORECASE):
        doc_type = "nda"
    elif re.search(r"\bmaster\s+services?\s+agreement\b|\bMSA\b", first_lines, re.IGNORECASE):
        doc_type = "msa"
    elif re.search(r"\bservice\s+level\s+agreement\b|\bSLA\b", first_lines, re.IGNORECASE):
        doc_type = "sla"
    elif any(s.is_exhibit_or_schedule for s in sections) and len(sections) <= 3:
        doc_type = "exhibit_or_schedule"

    date_match = _DATE_RE.search(sample)
    document_date = date_match.group(0) if date_match else None

    supersedes = list(dict.fromkeys(m.group(0).strip() for m in _SUPERSEDES_RE.finditer(doc.full_text)))[:10]
    references = list(dict.fromkeys(m.group(0).strip() for m in _REF_RE.finditer(doc.full_text)))[:10]

    precedence_notes: List[str] = []
    if doc_type in ("amendment", "addendum"):
        if supersedes:
            precedence_notes.append(
                f"Document appears to be an {doc_type} with {len(supersedes)} explicit modification/superseding reference(s)."
            )
        else:
            precedence_notes.append(
                f"Document appears to be an {doc_type}, but no explicit superseding clause was matched; verify precedence manually."
            )

    return DocumentMetadata(
        document_type=doc_type,
        document_date=document_date,
        amendment_number=amendment_number,
        supersedes=supersedes,
        references=references,
        precedence_notes=precedence_notes,
    )


def extract_definitions_sections(sections: List[SectionNode]) -> List[SectionNode]:
    """Return all sections identified as Definitions / Defined Terms (wherever they appear)."""
    return [s for s in sections if s.is_definitions]

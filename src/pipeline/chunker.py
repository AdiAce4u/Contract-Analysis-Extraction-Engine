"""Structure-aware, token-aware document chunker with separated overlap and context retrieval."""

import hashlib
import math
import re
from typing import Callable, List, Optional, Tuple

from src import config
from src.ingestion.structure_detector import extract_definitions_sections
from src.models import NormalizedDocument, SectionNode, TextChunk

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\"'])")
_TERM_DEF_RE = re.compile(r'["“]([A-Z][A-Za-z0-9\s\-/]{1,45})["”]')

TokenCounterFn = Callable[[str], int]


def estimate_tokens(text: str, provider: str = config.PROVIDER_GEMINI) -> int:
    """Conservative provider-specific token estimator (zero external dependencies)."""
    if not text:
        return 0
    pcfg = config.get_provider_config(provider)
    return int(math.ceil(len(text) / pcfg.chars_per_token_estimate))


def compute_request_budget(
    provider: str,
    system_prompt_tokens: int,
    context_tokens: int,
    schema_tokens: int,
    reserved_output_tokens: Optional[int] = None,
    min_chunk_tokens: int = config.MIN_CHUNK_TOKENS,
) -> int:
    """
    Compute remaining input token budget available for target chunk content.

    Budget is bounded by BOTH `max_input_tokens` and `tpm_limit - reserved_output_tokens`.
    Raises ValueError instead of silently ignoring overhead when too little room remains.
    """
    pcfg = config.get_provider_config(provider)
    out_reserve = (
        pcfg.max_output_tokens if reserved_output_tokens is None else reserved_output_tokens
    )
    input_ceiling = min(pcfg.max_input_tokens, pcfg.tpm_limit - out_reserve)
    overhead = (
        system_prompt_tokens
        + context_tokens
        + schema_tokens
        + pcfg.safety_margin_tokens
    )
    available = input_ceiling - overhead
    if available < min_chunk_tokens:
        raise ValueError(
            f"Prompt overhead leaves no room for document text "
            f"(provider={pcfg.provider}, input_ceiling={input_ceiling}, "
            f"overhead={overhead}, reserved_output={out_reserve}, "
            f"available={available}, min_chunk={min_chunk_tokens})."
        )
    return min(available, pcfg.chunk_max_input_tokens)


def build_preamble_context(
    doc: NormalizedDocument,
    sections: List[SectionNode],
    max_chars: int = config.PREAMBLE_CONTEXT_CHARS,
) -> str:
    """Extract compact opening preamble/parties context for carry-forward across chunks."""
    preamble_nodes = [s for s in sections if s.heading_normalized == "preamble"]
    if preamble_nodes:
        raw = "\n\n".join(s.text for s in preamble_nodes)
    else:
        raw = doc.full_text[:max_chars]
    return raw[:max_chars].strip()


def retrieve_relevant_definitions(
    chunk_text: str,
    definitions_sections: List[SectionNode],
    max_chars: int = config.MAX_REFERENCE_DEFINITIONS_CHARS,
) -> str:
    """
    Select only defined-term paragraphs from Definitions sections (even at end of doc)
    whose terms appear in chunk_text.
    """
    if not definitions_sections or max_chars <= 0:
        return ""

    chunk_lower = chunk_text.lower()
    matched_entries: List[str] = []
    seen: set[str] = set()
    used_chars = 0

    for sec in definitions_sections:
        for para in re.split(r"\n{2,}|\n(?=\s*[\"“])", sec.text):
            cleaned = para.strip()
            if not cleaned or cleaned in seen:
                continue
            terms = _TERM_DEF_RE.findall(cleaned)
            if terms and any(t.lower() in chunk_lower for t in terms):
                if used_chars + len(cleaned) + 2 > max_chars:
                    continue
                seen.add(cleaned)
                matched_entries.append(cleaned)
                used_chars += len(cleaned) + 2

    if not matched_entries:
        # Include a compact opening snippet only if total definitions are short.
        combined = "\n\n".join(s.text for s in definitions_sections)
        if len(combined) <= max_chars:
            return combined.strip()
        return ""
    return "\n\n".join(matched_entries).strip()


def _page_range_for_offsets(
    start_offset: int,
    end_offset: int,
    doc: NormalizedDocument,
) -> Tuple[int, int]:
    pages = [
        m.page_number
        for m in doc.offset_mappings
        if not (m.norm_end < start_offset or m.norm_start > end_offset)
    ]
    if pages:
        return min(pages), max(pages)
    if doc.offset_mappings:
        return doc.offset_mappings[0].page_number, doc.offset_mappings[-1].page_number
    return 1, 1


def _split_oversized_text(
    text: str,
    max_chars: int,
    max_tokens: int,
    token_counter: TokenCounterFn,
) -> List[Tuple[str, int, int]]:
    """
    Split text respecting hierarchy: paragraphs -> sentences -> hard char slice.
    Returns list of (piece_text, relative_start, relative_end).
    """
    def _fits(s: str) -> bool:
        return len(s) <= max_chars and token_counter(s) <= max_tokens

    if _fits(text):
        return [(text, 0, len(text))]

    # Level 1: Paragraphs
    units: List[Tuple[str, int, int]] = []
    para_cursor = 0
    for match in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]*)*", text):
        p_text = match.group(0)
        if p_text.strip():
            units.append((p_text, match.start(), match.end()))
        para_cursor = match.end()

    if not units:
        units = [(text, 0, len(text))]

    # Expand any oversized paragraph into sentences, then hard slices
    atomic_units: List[Tuple[str, int, int]] = []
    for u_text, u_start, u_end in units:
        if _fits(u_text):
            atomic_units.append((u_text, u_start, u_end))
            continue

        # Level 2: Sentences
        sent_parts = _SENTENCE_SPLIT_RE.split(u_text)
        if len(sent_parts) > 1:
            rel = u_start
            for sp in sent_parts:
                idx = text.find(sp, rel, u_end)
                sp_start = idx if idx >= 0 else rel
                sp_end = sp_start + len(sp)
                if _fits(sp):
                    atomic_units.append((sp, sp_start, sp_end))
                else:
                    atomic_units.extend(
                        _hard_slice(sp, sp_start, max_chars, max_tokens, token_counter)
                    )
                rel = sp_end
        else:
            # Level 3: Hard char slice (last resort)
            atomic_units.extend(
                _hard_slice(u_text, u_start, max_chars, max_tokens, token_counter)
            )

    # Greedily pack adjacent atomic units up to budget
    packed: List[Tuple[str, int, int]] = []
    cur_start: Optional[int] = None
    cur_end: Optional[int] = None
    for _, a_start, a_end in atomic_units:
        if cur_start is None:
            cur_start, cur_end = a_start, a_end
            continue
        candidate = text[cur_start:a_end]
        if _fits(candidate):
            cur_end = a_end
        else:
            packed.append((text[cur_start:cur_end], cur_start, cur_end))
            cur_start, cur_end = a_start, a_end
    if cur_start is not None and cur_end is not None:
        packed.append((text[cur_start:cur_end], cur_start, cur_end))
    return packed


def _hard_slice(
    text: str,
    base_offset: int,
    max_chars: int,
    max_tokens: int,
    token_counter: TokenCounterFn,
) -> List[Tuple[str, int, int]]:
    """Last-resort character slicer respecting both char and token ceilings."""
    pieces: List[Tuple[str, int, int]] = []
    step = max(100, max_chars)
    pos = 0
    total = len(text)
    while pos < total:
        end = min(total, pos + step)
        # Shrink if token estimate exceeds budget
        while end > pos + 50 and token_counter(text[pos:end]) > max_tokens:
            end = pos + max(50, int((end - pos) * 0.8))
        # Prefer breaking on whitespace near end
        if end < total:
            ws = text.rfind(" ", pos + int((end - pos) * 0.7), end)
            if ws > pos:
                end = ws
        pieces.append((text[pos:end], base_offset + pos, base_offset + end))
        pos = end
    return pieces


def _extract_boundary_overlap(
    prev_text: str,
    overlap_max_chars: int,
    overlap_max_tokens: int,
    token_counter: TokenCounterFn,
) -> str:
    """Grab trailing context snapped to paragraph or sentence boundary."""
    if not prev_text or overlap_max_chars <= 0 or overlap_max_tokens <= 0:
        return ""
    tail = prev_text[-overlap_max_chars:]
    # Prefer snapping forward to a paragraph break or sentence boundary
    para_break = tail.find("\n\n")
    if 0 <= para_break < len(tail) - 40:
        tail = tail[para_break + 2 :]
    else:
        sent_match = _SENTENCE_SPLIT_RE.search(tail)
        if sent_match and sent_match.start() < len(tail) - 40:
            tail = tail[sent_match.end() :]
    while tail and token_counter(tail) > overlap_max_tokens:
        nxt = tail.find(" ")
        if nxt < 0:
            tail = tail[len(tail) // 4 :]
            break
        tail = tail[nxt + 1 :]
    return tail.strip()


def chunk_document(
    doc: NormalizedDocument,
    sections: List[SectionNode],
    provider: str = config.PROVIDER_GEMINI,
    max_chunk_tokens: Optional[int] = None,
    max_chunk_chars: Optional[int] = None,
    overlap_tokens: Optional[int] = None,
    overlap_chars: int = config.CHUNK_OVERLAP_CHARS,
    token_counter: Optional[TokenCounterFn] = None,
) -> List[TextChunk]:
    """
    Build structure-aware, token-aware TextChunks keeping primary content
    strictly distinct from trailing contextual overlap.
    """
    if not doc.full_text.strip():
        return []

    pcfg = config.get_provider_config(provider)
    counter = token_counter or (lambda s: estimate_tokens(s, provider))
    target_tokens = max_chunk_tokens if max_chunk_tokens is not None else pcfg.chunk_max_input_tokens
    target_chars = max_chunk_chars if max_chunk_chars is not None else pcfg.chunk_max_chars
    ov_tokens = overlap_tokens if overlap_tokens is not None else pcfg.chunk_overlap_tokens

    # Step 1: Turn sections into atomic units fitting inside budget
    segments: List[Tuple[str, int, int, List[str]]] = []
    if sections:
        for sec in sections:
            if not sec.text.strip():
                continue
            pieces = _split_oversized_text(sec.text, target_chars, target_tokens, counter)
            for p_text, rel_s, rel_e in pieces:
                abs_s = sec.start_offset + rel_s
                abs_e = sec.start_offset + rel_e
                segments.append((p_text, abs_s, abs_e, list(sec.section_path)))
    else:
        pieces = _split_oversized_text(doc.full_text, target_chars, target_tokens, counter)
        for p_text, abs_s, abs_e in pieces:
            segments.append((p_text, abs_s, abs_e, ["Document"]))

    # Step 2: Pack consecutive section segments up to chunk budget
    grouped: List[Tuple[str, int, int, List[str]]] = []
    buf_texts: List[str] = []
    buf_start: Optional[int] = None
    buf_end: Optional[int] = None
    buf_paths: List[str] = []

    def _flush() -> None:
        if buf_texts and buf_start is not None and buf_end is not None:
            combined = "\n\n".join(buf_texts)
            unique_paths = list(dict.fromkeys(buf_paths))
            grouped.append((combined, buf_start, buf_end, unique_paths))

    for seg_text, seg_s, seg_e, seg_path in segments:
        if not buf_texts:
            buf_texts = [seg_text]
            buf_start = seg_s
            buf_end = seg_e
            buf_paths = [seg_path[-1]] if seg_path else []
            continue

        candidate = "\n\n".join(buf_texts) + "\n\n" + seg_text
        if len(candidate) <= target_chars and counter(candidate) <= target_tokens:
            buf_texts.append(seg_text)
            buf_end = seg_e
            if seg_path:
                buf_paths.append(seg_path[-1])
        else:
            _flush()
            buf_texts = [seg_text]
            buf_start = seg_s
            buf_end = seg_e
            buf_paths = [seg_path[-1]] if seg_path else []
    _flush()

    # Step 3: Materialize TextChunk objects with distinct contextual overlap
    total = len(grouped)
    chunks: List[TextChunk] = []
    for idx, (primary_text, s_off, e_off, sec_path) in enumerate(grouped):
        overlap_text = ""
        overlap_start: Optional[int] = None
        overlap_end: Optional[int] = None
        if idx > 0 and ov_tokens > 0 and overlap_chars > 0:
            prev_text, prev_s, prev_e, _ = grouped[idx - 1]
            overlap_text = _extract_boundary_overlap(
                prev_text, overlap_chars, ov_tokens, counter
            )
            if overlap_text:
                found_at = prev_text.rfind(overlap_text)
                if found_at >= 0:
                    overlap_start = prev_s + found_at
                    overlap_end = overlap_start + len(overlap_text)

        p_start, p_end = _page_range_for_offsets(s_off, e_off, doc)
        digest = hashlib.sha256(primary_text.encode("utf-8")).hexdigest()
        chunks.append(
            TextChunk(
                chunk_id=f"chunk_{idx + 1:03d}",
                chunk_index=idx + 1,
                total_chunks=total,
                page_start=p_start,
                page_end=p_end,
                section_path=sec_path,
                text=primary_text,
                overlap_text=overlap_text,
                char_count=len(primary_text),
                estimated_tokens=counter(primary_text),
                start_offset=s_off,
                end_offset=e_off,
                overlap_start=overlap_start,
                overlap_end=overlap_end,
                chunk_sha256=digest,
            )
        )
    return chunks

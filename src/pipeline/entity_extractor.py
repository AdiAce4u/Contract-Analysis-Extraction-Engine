"""Dedicated document-level entity extraction with quote evidence and distinct date types."""

import logging
from typing import List, Optional, Tuple

import json

from src import config
from src.llm.client import (
    LLMResult,
    UNTRUSTED_CONTRACT_SYSTEM_INSTRUCTION,
    _make_strict_json_schema,
    generate_structured,
)
from src.models import (
    DocumentEntitiesResult,
    DocumentMetadata,
    EntityExtraction,
    NormalizedDocument,
    SectionNode,
)
from src.pipeline.chunker import build_preamble_context, compute_request_budget, estimate_tokens

logger = logging.getLogger(__name__)


def _build_entity_source_excerpt(
    doc: NormalizedDocument,
    sections: List[SectionNode],
    max_chars: int = 12_000,
) -> str:
    """
    Assemble the highest-signal regions for global entity extraction:
    opening preamble, early pages, definitions, signature/execution tail, and exhibits summary.
    """
    parts: List[str] = []
    preamble = build_preamble_context(doc, sections, max_chars=min(3_500, max_chars // 3))
    if preamble:
        parts.append(f"[OPENING / PREAMBLE]\n{preamble}")

    # Include first two non-blank pages (parties, dates, recitals)
    early_budget = max_chars // 3
    used = 0
    for m in doc.offset_mappings[:3]:
        p_text = doc.full_text[m.norm_start : m.norm_end].strip()
        if not p_text or used >= early_budget:
            continue
        take = p_text[: early_budget - used]
        parts.append(f"[PAGE {m.page_number}]\n{take}")
        used += len(take)

    # Include concise snippets for key sections: term/renewal, payment, governing law, amendments
    key_terms = ("governing law", "jurisdiction", "venue", "term", "renewal", "payment", "fee", "price", "amend")
    key_budget = max_chars // 4
    used_key = 0
    for sec in sections:
        if any(k in sec.heading_normalized for k in key_terms) or sec.is_exhibit_or_schedule:
            if used_key >= key_budget:
                break
            snippet = sec.text[: min(900, key_budget - used_key)].strip()
            if snippet:
                label = " > ".join(sec.section_path)
                parts.append(f"[SECTION: {label} (p.{sec.page_start}-{sec.page_end})]\n{snippet}")
                used_key += len(snippet)

    # Include tail (execution/signature dates) if long document
    if len(doc.full_text) > 4_000:
        tail = doc.full_text[-1_800:].strip()
        parts.append(f"[DOCUMENT END / EXECUTION]\n{tail}")

    return "\n\n".join(parts)[:max_chars]


def extract_document_entities(
    doc: NormalizedDocument,
    sections: List[SectionNode],
    metadata: DocumentMetadata,
    api_key: str,
    provider: str = config.PROVIDER_GEMINI,
    model: Optional[str] = None,
) -> LLMResult[DocumentEntitiesResult]:
    """Extract global contract metadata separately from chunk-level findings."""
    pcfg = config.get_provider_config(provider)
    schema_obj = (
        _make_strict_json_schema(DocumentEntitiesResult.model_json_schema())
        if pcfg.provider == config.PROVIDER_GROQ
        else DocumentEntitiesResult.model_json_schema()
    )
    available_tokens = compute_request_budget(
        provider=pcfg.provider,
        system_prompt_tokens=estimate_tokens(UNTRUSTED_CONTRACT_SYSTEM_INSTRUCTION, pcfg.provider),
        context_tokens=estimate_tokens("TASK: Extract document-level contract entities.\n" * 6, pcfg.provider),
        schema_tokens=estimate_tokens(json.dumps(schema_obj), pcfg.provider),
        reserved_output_tokens=pcfg.max_output_tokens,
    )
    max_chars = min(14_000, pcfg.chunk_max_chars, int(available_tokens * pcfg.chars_per_token_estimate))
    excerpt = _build_entity_source_excerpt(doc, sections, max_chars=max_chars)

    meta_note = (
        f"Detected document_type={metadata.document_type}, "
        f"amendment_number={metadata.amendment_number}, "
        f"document_date_hint={metadata.document_date}"
    )

    prompt = (
        "TASK: Extract ONLY document-level contract entities from the excerpts below.\n"
        "Strict rules:\n"
        "1. Keep different date types strictly separate: effective_date vs execution_date vs "
        "commencement_date vs expiration_date vs renewal_date. Never conflate them.\n"
        "2. If an entity is not explicitly supported in the text, return null (do NOT invent values).\n"
        "3. Every non-null entity MUST include source_page, source_section, verbatim source_quote, and confidence (high/medium/low).\n"
        "4. Include amendment/superseding references only when explicit modifying text is quoted.\n"
        f"Heuristic metadata note (verify against text): {meta_note}\n\n"
        "<<<DOCUMENT_EXCERPTS_START>>>\n"
        f"{excerpt}\n"
        "<<<DOCUMENT_EXCERPTS_END>>>\n"
    )
    return generate_structured(
        prompt=prompt,
        response_schema=DocumentEntitiesResult,
        provider=provider,
        api_key=api_key,
        model=model,
    )


def entities_result_to_legacy(
    res: Optional[DocumentEntitiesResult],
) -> Tuple[EntityExtraction, List]:
    """Map DocumentEntitiesResult to backward-compatible EntityExtraction plus flat evidence list."""
    if res is None:
        return EntityExtraction(), []

    party_names = [p.value for p in res.parties if p.value]
    amounts = [f.value for f in res.financial_amounts if f.value]

    legacy = EntityExtraction(
        Party_Name=", ".join(party_names) if party_names else None,
        Effective_Date=res.effective_date.value if res.effective_date else None,
        Financial_Amount="; ".join(amounts) if amounts else None,
        Governing_Law=res.governing_law.value if res.governing_law else None,
        Execution_Date=res.execution_date.value if res.execution_date else None,
        Commencement_Date=res.commencement_date.value if res.commencement_date else None,
        Expiration_Date=res.expiration_date.value if res.expiration_date else None,
        Renewal_Date=res.renewal_date.value if res.renewal_date else None,
        Jurisdiction=res.jurisdiction.value if res.jurisdiction else None,
        Contract_Type=res.contract_type.value if res.contract_type else None,
    )

    evidence = [
        *res.parties,
        *res.financial_amounts,
        *res.definitions,
        *res.amendment_references,
    ]
    for single in (
        res.contract_type,
        res.effective_date,
        res.execution_date,
        res.commencement_date,
        res.expiration_date,
        res.renewal_date,
        res.governing_law,
        res.jurisdiction,
    ):
        if single is not None:
            evidence.append(single)
    return legacy, evidence

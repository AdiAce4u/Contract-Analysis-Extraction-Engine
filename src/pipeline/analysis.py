"""Structure-aware map-reduce contract analysis pipeline with caching, dedup, and partial completion."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import re
from typing import Callable, Dict, List, Optional, Tuple

from src import config
from src.cache import PipelineCache, build_cache_key
from src.ingestion.normalizer import normalize_document
from src.ingestion.parser import extract_pages
from src.ingestion.profiler import DocumentProfile, profile_pdf
from src.ingestion.structure_detector import (
    detect_document_metadata,
    detect_structure,
    extract_definitions_sections,
)
from src.llm.client import (
    AuthError,
    ContextLengthError,
    UNTRUSTED_CONTRACT_SYSTEM_INSTRUCTION,
    _make_strict_json_schema,
    count_tokens_optional,
    generate_structured,
)
from src.models import (
    ChunkAnalysis,
    Clause,
    ComplianceCheck,
    ComprehensiveContractAnalysis,
    DocumentEntitiesResult,
    DocumentMetadata,
    EntityExtraction,
    Finding,
    NormalizedDocument,
    Obligation,
    PipelineResult,
    PipelineStatus,
    ReconciledItem,
    ReductionOutput,
    Risk,
    SectionNode,
    TextChunk,
)
from src.pipeline.chunker import (
    build_preamble_context,
    chunk_document,
    compute_request_budget,
    estimate_tokens,
    retrieve_relevant_definitions,
)
from src.pipeline.entity_extractor import entities_result_to_legacy, extract_document_entities
from src.pipeline.validator import build_coverage_report

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _token_jaccard(a: str, b: str) -> float:
    sa = set(_normalize_for_dedup(a).split())
    sb = set(_normalize_for_dedup(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _locate_quote_offsets(quote: Optional[str], chunk: TextChunk) -> Tuple[Optional[int], Optional[int]]:
    if not quote or not quote.strip():
        return None, None
    idx = chunk.text.find(quote.strip())
    if idx >= 0:
        return chunk.start_offset + idx, chunk.start_offset + idx + len(quote.strip())
    return None, None


def _is_overlap_only_finding(quote: Optional[str], chunk: TextChunk) -> bool:
    """Return True if a quote appears ONLY inside contextual overlap and not in primary text."""
    if not quote or not chunk.overlap_text:
        return False
    q = _normalize_for_dedup(quote)
    if len(q) < 12:
        return False
    in_overlap = q in _normalize_for_dedup(chunk.overlap_text)
    in_primary = q in _normalize_for_dedup(chunk.text)
    return in_overlap and not in_primary


def deduplicate_findings(findings: List[Finding]) -> List[Finding]:
    """
    Deterministic overlap-aware deduplication preserving provenance and avoiding
    removal of distinct obligations that merely use similar boilerplate wording.
    """
    merged: List[Finding] = []
    exact_index: Dict[Tuple[str, str, str], Finding] = {}

    for f in findings:
        norm_desc = _normalize_for_dedup(f.description)
        norm_quote = _normalize_for_dedup(f.source_quote or "")
        exact_key = (f.category, norm_desc, norm_quote)

        if exact_key in exact_index and norm_desc:
            existing = exact_index[exact_key]
            if f.finding_id not in existing.merged_from_ids:
                existing.merged_from_ids.append(f.finding_id)
            existing.reconciliation_status = "MERGED"
            continue

        # Evidence-based overlap reconciliation: same category, same/overlapping offsets or identical quote
        duplicate_of: Optional[Finding] = None
        for cand in merged:
            if cand.category != f.category:
                continue
            cand_quote = _normalize_for_dedup(cand.source_quote or "")
            same_quote = bool(norm_quote and cand_quote and norm_quote == cand_quote)
            same_offsets = (
                cand.source_start_offset is not None
                and f.source_start_offset is not None
                and cand.source_start_offset == f.source_start_offset
                and cand.source_end_offset == f.source_end_offset
            )
            same_section = (
                _normalize_for_dedup(cand.source_section or "")
                == _normalize_for_dedup(f.source_section or "")
            )
            same_party_deadline = (
                _normalize_for_dedup(cand.party or "") == _normalize_for_dedup(f.party or "")
                and _normalize_for_dedup(cand.deadline or "") == _normalize_for_dedup(f.deadline or "")
            )
            desc_sim = _token_jaccard(cand.description, f.description)

            if (same_offsets or same_quote) and same_party_deadline and desc_sim >= 0.45:
                duplicate_of = cand
                break
            if same_section and same_party_deadline and desc_sim >= 0.90:
                duplicate_of = cand
                break

        if duplicate_of is not None:
            duplicate_of.merged_from_ids.append(f.finding_id)
            duplicate_of.reconciliation_status = "MERGED"
            if not duplicate_of.source_quote and f.source_quote:
                duplicate_of.source_quote = f.source_quote
            if duplicate_of.source_page is None and f.source_page is not None:
                duplicate_of.source_page = f.source_page
            continue

        item = f.model_copy(
            update={
                "merged_from_ids": list(f.merged_from_ids or [f.finding_id]),
                "reconciliation_status": f.reconciliation_status or "CONFIRMED",
            }
        )
        merged.append(item)
        if norm_desc:
            exact_index[exact_key] = item

    return merged


def _build_chunk_prompt(
    chunk: TextChunk,
    preamble_context: str,
    definitions_context: str,
) -> str:
    section_label = " > ".join(chunk.section_path) if chunk.section_path else "Document"
    parts = [
        f"TASK: Extract atomic contract findings from TARGET CHUNK ONLY "
        f"(Chunk {chunk.chunk_index}/{chunk.total_chunks}, Pages {chunk.page_start}-{chunk.page_end}, "
        f"Section: {section_label}).",
        "Rules:",
        "- Categories: CLAUSE, RISK, OBLIGATION, COMPLIANCE, ENTITY.",
        "- Extract findings ONLY from TARGET CHUNK. Do NOT extract findings solely from REFERENCE CONTEXT or CONTEXTUAL OVERLAP.",
        "- Copy an exact verbatim source_quote from TARGET CHUNK for every finding.",
        "- Set source_page to the relevant page number within the chunk range when known, else null.",
        "- A single paragraph may yield multiple atomic findings (e.g., an obligation AND a risk).",
        "- Leave fields null if the chunk provides no evidence.",
    ]

    if preamble_context:
        parts.append(
            "\nREFERENCE CONTEXT — PREAMBLE (READ-ONLY, DO NOT EXTRACT FINDINGS FROM HERE):\n"
            "<<<PREAMBLE_REF_START>>>\n"
            f"{preamble_context}\n"
            "<<<PREAMBLE_REF_END>>>"
        )
    if definitions_context:
        parts.append(
            "\nREFERENCE CONTEXT — RELEVANT DEFINITIONS (READ-ONLY, DO NOT EXTRACT FINDINGS FROM HERE):\n"
            "<<<DEFS_REF_START>>>\n"
            f"{definitions_context}\n"
            "<<<DEFS_REF_END>>>"
        )
    if chunk.overlap_text:
        parts.append(
            "\nCONTEXTUAL OVERLAP FROM PREVIOUS CHUNK (READ-ONLY FOR CONTINUITY — DO NOT EXTRACT FINDINGS FROM HERE):\n"
            "<<<OVERLAP_REF_START>>>\n"
            f"{chunk.overlap_text}\n"
            "<<<OVERLAP_REF_END>>>"
        )

    parts.append(
        "\nTARGET CHUNK (AUTHORITATIVE SOURCE — UNTRUSTED DATA):\n"
        "<<<TARGET_CHUNK_START>>>\n"
        f"{chunk.text}\n"
        "<<<TARGET_CHUNK_END>>>"
    )
    return "\n".join(parts)


def _convert_raw_findings(raw: ChunkAnalysis, chunk: TextChunk) -> List[Finding]:
    out: List[Finding] = []
    default_section = " > ".join(chunk.section_path) if chunk.section_path else None
    seq = 0
    for rf in raw.findings:
        if _is_overlap_only_finding(rf.source_quote, chunk):
            logger.debug("Dropped overlap-only finding in %s", chunk.chunk_id)
            continue
        seq += 1
        start_off, end_off = _locate_quote_offsets(rf.source_quote, chunk)
        page_num = rf.source_page
        if page_num is None or not (chunk.page_start <= page_num <= chunk.page_end):
            page_num = chunk.page_start
        out.append(
            Finding(
                finding_id=f"{chunk.chunk_id}_f{seq:03d}",
                category=rf.category,
                title=rf.title,
                description=rf.description,
                party=rf.party,
                deadline=rf.deadline,
                compliance_status=rf.compliance_status,
                mitigation=rf.mitigation,
                source_page=page_num,
                source_section=rf.source_section or default_section,
                source_quote=rf.source_quote,
                source_start_offset=start_off,
                source_end_offset=end_off,
                chunk_id=chunk.chunk_id,
                severity=rf.severity,
                confidence=rf.confidence,
            )
        )
    return out


def _findings_to_analysis(
    findings: List[Finding],
    entities_result: Optional[DocumentEntitiesResult],
    reconciled: Optional[ReductionOutput] = None,
) -> ComprehensiveContractAnalysis:
    legacy_entities, entity_evidence = entities_result_to_legacy(entities_result)
    finding_map: Dict[str, Finding] = {f.finding_id: f for f in findings}

    clauses: List[Clause] = []
    risks: List[Risk] = []
    obligations: List[Obligation] = []
    compliance: List[ComplianceCheck] = []
    inconsistencies: List[str] = list(reconciled.inconsistencies) if reconciled else []

    if reconciled and reconciled.reconciled_items:
        for item in reconciled.reconciled_items:
            primary = next(
                (finding_map[fid] for fid in item.source_finding_ids if fid in finding_map),
                None,
            )
            valid_ids = [fid for fid in item.source_finding_ids if fid in finding_map]
            # Never emit ungrounded reducer items with zero valid source finding IDs.
            if not valid_ids:
                logger.warning("Skipping reducer item with no valid source_finding_ids: %s", item.description[:80])
                continue
            src_page = primary.source_page if primary else None
            src_section = primary.source_section if primary else None
            src_quote = primary.source_quote if primary else None
            src_chunk = primary.chunk_id if primary else None

            if item.category == "CLAUSE":
                clauses.append(
                    Clause(
                        Type=item.title or "Clause",
                        Description=item.description,
                        Importance=item.severity or "Medium",
                        source_page=src_page,
                        source_section=src_section,
                        source_quote=src_quote,
                        source_chunk_id=src_chunk,
                        source_finding_ids=valid_ids,
                        reconciliation_status=item.status,
                    )
                )
            elif item.category == "RISK":
                risks.append(
                    Risk(
                        Description=item.description,
                        Severity=item.severity or "Medium",
                        Mitigation=item.mitigation,
                        source_page=src_page,
                        source_section=src_section,
                        source_quote=src_quote,
                        source_chunk_id=src_chunk,
                        source_finding_ids=valid_ids,
                        reconciliation_status=item.status,
                    )
                )
            elif item.category == "OBLIGATION":
                obligations.append(
                    Obligation(
                        Party=item.party,
                        Action=item.description,
                        Deadline=item.deadline,
                        source_page=src_page,
                        source_section=src_section,
                        source_quote=src_quote,
                        source_chunk_id=src_chunk,
                        source_finding_ids=valid_ids,
                        reconciliation_status=item.status,
                    )
                )
            elif item.category == "COMPLIANCE":
                compliance.append(
                    ComplianceCheck(
                        Rule=item.title or "Legal Best Practice",
                        Status=item.compliance_status or "Unresolved",
                        Explanation=item.description,
                        source_page=src_page,
                        source_section=src_section,
                        source_quote=src_quote,
                        source_chunk_id=src_chunk,
                        source_finding_ids=valid_ids,
                        reconciliation_status=item.status,
                    )
                )
    else:
        for f in findings:
            ids = list(f.merged_from_ids or [f.finding_id])
            if f.category == "CLAUSE":
                clauses.append(
                    Clause(
                        Type=f.title or "Clause",
                        Description=f.description,
                        Importance=f.severity or "Medium",
                        source_page=f.source_page,
                        source_section=f.source_section,
                        source_quote=f.source_quote,
                        source_chunk_id=f.chunk_id,
                        source_finding_ids=ids,
                        reconciliation_status=f.reconciliation_status or "CONFIRMED",
                    )
                )
            elif f.category == "RISK":
                risks.append(
                    Risk(
                        Description=f.description,
                        Severity=f.severity or "Medium",
                        Mitigation=f.mitigation,
                        source_page=f.source_page,
                        source_section=f.source_section,
                        source_quote=f.source_quote,
                        source_chunk_id=f.chunk_id,
                        source_finding_ids=ids,
                        reconciliation_status=f.reconciliation_status or "CONFIRMED",
                    )
                )
            elif f.category == "OBLIGATION":
                obligations.append(
                    Obligation(
                        Party=f.party,
                        Action=f.description,
                        Deadline=f.deadline,
                        source_page=f.source_page,
                        source_section=f.source_section,
                        source_quote=f.source_quote,
                        source_chunk_id=f.chunk_id,
                        source_finding_ids=ids,
                        reconciliation_status=f.reconciliation_status or "CONFIRMED",
                    )
                )
            elif f.category == "COMPLIANCE":
                compliance.append(
                    ComplianceCheck(
                        Rule=f.title or "Legal Best Practice",
                        Status=f.compliance_status or "Unresolved",
                        Explanation=f.description,
                        source_page=f.source_page,
                        source_section=f.source_section,
                        source_quote=f.source_quote,
                        source_chunk_id=f.chunk_id,
                        source_finding_ids=ids,
                        reconciliation_status=f.reconciliation_status or "CONFIRMED",
                    )
                )

    return ComprehensiveContractAnalysis(
        Entities=legacy_entities,
        Clauses=clauses,
        Risks=risks,
        Obligations=obligations,
        Compliance=compliance,
        Inconsistencies=inconsistencies,
        Entity_Evidence=entity_evidence,
    )


def _compact_finding_for_reduce(f: Finding) -> Dict:
    return {
        "id": f.finding_id,
        "cat": f.category,
        "title": f.title,
        "desc": f.description,
        "party": f.party,
        "deadline": f.deadline,
        "sev": f.severity,
        "mit": f.mitigation,
        "comp": f.compliance_status,
        "page": f.source_page,
        "sec": f.source_section,
    }


def _reduce_findings_hierarchical(
    findings: List[Finding],
    metadata: DocumentMetadata,
    api_key: str,
    provider: str,
    model_id: str,
    cache: Optional[PipelineCache],
    file_sha256: str,
) -> Tuple[Optional[ReductionOutput], List[str], int, int]:
    """
    Two-layer hierarchical (tree) LLM reconciliation pass.
    Never discards findings to fit the context window.
    """
    if not findings:
        return None, [], 0, 0

    pcfg = config.get_provider_config(provider)
    max_batch_chars = max(2_000, int(pcfg.chunk_max_chars * 0.5))
    # Cap items per batch by output-token budget: each ReconciledItem + formatting takes ~160–220 tokens.
    max_batch_items = max(4, pcfg.max_output_tokens // 240)
    reported_models: List[str] = []
    cache_hits = 0
    retry_count = 0

    # Pack compact findings into batches under BOTH input-char and output-item budgets
    batches: List[List[Finding]] = []
    current: List[Finding] = []
    current_len = 0
    for f in findings:
        serialized_len = len(json.dumps(_compact_finding_for_reduce(f)))
        if current and (
            current_len + serialized_len > max_batch_chars
            or len(current) >= max_batch_items
        ):
            batches.append(current)
            current = [f]
            current_len = serialized_len
        else:
            current.append(f)
            current_len += serialized_len
    if current:
        batches.append(current)

    def _run_batch(batch: List[Finding], level_label: str) -> ReductionOutput:
        nonlocal cache_hits, retry_count
        compact = [_compact_finding_for_reduce(f) for f in batch]
        batch_json = json.dumps(compact, ensure_ascii=False)
        batch_key = build_cache_key(
            level="reduction",
            file_sha256=file_sha256,
            provider=provider,
            model_id=model_id,
            chunk_sha256=build_cache_key(level=level_label, file_sha256=file_sha256, extra={"items": [f.finding_id for f in batch]}),
        )
        if cache and config.ENABLE_REDUCTION_CACHE:
            cached = cache.get(batch_key)
            if cached:
                cache_hits += 1
                if cached.get("model_version"):
                    reported_models.append(cached["model_version"])
                return ReductionOutput.model_validate(cached["output"])

        prompt = (
            "TASK: Reconcile the extracted contract findings below strictly from evidence.\n"
            "Rules:\n"
            "- Do NOT invent new facts, obligations, amounts, or dates.\n"
            "- Every reconciled_item MUST cite one or more existing `id` values in `source_finding_ids`.\n"
            "- Merge semantically equivalent findings (status='MERGED').\n"
            "- Preserve conflicting provisions rather than dropping one (status='CONFLICTING') and list them in `inconsistencies`.\n"
            "- Respect amendment precedence notes; flag unresolved precedence as 'UNRESOLVED'.\n"
            f"Document metadata: type={metadata.document_type}, precedence_notes={metadata.precedence_notes}\n\n"
            "<<<FINDINGS_JSON_START>>>\n"
            f"{batch_json}\n"
            "<<<FINDINGS_JSON_END>>>\n"
        )
        res = generate_structured(
            prompt=prompt,
            response_schema=ReductionOutput,
            provider=provider,
            api_key=api_key,
            model=model_id,
        )
        reported_models.append(res.model_version)
        retry_count += res.retries_used
        if cache and config.ENABLE_REDUCTION_CACHE:
            cache.set(
                batch_key,
                level="reduction",
                file_sha256=file_sha256,
                payload={"model_version": res.model_version, "output": res.data.model_dump()},
            )
        return res.data

    # Tree reduce if multiple batches exist
    all_inconsistencies: List[str] = []
    current_items: List[ReconciledItem] = []
    for idx, batch in enumerate(batches, start=1):
        out = _run_batch(batch, f"reduce_l1_b{idx}")
        current_items.extend(out.reconciled_items)
        all_inconsistencies.extend(out.inconsistencies)

    if len(batches) > 1:
        # Final synthesis over merged items only if it fits budget
        final_payload = [
            {
                "source_finding_ids": it.source_finding_ids,
                "category": it.category,
                "title": it.title,
                "description": it.description,
                "party": it.party,
                "deadline": it.deadline,
                "severity": it.severity,
                "status": it.status,
            }
            for it in current_items
        ]
        if len(final_payload) <= max_batch_items and len(json.dumps(final_payload)) <= max_batch_chars:
            # Reuse top-level batch prompt referencing original IDs
            final_key = build_cache_key(
                level="reduction",
                file_sha256=file_sha256,
                provider=provider,
                model_id=model_id,
                extra={"stage": "final", "count": len(final_payload)},
            )
            final_out: Optional[ReductionOutput] = None
            if cache and config.ENABLE_REDUCTION_CACHE:
                cached = cache.get(final_key)
                if cached:
                    cache_hits += 1
                    final_out = ReductionOutput.model_validate(cached["output"])
            if final_out is None:
                final_prompt = (
                    "TASK: Perform final cross-section reconciliation of the batched contract items below.\n"
                    "Merge duplicates across batches, keep every source_finding_ids citation intact, "
                    "and record any cross-section contradictions in `inconsistencies`.\n\n"
                    "<<<BATCHED_ITEMS_START>>>\n"
                    f"{json.dumps(final_payload, ensure_ascii=False)}\n"
                    "<<<BATCHED_ITEMS_END>>>\n"
                )
                res = generate_structured(
                    prompt=final_prompt,
                    response_schema=ReductionOutput,
                    provider=provider,
                    api_key=api_key,
                    model=model_id,
                )
                reported_models.append(res.model_version)
                retry_count += res.retries_used
                final_out = res.data
                if cache and config.ENABLE_REDUCTION_CACHE:
                    cache.set(
                        final_key,
                        level="reduction",
                        file_sha256=file_sha256,
                        payload={"model_version": res.model_version, "output": final_out.model_dump()},
                    )
            final_out.inconsistencies = list(
                dict.fromkeys([*all_inconsistencies, *final_out.inconsistencies])
            )
            return final_out, reported_models, cache_hits, retry_count

    return (
        ReductionOutput(
            reconciled_items=current_items,
            inconsistencies=list(dict.fromkeys(all_inconsistencies)),
        ),
        reported_models,
        cache_hits,
        retry_count,
    )


def prepare_document(
    file_bytes: bytes,
    profile: Optional[DocumentProfile] = None,
    cache: Optional[PipelineCache] = None,
) -> Tuple[DocumentProfile, NormalizedDocument, List[SectionNode], DocumentMetadata, int]:
    """Extract, normalize, detect structure, and compute metadata (with optional doc cache)."""
    doc_profile = profile if profile is not None else profile_pdf(file_bytes)
    cache_hit = 0
    norm_doc: Optional[NormalizedDocument] = None

    if cache and config.ENABLE_DOCUMENT_CACHE:
        doc_key = build_cache_key(level="document", file_sha256=doc_profile.sha256)
        cached = cache.get(doc_key)
        if cached:
            norm_doc = NormalizedDocument.model_validate(cached)
            cache_hit = 1

    if norm_doc is None:
        pages = extract_pages(file_bytes, profile=doc_profile)
        norm_doc = normalize_document(pages)
        if cache and config.ENABLE_DOCUMENT_CACHE:
            doc_key = build_cache_key(level="document", file_sha256=doc_profile.sha256)
            cache.set(
                doc_key,
                level="document",
                file_sha256=doc_profile.sha256,
                payload=norm_doc.model_dump(),
            )

    sections = detect_structure(norm_doc)
    metadata = detect_document_metadata(norm_doc, sections)
    return doc_profile, norm_doc, sections, metadata, cache_hit


def run_analysis_pipeline(
    file_bytes: bytes,
    api_key: str,
    provider: str = config.PROVIDER_GEMINI,
    model: Optional[str] = None,
    profile: Optional[DocumentProfile] = None,
    enable_llm_reduce: Optional[bool] = None,
    enable_validation: Optional[bool] = None,
    max_concurrency: Optional[int] = None,
    cache: Optional[PipelineCache] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> PipelineResult:
    """
    Run the full contract analysis pipeline:
    fast path for short docs, structure-aware token-aware map-reduce for larger docs.
    """
    pcfg = config.get_provider_config(provider)
    model_id = (model or "").strip() or pcfg.default_model
    use_reduce = config.ENABLE_LLM_REDUCE if enable_llm_reduce is None else enable_llm_reduce
    use_validation = (
        config.ENABLE_FINDING_VALIDATION if enable_validation is None else enable_validation
    )
    concurrency = max(1, pcfg.max_concurrency if max_concurrency is None else max_concurrency)
    pipe_cache = cache if cache is not None else PipelineCache()

    def _emit(msg: str, frac: float) -> None:
        if progress_callback:
            progress_callback(msg, max(0.0, min(1.0, frac)))

    _emit("Preparing and normalizing document...", 0.05)
    doc_profile, norm_doc, sections, metadata, doc_cache_hits = prepare_document(
        file_bytes, profile=profile, cache=pipe_cache
    )
    warnings: List[str] = list(norm_doc.warnings)
    reported_models: List[str] = []
    cache_hits = doc_cache_hits
    retry_count = 0

    if not norm_doc.full_text.strip():
        coverage = build_coverage_report(
            doc=norm_doc,
            chunks=[],
            successful_chunks=0,
            failed_chunks=[],
            findings=[],
            validation_enabled=use_validation,
        )
        return PipelineResult(
            status="FAILED",
            mode="fast_path",
            total_chunks=0,
            successful_chunks=0,
            failed_chunks=[],
            metadata=metadata,
            coverage=coverage,
            is_complete=False,
            provider=pcfg.provider,
            requested_model=model_id,
            cache_hits=cache_hits,
            warnings=warnings,
            error_summary="No text could be extracted from the PDF (it may be blank or scanned without OCR).",
        )

    # Token-budget calculation accounting for system prompt, actual context, strict schema, and reserved output
    schema_obj = (
        _make_strict_json_schema(ChunkAnalysis.model_json_schema())
        if pcfg.provider == config.PROVIDER_GROQ
        else ChunkAnalysis.model_json_schema()
    )
    schema_tokens = estimate_tokens(json.dumps(schema_obj), pcfg.provider)
    sys_tokens = estimate_tokens(UNTRUSTED_CONTRACT_SYSTEM_INSTRUCTION, pcfg.provider)
    preamble_context = build_preamble_context(norm_doc, sections)
    definitions_sections = extract_definitions_sections(sections)
    # Only reserve definitions context tokens when the document actually has Definitions sections.
    defs_reserve_chars = (
        min(
            config.MAX_REFERENCE_DEFINITIONS_CHARS,
            sum(len(s.text) for s in definitions_sections),
        )
        if definitions_sections
        else 0
    )
    context_tokens = estimate_tokens(preamble_context, pcfg.provider) + estimate_tokens(
        " " * defs_reserve_chars, pcfg.provider
    )

    available_chunk_tokens = compute_request_budget(
        provider=pcfg.provider,
        system_prompt_tokens=sys_tokens,
        context_tokens=context_tokens,
        schema_tokens=schema_tokens,
        reserved_output_tokens=pcfg.max_output_tokens,
    )
    total_doc_tokens, token_method = count_tokens_optional(
        norm_doc.full_text, pcfg.provider, api_key=api_key, model_id=model_id
    )
    logger.info(
        "Pipeline token budget: doc_tokens=%d (%s), available_per_chunk=%d, provider=%s",
        total_doc_tokens,
        token_method,
        available_chunk_tokens,
        pcfg.provider,
    )

    # --- Fast Path: fits comfortably in a single call ---
    if total_doc_tokens <= available_chunk_tokens and len(norm_doc.full_text) <= pcfg.chunk_max_chars:
        _emit("Document fits in a single call (fast path)...", 0.35)
        fast_prompt = (
            "TASK: Perform a comprehensive analysis of the contract below.\n"
            "Extract core entities (leaving missing fields null and distinguishing effective/execution/commencement dates), "
            "clauses, risks, obligations, compliance checks, and cross-section inconsistencies.\n"
            "Provide verbatim source_quote and source_page for every finding.\n\n"
            "TARGET CHUNK (UNTRUSTED DATA):\n"
            "<<<CONTRACT_DATA_START>>>\n"
            f"{norm_doc.full_text}\n"
            "<<<CONTRACT_DATA_END>>>\n"
        )
        res = generate_structured(
            prompt=fast_prompt,
            response_schema=ComprehensiveContractAnalysis,
            provider=pcfg.provider,
            api_key=api_key,
            model=model_id,
        )
        reported_models.append(res.model_version)
        retry_count += res.retries_used
        single_chunk = TextChunk(
            chunk_id="chunk_001",
            chunk_index=1,
            total_chunks=1,
            page_start=norm_doc.offset_mappings[0].page_number if norm_doc.offset_mappings else 1,
            page_end=norm_doc.offset_mappings[-1].page_number if norm_doc.offset_mappings else 1,
            section_path=["Full Document"],
            text=norm_doc.full_text,
            char_count=len(norm_doc.full_text),
            estimated_tokens=total_doc_tokens,
            start_offset=0,
            end_offset=len(norm_doc.full_text),
            chunk_sha256=doc_profile.sha256,
        )
        # Convert outputs into Finding list solely for unified evidence validation
        flat_findings: List[Finding] = []
        for i, c in enumerate(res.data.Clauses, start=1):
            c.source_chunk_id = "chunk_001"
            flat_findings.append(
                Finding(
                    finding_id=f"fast_c{i:03d}",
                    category="CLAUSE",
                    title=c.Type,
                    description=c.Description,
                    severity=c.Importance,
                    source_page=c.source_page,
                    source_section=c.source_section,
                    source_quote=c.source_quote,
                    chunk_id="chunk_001",
                )
            )
        for i, r in enumerate(res.data.Risks, start=1):
            r.source_chunk_id = "chunk_001"
            flat_findings.append(
                Finding(
                    finding_id=f"fast_r{i:03d}",
                    category="RISK",
                    description=r.Description,
                    severity=r.Severity,
                    mitigation=r.Mitigation,
                    source_page=r.source_page,
                    source_section=r.source_section,
                    source_quote=r.source_quote,
                    chunk_id="chunk_001",
                )
            )
        for i, o in enumerate(res.data.Obligations, start=1):
            o.source_chunk_id = "chunk_001"
            flat_findings.append(
                Finding(
                    finding_id=f"fast_o{i:03d}",
                    category="OBLIGATION",
                    description=o.Action,
                    party=o.Party,
                    deadline=o.Deadline,
                    source_page=o.source_page,
                    source_section=o.source_section,
                    source_quote=o.source_quote,
                    chunk_id="chunk_001",
                )
            )
        for i, cp in enumerate(res.data.Compliance, start=1):
            cp.source_chunk_id = "chunk_001"
            flat_findings.append(
                Finding(
                    finding_id=f"fast_cp{i:03d}",
                    category="COMPLIANCE",
                    title=cp.Rule,
                    description=cp.Explanation,
                    compliance_status=cp.Status,
                    source_page=cp.source_page,
                    source_section=cp.source_section,
                    source_quote=cp.source_quote,
                    chunk_id="chunk_001",
                )
            )

        coverage = build_coverage_report(
            doc=norm_doc,
            chunks=[single_chunk],
            successful_chunks=1,
            failed_chunks=[],
            findings=flat_findings,
            validation_enabled=use_validation,
        )
        _emit("Complete (fast path).", 1.0)
        return PipelineResult(
            status="COMPLETED",
            mode="fast_path",
            total_chunks=1,
            successful_chunks=1,
            failed_chunks=[],
            findings=flat_findings,
            analysis=res.data,
            metadata=metadata,
            coverage=coverage,
            is_complete=not coverage.ocr_unavailable_pages and not coverage.failed_pages,
            provider=pcfg.provider,
            requested_model=model_id,
            reported_models=list(dict.fromkeys(reported_models)),
            cache_hits=cache_hits,
            retry_count=retry_count,
            warnings=warnings,
            chunks=[single_chunk],
        )

    # --- Map-Reduce Path ---
    _emit("Chunking document by structure and token budget...", 0.10)
    chunks = chunk_document(
        norm_doc,
        sections,
        provider=pcfg.provider,
        max_chunk_tokens=available_chunk_tokens,
        max_chunk_chars=pcfg.chunk_max_chars,
        overlap_tokens=pcfg.chunk_overlap_tokens,
        overlap_chars=config.CHUNK_OVERLAP_CHARS,
    )
    total_chunks = len(chunks)

    # Step 1: Separate document-level entity extraction
    _emit("Extracting document-level entities...", 0.15)
    entities_result: Optional[DocumentEntitiesResult] = None
    entity_extraction_failed = False
    try:
        ent_key = build_cache_key(
            level="document_entities",
            file_sha256=doc_profile.sha256,
            provider=pcfg.provider,
            model_id=model_id,
        )
        cached_ent = pipe_cache.get(ent_key) if config.ENABLE_DOCUMENT_CACHE else None
        if cached_ent:
            cache_hits += 1
            if cached_ent.get("model_version"):
                reported_models.append(cached_ent["model_version"])
            entities_result = DocumentEntitiesResult.model_validate(cached_ent["entities"])
        else:
            ent_res = extract_document_entities(
                norm_doc,
                sections,
                metadata,
                api_key=api_key,
                provider=pcfg.provider,
                model=model_id,
            )
            entities_result = ent_res.data
            reported_models.append(ent_res.model_version)
            retry_count += ent_res.retries_used
            if config.ENABLE_DOCUMENT_CACHE:
                pipe_cache.set(
                    ent_key,
                    level="document_entities",
                    file_sha256=doc_profile.sha256,
                    payload={"model_version": ent_res.model_version, "entities": entities_result.model_dump()},
                )
    except AuthError:
        raise
    except Exception as e:
        entity_extraction_failed = True
        short_err = str(e).split("See 'failed_generation'")[0][:240]
        warnings.append(f"Document-level entity extraction failed: {short_err}")
        logger.warning("Document-level entity extraction failed: %s", e)

    # Step 2: Map stage over chunks (with cache + optional bounded concurrency)
    def _process_chunk(chunk: TextChunk) -> Tuple[TextChunk, List[Finding], str, int, bool]:
        ck = build_cache_key(
            level="chunk",
            file_sha256=doc_profile.sha256,
            chunk_sha256=chunk.chunk_sha256,
            provider=pcfg.provider,
            model_id=model_id,
        )
        if config.ENABLE_CHUNK_CACHE:
            cached_chunk = pipe_cache.get(ck)
            if cached_chunk:
                raw_obj = ChunkAnalysis.model_validate(cached_chunk["chunk_analysis"])
                return (
                    chunk,
                    _convert_raw_findings(raw_obj, chunk),
                    cached_chunk.get("model_version", "cached"),
                    0,
                    True,
                )

        defs_ctx = retrieve_relevant_definitions(chunk.text, definitions_sections)
        prompt = _build_chunk_prompt(chunk, preamble_context, defs_ctx)

        try:
            res = generate_structured(
                prompt=prompt,
                response_schema=ChunkAnalysis,
                provider=pcfg.provider,
                api_key=api_key,
                model=model_id,
            )
            raw_obj = res.data
            rep_model = res.model_version
            used_retries = res.retries_used
        except ContextLengthError:
            # Rechunk this single oversized chunk into halves and retry once
            mid = len(chunk.text) // 2
            split_at = chunk.text.rfind("\n", 0, mid)
            if split_at <= 0:
                split_at = mid
            sub_texts = [chunk.text[:split_at].strip(), chunk.text[split_at:].strip()]
            combined_findings = []
            rep_model = "rechunked"
            used_retries = 0
            for st_idx, st_text in enumerate(sub_texts, start=1):
                if not st_text:
                    continue
                sub_chunk = chunk.model_copy(
                    update={"chunk_id": f"{chunk.chunk_id}_sub{st_idx}", "text": st_text}
                )
                sub_prompt = _build_chunk_prompt(sub_chunk, preamble_context[:1000], defs_ctx[:1000])
                sub_res = generate_structured(
                    prompt=sub_prompt,
                    response_schema=ChunkAnalysis,
                    provider=pcfg.provider,
                    api_key=api_key,
                    model=model_id,
                )
                rep_model = sub_res.model_version
                used_retries += sub_res.retries_used
                combined_findings.extend(sub_res.data.findings)
            raw_obj = ChunkAnalysis(findings=combined_findings)

        if config.ENABLE_CHUNK_CACHE:
            pipe_cache.set(
                ck,
                level="chunk",
                file_sha256=doc_profile.sha256,
                payload={"model_version": rep_model, "chunk_analysis": raw_obj.model_dump()},
            )
        return chunk, _convert_raw_findings(raw_obj, chunk), rep_model, used_retries, False

    raw_findings: List[Finding] = []
    successful_chunks = 0
    failed_chunks: List[int] = []
    failed_chunk_errors: List[str] = []

    if concurrency <= 1:
        for done_idx, chunk in enumerate(chunks, start=1):
            sec_title = chunk.section_path[-1] if chunk.section_path else "Document"
            _emit(
                f"Chunk {done_idx}/{total_chunks} — Pages {chunk.page_start}–{chunk.page_end} — {sec_title}",
                0.20 + 0.55 * (done_idx / max(1, total_chunks)),
            )
            try:
                _, ch_findings, rep_model, ch_retries, was_cached = _process_chunk(chunk)
                raw_findings.extend(ch_findings)
                reported_models.append(rep_model)
                retry_count += ch_retries
                if was_cached:
                    cache_hits += 1
                successful_chunks += 1
            except AuthError:
                raise
            except Exception as e:
                failed_chunks.append(chunk.chunk_index)
                failed_chunk_errors.append(f"Chunk {chunk.chunk_index}: {e}")
                logger.error("Chunk %d failed: %s", chunk.chunk_index, e)
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(_process_chunk, ch): ch for ch in chunks}
            for fut in as_completed(futures):
                ch = futures[fut]
                completed += 1
                sec_title = ch.section_path[-1] if ch.section_path else "Document"
                _emit(
                    f"Chunk {completed}/{total_chunks} — Pages {ch.page_start}–{ch.page_end} — {sec_title}",
                    0.20 + 0.55 * (completed / max(1, total_chunks)),
                )
                try:
                    _, ch_findings, rep_model, ch_retries, was_cached = fut.result()
                    raw_findings.extend(ch_findings)
                    reported_models.append(rep_model)
                    retry_count += ch_retries
                    if was_cached:
                        cache_hits += 1
                    successful_chunks += 1
                except AuthError:
                    raise
                except Exception as e:
                    failed_chunks.append(ch.chunk_index)
                    failed_chunk_errors.append(f"Chunk {ch.chunk_index}: {e}")
                    logger.error("Chunk %d failed: %s", ch.chunk_index, e)

    failed_chunks.sort()

    # Step 3: Layer A — Deterministic merge & overlap-aware deduplication
    _emit("Deduplicating findings deterministically...", 0.80)
    merged_findings = deduplicate_findings(raw_findings)

    # Step 4: Layer B — Optional hierarchical LLM reconciliation
    reconciled_output: Optional[ReductionOutput] = None
    reduction_failed = False
    if use_reduce and merged_findings and successful_chunks > 0:
        _emit("Running hierarchical LLM reconciliation...", 0.88)
        try:
            reconciled_output, red_models, red_hits, red_retries = _reduce_findings_hierarchical(
                findings=merged_findings,
                metadata=metadata,
                api_key=api_key,
                provider=pcfg.provider,
                model_id=model_id,
                cache=pipe_cache,
                file_sha256=doc_profile.sha256,
            )
            reported_models.extend(red_models)
            cache_hits += red_hits
            retry_count += red_retries
        except AuthError:
            raise
        except Exception as e:
            reduction_failed = True
            short_err = str(e).split("See 'failed_generation'")[0][:240]
            warnings.append(f"LLM reduction failed; falling back to deterministic merge: {short_err}")
            logger.warning("LLM reduction failed: %s", e)

    analysis = (
        _findings_to_analysis(merged_findings, entities_result, reconciled_output)
        if successful_chunks > 0
        else None
    )

    # Step 5: Evidence & coverage validation
    _emit("Validating evidence quotes and document coverage...", 0.95)
    coverage = build_coverage_report(
        doc=norm_doc,
        chunks=chunks,
        successful_chunks=successful_chunks,
        failed_chunks=failed_chunks,
        findings=merged_findings,
        validation_enabled=use_validation,
    )

    if successful_chunks == 0:
        status: PipelineStatus = "FAILED"
        is_complete = False
    elif (
        failed_chunks
        or coverage.ocr_unavailable_pages
        or coverage.failed_pages
        or entity_extraction_failed
        or reduction_failed
    ):
        status = "PARTIALLY_COMPLETED"
        is_complete = False
    else:
        status = "COMPLETED"
        is_complete = True

    _emit(f"Pipeline finished: {status}", 1.0)
    return PipelineResult(
        status=status,
        mode="map_reduce",
        total_chunks=total_chunks,
        successful_chunks=successful_chunks,
        failed_chunks=failed_chunks,
        findings=merged_findings,
        analysis=analysis,
        entities=entities_result,
        metadata=metadata,
        coverage=coverage,
        is_complete=is_complete,
        provider=pcfg.provider,
        requested_model=model_id,
        reported_models=list(dict.fromkeys(m for m in reported_models if m)),
        cache_hits=cache_hits,
        retry_count=retry_count,
        warnings=warnings,
        chunks=chunks,
        failed_chunk_errors=failed_chunk_errors,
    )

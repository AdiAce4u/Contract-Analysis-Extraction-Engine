"""Pydantic schemas for extraction, structure, chunking, provenance, validation, and comparison."""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

FindingCategory = Literal["CLAUSE", "RISK", "OBLIGATION", "COMPLIANCE", "ENTITY"]
ReconciliationStatus = Literal["CONFIRMED", "MERGED", "CONFLICTING", "UNRESOLVED"]
PipelineStatus = Literal["COMPLETED", "PARTIALLY_COMPLETED", "FAILED"]
FieldStatus = Literal["found", "not_found", "conflict", "failed"]
RawFieldStatus = Literal["found", "not_found"]
ReviewStatus = Literal["auto_accepted", "needs_review", "failed"]
ConfidenceBand = Literal["high", "medium", "low"]
QuoteMatchMethod = Literal["exact", "normalized", "fuzzy", "missing_quote", "not_found"]
TrackedFieldId = Literal[
    "parties",
    "agreement_date",
    "effective_date",
    "expiry_or_term",
    "governing_law",
    "termination_for_convenience",
    "cap_on_liability",
    "uncapped_liability",
    "anti_assignment",
    "exclusivity",
    "non_compete",
    "change_of_control",
    "audit_rights",
    "license_grant",
    "insurance",
]
DifferenceClassification = Literal[
    "MODIFIED",
    "UNCHANGED",
    "RELOCATED",
    "ADDED",
    "REMOVED",
    "SEMANTICALLY_EQUIVALENT",
    "UNRESOLVED",
]
ConfidenceLabel = Literal["high", "medium", "low"]


# --- Document extraction, tables, structure & chunking ---


class TableData(BaseModel):
    """Structured representation of a PDF table preserving cell relationships."""

    table_id: str
    page_number: int = Field(ge=1)
    section_path: List[str] = Field(default_factory=list)
    headers: List[str] = Field(default_factory=list)
    rows: List[List[str]] = Field(default_factory=list)

    def to_deterministic_text(self) -> str:
        """Render the table into deterministic pipe-delimited Markdown for LLMs."""
        section_label = " > ".join(self.section_path) if self.section_path else "Unassigned"
        lines = [f"[TABLE {self.table_id} | Page {self.page_number} | Section: {section_label}]"]
        col_count = max(
            len(self.headers),
            max((len(r) for r in self.rows), default=0),
        )
        if col_count == 0:
            lines.append("(empty table)")
            return "\n".join(lines)

        headers = self.headers + [""] * (col_count - len(self.headers))
        if any(h.strip() for h in headers):
            lines.append("| " + " | ".join(h.replace("\n", " ").strip() for h in headers) + " |")
            lines.append("| " + " | ".join("---" for _ in headers) + " |")

        for row in self.rows:
            padded = row + [""] * (col_count - len(row))
            lines.append("| " + " | ".join(c.replace("\n", " ").strip() for c in padded) + " |")
        return "\n".join(lines)


class PageText(BaseModel):
    """Extracted text and metadata for a single PDF page."""

    page_number: int = Field(ge=1)
    text: str
    raw_text: str = ""
    extraction_method: Optional[str] = None
    extraction_quality: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    is_blank: bool = False
    tables: List[TableData] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class OffsetMapping(BaseModel):
    """Maps a normalized text slice back to its originating page and raw substring."""

    page_number: int
    norm_start: int
    norm_end: int
    raw_text: str


class NormalizedDocument(BaseModel):
    """Normalized multi-page document ready for structural detection and chunking."""

    pages: List[PageText]
    full_text: str
    removed_headers: List[str] = Field(default_factory=list)
    removed_footers: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    tables: List[TableData] = Field(default_factory=list)
    offset_mappings: List[OffsetMapping] = Field(default_factory=list)


class SectionNode(BaseModel):
    """Hierarchical section detected in a legal document."""

    section_id: str
    heading_raw: str
    heading_normalized: str
    level: int = Field(ge=1)
    section_path: List[str] = Field(default_factory=list)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    text: str
    is_definitions: bool = False
    is_exhibit_or_schedule: bool = False
    tables: List[TableData] = Field(default_factory=list)


class DocumentMetadata(BaseModel):
    """Document-level classification and amendment precedence metadata."""

    document_type: str = "agreement"
    document_date: Optional[str] = None
    amendment_number: Optional[int] = None
    supersedes: List[str] = Field(default_factory=list)
    references: List[str] = Field(default_factory=list)
    precedence_notes: List[str] = Field(default_factory=list)


class TextChunk(BaseModel):
    """Structure-aware, token-budgeted chunk with distinct primary text and overlap."""

    chunk_id: str
    chunk_index: int
    total_chunks: int
    page_start: int
    page_end: int
    section_path: List[str] = Field(default_factory=list)
    text: str
    overlap_text: str = ""
    char_count: int
    estimated_tokens: int = 0
    start_offset: int
    end_offset: int
    overlap_start: Optional[int] = None
    overlap_end: Optional[int] = None
    chunk_sha256: str


# --- Document-level entity extraction ---


class EntityEvidence(BaseModel):
    """Single extracted document-level entity backed by direct quote evidence."""

    entity: str
    value: Optional[str] = None
    source_page: Optional[int] = None
    source_section: Optional[str] = None
    source_quote: Optional[str] = None
    confidence: Optional[ConfidenceLabel] = None
    precedence_note: Optional[str] = None


class DocumentEntitiesResult(BaseModel):
    """Structured output of the dedicated document-level entity extraction stage."""

    contract_type: Optional[EntityEvidence] = None
    parties: List[EntityEvidence] = Field(default_factory=list)
    effective_date: Optional[EntityEvidence] = None
    execution_date: Optional[EntityEvidence] = None
    commencement_date: Optional[EntityEvidence] = None
    expiration_date: Optional[EntityEvidence] = None
    renewal_date: Optional[EntityEvidence] = None
    governing_law: Optional[EntityEvidence] = None
    jurisdiction: Optional[EntityEvidence] = None
    financial_amounts: List[EntityEvidence] = Field(default_factory=list)
    definitions: List[EntityEvidence] = Field(default_factory=list)
    amendment_references: List[EntityEvidence] = Field(default_factory=list)


# --- Small single-pass per-field schema (15 tracked fields) ---


class FieldRecord(BaseModel):
    """Compact LLM output record for one tracked field inside a chunk."""

    field_id: TrackedFieldId = Field(description="Canonical ID of one of the 15 tracked contract fields.")
    status: RawFieldStatus = Field(
        description="'found' when clear evidence exists in TARGET CHUNK, else 'not_found'."
    )
    value: Optional[str] = Field(
        default=None,
        description="Concise extracted value when status='found', else null.",
    )
    quote: Optional[str] = Field(
        default=None,
        description="Exact verbatim quote from TARGET CHUNK when status='found', else null.",
    )
    page: Optional[int] = Field(
        default=None,
        description="Page number containing the quote when known, else null.",
    )


class ChunkFieldExtraction(BaseModel):
    """Single-pass per-chunk output covering the 15 tracked fields."""

    fields: List[FieldRecord] = Field(default_factory=list)


class MergedFieldResult(BaseModel):
    """Deterministically merged result for one tracked field across all chunks."""

    field_id: str
    status: FieldStatus
    value: Optional[str] = None
    quote: Optional[str] = None
    page: Optional[int] = None
    section: Optional[str] = None
    chunk_ids: List[str] = Field(default_factory=list)
    span_chunk_ids: List[str] = Field(default_factory=list)
    spans: List[FieldRecord] = Field(default_factory=list)
    alternatives: List[FieldRecord] = Field(default_factory=list)
    verified: Optional[bool] = None
    validation_note: Optional[str] = None
    # Phase 3 deterministic verification, value-support & review metadata
    quote_match_method: Optional[QuoteMatchMethod] = None
    quote_char_start: Optional[int] = None
    quote_char_end: Optional[int] = None
    value_supported: Optional[bool] = None
    is_derived_value: bool = False
    review_status: ReviewStatus = "needs_review"
    confidence_band: ConfidenceBand = "low"
    review_reasons: List[str] = Field(default_factory=list)


# --- Atomic map findings ---


class Finding(BaseModel):
    """Atomic, evidence-grounded finding produced during per-chunk map extraction."""

    finding_id: str = ""
    category: FindingCategory
    title: Optional[str] = None
    description: str
    party: Optional[str] = None
    deadline: Optional[str] = None
    compliance_status: Optional[str] = None
    mitigation: Optional[str] = None
    source_page: Optional[int] = None
    source_section: Optional[str] = None
    source_quote: Optional[str] = None
    source_start_offset: Optional[int] = None
    source_end_offset: Optional[int] = None
    chunk_id: str = ""
    severity: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    reconciliation_status: Optional[ReconciliationStatus] = None
    merged_from_ids: List[str] = Field(default_factory=list)


class RawChunkFinding(BaseModel):
    """LLM output schema for an individual atomic finding inside a chunk."""

    category: FindingCategory
    title: Optional[str] = Field(default=None, description="Short label/type, e.g., Termination, Payment.")
    description: str = Field(description="Concise factual description grounded in the target chunk.")
    party: Optional[str] = Field(default=None, description="Responsible party if applicable, else null.")
    deadline: Optional[str] = Field(default=None, description="Explicit deadline/timeline if present, else null.")
    compliance_status: Optional[str] = Field(default=None, description="Compliant, Non-Compliant, or null.")
    mitigation: Optional[str] = Field(default=None, description="Suggested mitigation for risks, else null.")
    source_page: Optional[int] = Field(default=None, description="Page number containing the quote.")
    source_section: Optional[str] = Field(default=None, description="Section heading containing the quote.")
    source_quote: Optional[str] = Field(default=None, description="Exact verbatim quote from TARGET CHUNK.")
    severity: Optional[str] = Field(default=None, description="Low, Medium, High, or null.")
    confidence: Optional[float] = Field(default=None, description="0.0 to 1.0 confidence estimate.")


class ChunkAnalysis(BaseModel):
    """Lightweight atomic output returned by each map-stage LLM call."""

    findings: List[RawChunkFinding] = Field(default_factory=list)
    chunk_notes: Optional[str] = Field(
        default=None, description="Optional note on cross-references or ambiguities inside this chunk."
    )


# --- Backward-compatible final analysis models (extended with optional provenance) ---


class EntityExtraction(BaseModel):
    Party_Name: Optional[str] = Field(default=None, description="The primary parties involved. Separate with commas.")
    Effective_Date: Optional[str] = Field(default=None, description="The date the contract goes into effect.")
    Financial_Amount: Optional[str] = Field(default=None, description="Major financial amounts, compensation, or transaction values.")
    Governing_Law: Optional[str] = Field(default=None, description="The state, country, or jurisdiction whose laws govern.")
    Execution_Date: Optional[str] = Field(default=None, description="Signature/execution date if distinct from Effective Date.")
    Commencement_Date: Optional[str] = Field(default=None, description="Service/term commencement date if distinct.")
    Expiration_Date: Optional[str] = Field(default=None, description="Expiration or termination date if stated.")
    Renewal_Date: Optional[str] = Field(default=None, description="Renewal notice or renewal date if stated.")
    Jurisdiction: Optional[str] = Field(default=None, description="Venue or court jurisdiction if stated.")
    Contract_Type: Optional[str] = Field(default=None, description="Type of agreement, e.g., MSA, NDA, SLA, Amendment.")


class Clause(BaseModel):
    Type: str = Field(description="E.g., Termination, Indemnification, Confidentiality, Payment.")
    Description: str = Field(description="Brief summary of the clause.")
    Importance: str = Field(description="Low, Medium, or High.")
    source_page: Optional[int] = None
    source_section: Optional[str] = None
    source_quote: Optional[str] = None
    source_chunk_id: Optional[str] = None
    source_finding_ids: List[str] = Field(default_factory=list)
    reconciliation_status: Optional[ReconciliationStatus] = None


class Risk(BaseModel):
    Description: str = Field(description="The potential risk or unfavorable term found in the text.")
    Severity: str = Field(description="Low, Medium, or High.")
    Mitigation: Optional[str] = Field(default=None, description="Suggested change or mitigation strategy.")
    source_page: Optional[int] = None
    source_section: Optional[str] = None
    source_quote: Optional[str] = None
    source_chunk_id: Optional[str] = None
    source_finding_ids: List[str] = Field(default_factory=list)
    reconciliation_status: Optional[ReconciliationStatus] = None


class Obligation(BaseModel):
    Party: Optional[str] = Field(default=None, description="Which party is responsible.")
    Action: str = Field(description="What they must do.")
    Deadline: Optional[str] = Field(default=None, description="When it must be done by (or null).")
    source_page: Optional[int] = None
    source_section: Optional[str] = None
    source_quote: Optional[str] = None
    source_chunk_id: Optional[str] = None
    source_finding_ids: List[str] = Field(default_factory=list)
    reconciliation_status: Optional[ReconciliationStatus] = None


class ComplianceCheck(BaseModel):
    Rule: str = Field(description="The standard legal best practice rule being checked.")
    Status: str = Field(description="'Compliant', 'Non-Compliant', or 'Unresolved'.")
    Explanation: str = Field(description="Why it is or isn't compliant.")
    source_page: Optional[int] = None
    source_section: Optional[str] = None
    source_quote: Optional[str] = None
    source_chunk_id: Optional[str] = None
    source_finding_ids: List[str] = Field(default_factory=list)
    reconciliation_status: Optional[ReconciliationStatus] = None


class ComprehensiveContractAnalysis(BaseModel):
    Entities: EntityExtraction
    Clauses: List[Clause] = Field(default_factory=list, description="List of key clauses found.")
    Risks: List[Risk] = Field(default_factory=list, description="Identified risks and unfavorable terms.")
    Obligations: List[Obligation] = Field(default_factory=list, description="Key obligations for both parties.")
    Compliance: List[ComplianceCheck] = Field(default_factory=list, description="Checks against standard legal best practices.")
    Inconsistencies: List[str] = Field(default_factory=list, description="Cross-section inconsistencies or conflicting provisions.")
    Entity_Evidence: List[EntityEvidence] = Field(default_factory=list)


# --- Reconciliation LLM output schema ---


class ReconciledItem(BaseModel):
    """Compact LLM reconciliation entry citing original finding IDs."""

    source_finding_ids: List[str] = Field(default_factory=list)
    category: FindingCategory
    title: Optional[str] = None
    description: str
    party: Optional[str] = None
    deadline: Optional[str] = None
    severity: Optional[str] = None
    mitigation: Optional[str] = None
    compliance_status: Optional[str] = None
    status: ReconciliationStatus = "CONFIRMED"


class ReductionOutput(BaseModel):
    """LLM reconciliation output synthesized strictly from merged chunk findings."""

    reconciled_items: List[ReconciledItem] = Field(default_factory=list)
    inconsistencies: List[str] = Field(default_factory=list)
    summary_notes: Optional[str] = None


# --- Comparison schemas ---


class Difference(BaseModel):
    Section: str = Field(description="The section or clause where the difference is found.")
    Nature_of_Change: str = Field(description="Briefly describe what changed.")
    Impact: str = Field(description="Low, Medium, or High impact on the contract's terms.")
    difference_id: Optional[str] = None
    category: Optional[DifferenceClassification] = None
    severity: Optional[str] = None
    template_section: Optional[str] = None
    target_section: Optional[str] = None
    template_page: Optional[int] = None
    target_page: Optional[int] = None
    template_quote: Optional[str] = None
    target_quote: Optional[str] = None
    legal_impact: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class PairComparisonOutput(BaseModel):
    """LLM verification output for one aligned section pair or small section batch."""

    differences: List[Difference] = Field(default_factory=list)


class ContractComparison(BaseModel):
    Summary: str = Field(description="A high-level summary of the differences.")
    Material_Differences: List[Difference] = Field(
        default_factory=list, description="List of material differences between the two contracts."
    )


# --- Validation, coverage & pipeline status ---


class FindingValidation(BaseModel):
    """Evidence validation status for a single finding."""

    finding_id: str
    verified: bool
    match_method: QuoteMatchMethod
    match_score: float = Field(ge=0.0, le=1.0)
    matched_page: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    note: Optional[str] = None


class CoverageReport(BaseModel):
    """Document-level extraction, processing, and evidence-validation coverage report."""

    total_pages: int = 0
    extracted_pages: int = 0
    failed_pages: List[int] = Field(default_factory=list)
    ocr_unavailable_pages: List[int] = Field(default_factory=list)
    unread_pages: List[int] = Field(default_factory=list)
    total_chunks: int = 0
    successful_chunks: int = 0
    failed_chunks: List[int] = Field(default_factory=list)
    total_findings: int = 0
    validated_findings: int = 0
    unvalidated_findings: int = 0
    discarded_findings: int = 0
    discarded_reasons: Dict[str, int] = Field(default_factory=dict)
    validation_enabled: bool = True
    warnings: List[str] = Field(default_factory=list)
    finding_validations: List[FindingValidation] = Field(default_factory=list)

    @property
    def status_label(self) -> str:
        if self.total_chunks > 0 and self.successful_chunks == 0:
            return "failed"
        if self.failed_chunks or self.failed_pages or self.ocr_unavailable_pages:
            return "partial"
        if self.unvalidated_findings > 0:
            return "complete_with_unvalidated_evidence"
        return "complete"


class PipelineResult(BaseModel):
    """Top-level result returned by the single-pass contract extraction pipeline."""

    status: PipelineStatus
    mode: Literal["single_pass", "fast_path", "map_reduce"] = "single_pass"
    total_chunks: int = 0
    successful_chunks: int = 0
    failed_chunks: List[int] = Field(default_factory=list)
    field_results: Dict[str, MergedFieldResult] = Field(default_factory=dict)
    findings: List[Finding] = Field(default_factory=list)
    analysis: Optional[ComprehensiveContractAnalysis] = None
    entities: Optional[DocumentEntitiesResult] = None
    metadata: Optional[DocumentMetadata] = None
    coverage: CoverageReport = Field(default_factory=CoverageReport)
    is_complete: bool = False
    discarded_findings: int = 0
    discarded_reasons: Dict[str, int] = Field(default_factory=dict)
    provider: str = ""
    requested_model: str = ""
    reported_models: List[str] = Field(default_factory=list)
    prompt_version: str = ""
    schema_version: str = ""
    parser_version: str = ""
    chunker_version: str = ""
    actual_input_tokens: int = 0
    actual_output_tokens: int = 0
    actual_total_tokens: int = 0
    unread_pages: List[int] = Field(default_factory=list)
    stopped_reason: Optional[str] = None
    cache_hits: int = 0
    retry_count: int = 0
    warnings: List[str] = Field(default_factory=list)
    error_summary: Optional[str] = None
    chunks: List[TextChunk] = Field(default_factory=list)
    failed_chunk_errors: List[str] = Field(default_factory=list)


class ComparisonPipelineResult(BaseModel):
    """Top-level result returned by the 3-stage semantic comparison pipeline."""

    status: PipelineStatus
    comparison: Optional[ContractComparison] = None
    aligned_pairs: int = 0
    relocated_count: int = 0
    added_sections: List[str] = Field(default_factory=list)
    removed_sections: List[str] = Field(default_factory=list)
    failed_pairs: List[str] = Field(default_factory=list)
    provider: str = ""
    requested_model: str = ""
    reported_models: List[str] = Field(default_factory=list)
    prompt_version: str = ""
    schema_version: str = ""
    parser_version: str = ""
    chunker_version: str = ""
    cache_hits: int = 0
    retry_count: int = 0
    is_complete: bool = False
    warnings: List[str] = Field(default_factory=list)
    error_summary: Optional[str] = None

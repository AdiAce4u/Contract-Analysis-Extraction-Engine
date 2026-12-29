"""Canonical contract field registry mapped to CUAD_v1 labels.

All prevalence counts recorded here were measured strictly on the frozen
training split (eval/splits.json v2.0.0, official CUAD test.json excluded,
seed=42, n=332 contracts). Validation and test splits were not inspected
during field selection.

Minimum measurability threshold used for field selection: >= 10% of training
contracts (>= 34 docs). Every core field and proposed clause clears this
threshold comfortably (lowest: change_of_control at 75/332 = 22.6%), so no
swaps were required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple

FieldGroup = Literal["core", "clause"]
FieldType = Literal["entity_list", "date", "jurisdiction", "clause_spans"]
FieldCardinality = Literal["single", "multiple"]


@dataclass(frozen=True)
class FieldSpec:
    """Single tracked extraction field and its CUAD_v1 annotation mapping."""

    id: str
    name: str
    group: FieldGroup
    field_type: FieldType
    cardinality: FieldCardinality
    definition: str
    cuad_label: str
    train_doc_count: int
    train_span_count: int
    train_total_docs: int = 332

    @property
    def train_prevalence(self) -> float:
        return self.train_doc_count / self.train_total_docs if self.train_total_docs else 0.0


MIN_TRAIN_PREVALENCE_THRESHOLD = 0.10

FIELDS: Tuple[FieldSpec, ...] = (
    # --- Core fields (5) ---
    FieldSpec(
        id="parties",
        name="Parties",
        group="core",
        field_type="entity_list",
        cardinality="multiple",
        definition="The two or more legal entities or individuals entering into / signing the contract.",
        cuad_label="Parties",
        train_doc_count=331,
        train_span_count=1644,
    ),
    FieldSpec(
        id="agreement_date",
        name="Agreement Date",
        group="core",
        field_type="date",
        cardinality="single",
        definition="The date the contract is made, dated, or executed (distinct from effective date when stated separately).",
        cuad_label="Agreement Date",
        train_doc_count=308,
        train_span_count=313,
    ),
    FieldSpec(
        id="effective_date",
        name="Effective Date",
        group="core",
        field_type="date",
        cardinality="single",
        definition="The date on which the contract becomes legally effective.",
        cuad_label="Effective Date",
        train_doc_count=260,
        train_span_count=295,
    ),
    FieldSpec(
        id="expiry_or_term",
        name="Expiry or Term",
        group="core",
        field_type="date",
        cardinality="single",
        definition="The expiration date or stated duration of the contract's initial term (mapped to CUAD 'Expiration Date').",
        cuad_label="Expiration Date",
        train_doc_count=273,
        train_span_count=314,
    ),
    FieldSpec(
        id="governing_law",
        name="Governing Law",
        group="core",
        field_type="jurisdiction",
        cardinality="single",
        definition="The state, country, or jurisdiction whose law governs interpretation of the contract.",
        cuad_label="Governing Law",
        train_doc_count=285,
        train_span_count=298,
    ),
    # --- Proposed clauses (10) ---
    FieldSpec(
        id="termination_for_convenience",
        name="Termination for Convenience",
        group="clause",
        field_type="clause_spans",
        cardinality="multiple",
        definition="Whether and how a party may terminate the contract without cause, solely by giving notice and waiting for a notice period to expire.",
        cuad_label="Termination For Convenience",
        train_doc_count=126,
        train_span_count=162,
    ),
    FieldSpec(
        id="cap_on_liability",
        name="Cap on Liability",
        group="clause",
        field_type="clause_spans",
        cardinality="multiple",
        definition="A clause capping a party's maximum recoverable liability or limiting the time to bring claims upon breach.",
        cuad_label="Cap On Liability",
        train_doc_count=191,
        train_span_count=465,
    ),
    FieldSpec(
        id="uncapped_liability",
        name="Uncapped Liability",
        group="clause",
        field_type="clause_spans",
        cardinality="multiple",
        definition="A clause making a party's liability uncapped for breach generally or for specified carve-outs (e.g., IP infringement, confidentiality, indemnification).",
        cuad_label="Uncapped Liability",
        train_doc_count=85,
        train_span_count=134,
    ),
    FieldSpec(
        id="anti_assignment",
        name="Anti-Assignment",
        group="clause",
        field_type="clause_spans",
        cardinality="multiple",
        definition="A clause restricting assignment of the contract to a third party or requiring prior consent or notice.",
        cuad_label="Anti-Assignment",
        train_doc_count=241,
        train_span_count=412,
    ),
    FieldSpec(
        id="exclusivity",
        name="Exclusivity",
        group="clause",
        field_type="clause_spans",
        cardinality="multiple",
        definition="An exclusive dealing commitment, minimum requirements purchase obligation, or prohibition on licensing/selling/collaborating with third parties.",
        cuad_label="Exclusivity",
        train_doc_count=122,
        train_span_count=276,
    ),
    FieldSpec(
        id="non_compete",
        name="Non-Compete",
        group="clause",
        field_type="clause_spans",
        cardinality="multiple",
        definition="A restriction limiting a party's ability to compete with the counterparty or operate in a given geography, market, or technology sector.",
        cuad_label="Non-Compete",
        train_doc_count=78,
        train_span_count=168,
    ),
    FieldSpec(
        id="change_of_control",
        name="Change of Control",
        group="clause",
        field_type="clause_spans",
        cardinality="multiple",
        definition="A clause granting termination rights or requiring consent/notice upon merger, stock sale, asset transfer, or assignment by operation of law.",
        cuad_label="Change Of Control",
        train_doc_count=75,
        train_span_count=148,
    ),
    FieldSpec(
        id="audit_rights",
        name="Audit Rights",
        group="clause",
        field_type="clause_spans",
        cardinality="multiple",
        definition="A clause giving a party the right to audit the counterparty's books, records, or facilities to verify compliance.",
        cuad_label="Audit Rights",
        train_doc_count=147,
        train_span_count=466,
    ),
    FieldSpec(
        id="license_grant",
        name="License Grant",
        group="clause",
        field_type="clause_spans",
        cardinality="multiple",
        definition="A clause in which one party grants the counterparty a license to intellectual property, software, content, or technology.",
        cuad_label="License Grant",
        train_doc_count=175,
        train_span_count=538,
    ),
    FieldSpec(
        id="insurance",
        name="Insurance",
        group="clause",
        field_type="clause_spans",
        cardinality="multiple",
        definition="A requirement that one party maintain insurance coverage for the benefit of the counterparty.",
        cuad_label="Insurance",
        train_doc_count=106,
        train_span_count=368,
    ),
)

FIELDS_BY_ID: Dict[str, FieldSpec] = {f.id: f for f in FIELDS}
FIELDS_BY_CUAD_LABEL: Dict[str, FieldSpec] = {f.cuad_label: f for f in FIELDS}
CORE_FIELDS: Tuple[FieldSpec, ...] = tuple(f for f in FIELDS if f.group == "core")
CLAUSE_FIELDS: Tuple[FieldSpec, ...] = tuple(f for f in FIELDS if f.group == "clause")
SINGLE_VALUE_FIELDS: Tuple[FieldSpec, ...] = tuple(f for f in FIELDS if f.cardinality == "single")
MULTI_SPAN_FIELDS: Tuple[FieldSpec, ...] = tuple(f for f in FIELDS if f.cardinality == "multiple")
ALL_FIELD_IDS: Tuple[str, ...] = tuple(f.id for f in FIELDS)


def get_field(field_id: str) -> FieldSpec:
    """Look up a FieldSpec by canonical field ID."""
    if field_id not in FIELDS_BY_ID:
        raise KeyError(f"Unknown field ID '{field_id}'. Expected one of: {', '.join(ALL_FIELD_IDS)}")
    return FIELDS_BY_ID[field_id]

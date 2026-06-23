from pydantic import BaseModel, Field
from typing import List, Optional

class EntityExtraction(BaseModel):
    Party_Name: str = Field(description="The primary parties involved. Separate with commas.")
    Effective_Date: str = Field(description="The date the contract goes into effect or was signed.")
    Financial_Amount: str = Field(description="Major financial amounts, compensation, or transaction values.")
    Governing_Law: str = Field(description="The state, country, or jurisdiction whose laws govern.")

class Clause(BaseModel):
    Type: str = Field(description="E.g., Termination, Indemnification, Confidentiality, Payment.")
    Description: str = Field(description="Brief summary of the clause.")
    Importance: str = Field(description="Low, Medium, or High.")

class Risk(BaseModel):
    Description: str = Field(description="The potential risk or unfavorable term found in the text.")
    Severity: str = Field(description="Low, Medium, or High.")
    Mitigation: str = Field(description="Suggested change or mitigation strategy.")

class Obligation(BaseModel):
    Party: str = Field(description="Which party is responsible.")
    Action: str = Field(description="What they must do.")
    Deadline: str = Field(description="When it must be done by (or 'N/A').")

class ComplianceCheck(BaseModel):
    Rule: str = Field(description="The standard legal best practice rule being checked.")
    Status: str = Field(description="'Compliant' or 'Non-Compliant'.")
    Explanation: str = Field(description="Why it is or isn't compliant.")

class ComprehensiveContractAnalysis(BaseModel):
    Entities: EntityExtraction
    Clauses: List[Clause] = Field(description="List of key clauses found.")
    Risks: List[Risk] = Field(description="Identified risks and unfavorable terms.")
    Obligations: List[Obligation] = Field(description="Key obligations for both parties.")
    Compliance: List[ComplianceCheck] = Field(description="Checks against standard legal best practices.")

class Difference(BaseModel):
    Section: str = Field(description="The section or clause where the difference is found.")
    Nature_of_Change: str = Field(description="Briefly describe what changed.")
    Impact: str = Field(description="Low, Medium, or High impact on the contract's terms.")

class ContractComparison(BaseModel):
    Summary: str = Field(description="A high-level summary of the differences.")
    Material_Differences: List[Difference] = Field(description="List of material differences between the two contracts.")

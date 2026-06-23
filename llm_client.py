import os
import logging
from google import genai
from google.genai import types
from models import ComprehensiveContractAnalysis, ContractComparison

logger = logging.getLogger(__name__)

def get_client():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set. Please set it to use the LLM extraction.")
    return genai.Client(api_key=api_key)

def extract_contract_entities(text: str) -> ComprehensiveContractAnalysis:
    """
    Uses Gemini API to extract comprehensive structured data, risks, and obligations from contract text.
    """
    try:
        client = get_client()
        prompt = f"""
        Perform a comprehensive analysis of the following contract text.
        Extract the core entities, categorize key clauses, assess potential risks or unfavorable terms,
        track contractual obligations, and evaluate compliance against general standard legal best practices.
        
        Contract Text:
        ---
        {text[:40000]}  # Limit text to avoid exceeding token limits
        ---
        """
        
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ComprehensiveContractAnalysis,
                temperature=0.0,
            ),
        )
        
        extracted_data = ComprehensiveContractAnalysis.model_validate_json(response.text)
        return extracted_data
        
    except Exception as e:
        logger.error(f"Error during LLM extraction: {e}")
        raise RuntimeError(f"Failed to analyze contract using LLM. Details: {e}")

def compare_contracts(target_text: str, template_text: str) -> ContractComparison:
    """
    Semantically compares two contracts (a target and a template) and lists material differences.
    """
    try:
        client = get_client()
        prompt = f"""
        You are an expert corporate lawyer. Semantically compare the following two contracts (a Target and a Template).
        Identify and list all material differences, focusing on meaning, added/removed obligations, and changed terms.
        Do not just do a simple text diff; explain the legal impact of the changes.

        Template Contract:
        ---
        {template_text[:20000]}
        ---

        Target Contract:
        ---
        {target_text[:20000]}
        ---
        """
        
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ContractComparison,
                temperature=0.0,
            ),
        )
        
        comparison_data = ContractComparison.model_validate_json(response.text)
        return comparison_data
        
    except Exception as e:
        logger.error(f"Error during LLM comparison: {e}")
        raise RuntimeError(f"Failed to compare contracts using LLM. Details: {e}")

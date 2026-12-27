from dataclasses import dataclass, field
import logging
from typing import Any, Generic, List, Optional, Tuple, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel
import requests

import config
from models import ComprehensiveContractAnalysis, ContractComparison

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    """Structured LLM response paired with reported model metadata and warnings."""

    data: T
    provider: str
    requested_model: str
    model_version: str
    truncation_warnings: List[str] = field(default_factory=list)


def get_gemini_client(api_key: str) -> genai.Client:
    """Create a Gemini client using the explicitly provided API key."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        raise ValueError("A Gemini API key is required.")
    return genai.Client(api_key=cleaned_key)


def _normalize_provider(provider: str) -> str:
    normalized = (provider or "").strip().lower()
    if normalized not in config.SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider '{provider}'. Expected one of: {', '.join(config.SUPPORTED_PROVIDERS)}."
        )
    return normalized


def _truncate_text(text: str, max_chars: int, label: str) -> Tuple[str, Optional[str]]:
    """Truncate text exceeding max_chars and return an optional user-facing warning."""
    original_len = len(text)
    if original_len > max_chars:
        warning = (
            f"{label} was truncated from {original_len:,} to {max_chars:,} characters "
            f"({original_len - max_chars:,} characters dropped)."
        )
        logger.warning(warning)
        return text[:max_chars], warning
    return text, None


def _make_strict_json_schema(node: Any) -> Any:
    """Recursively add additionalProperties=false to object nodes for strict JSON schema."""
    if isinstance(node, dict):
        updated = {k: _make_strict_json_schema(v) for k, v in node.items()}
        if updated.get("type") == "object" and "properties" in updated:
            updated.setdefault("additionalProperties", False)
        return updated
    if isinstance(node, list):
        return [_make_strict_json_schema(item) for item in node]
    return node


def _call_gemini(
    prompt: str,
    response_schema: Type[T],
    api_key: str,
    model_id: str,
) -> Tuple[T, str]:
    client = get_gemini_client(api_key)
    response = client.models.generate_content(
        model=model_id,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.0,
        ),
    )

    reported_version = getattr(response, "model_version", None) or "unknown"
    logger.info(
        "Gemini response received: requested_model=%s, reported_model_version=%s",
        model_id,
        reported_version,
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    parsed = response_schema.model_validate_json(response.text)
    return parsed, reported_version


def _call_groq(
    prompt: str,
    response_schema: Type[T],
    api_key: str,
    model_id: str,
) -> Tuple[T, str]:
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        raise ValueError("A Groq API key is required.")

    strict_schema = _make_strict_json_schema(response_schema.model_json_schema())
    endpoint = f"{config.GROQ_API_BASE_URL.rstrip('/')}/chat/completions"
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert corporate legal contract analyst. "
                    "Respond strictly with valid JSON matching the provided schema."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": response_schema.__name__,
                "strict": True,
                "schema": strict_schema,
            },
        },
    }
    headers = {
        "Authorization": f"Bearer {cleaned_key}",
        "Content-Type": "application/json",
    }

    response = requests.post(
        endpoint,
        headers=headers,
        json=payload,
        timeout=config.LLM_TIMEOUT_SECONDS,
    )
    if not response.ok:
        error_detail = response.text[:500] if response.text else response.reason
        raise RuntimeError(
            f"Groq API returned HTTP {response.status_code}: {error_detail}"
        )

    body = response.json()
    reported_version = body.get("model") or "unknown"
    logger.info(
        "Groq response received: requested_model=%s, reported_model_version=%s",
        model_id,
        reported_version,
    )

    choices = body.get("choices") or []
    content = choices[0].get("message", {}).get("content") if choices else None
    if not content:
        raise RuntimeError("Groq returned an empty response.")

    parsed = response_schema.model_validate_json(content)
    return parsed, reported_version


def _generate_structured(
    prompt: str,
    response_schema: Type[T],
    provider: str,
    api_key: str,
    model: Optional[str] = None,
    truncation_warnings: Optional[List[str]] = None,
) -> LLMResult[T]:
    normalized_provider = _normalize_provider(provider)
    model_id = (model or "").strip() or config.get_default_model(normalized_provider)

    if normalized_provider == config.PROVIDER_GEMINI:
        parsed, reported_version = _call_gemini(prompt, response_schema, api_key, model_id)
    else:
        parsed, reported_version = _call_groq(prompt, response_schema, api_key, model_id)

    return LLMResult(
        data=parsed,
        provider=normalized_provider,
        requested_model=model_id,
        model_version=reported_version,
        truncation_warnings=list(truncation_warnings or []),
    )


def extract_contract_entities(
    text: str,
    api_key: str,
    provider: str = config.PROVIDER_GEMINI,
    model: Optional[str] = None,
) -> LLMResult[ComprehensiveContractAnalysis]:
    """Extract structured entities, clauses, risks, obligations, and compliance checks."""
    try:
        truncated_text, warning = _truncate_text(
            text, config.ANALYSIS_MAX_CHARS, "Contract text"
        )
        warnings = [warning] if warning else []

        prompt = f"""
Perform a comprehensive analysis of the following contract text.
Extract the core entities, categorize key clauses, assess potential risks or unfavorable terms,
track contractual obligations, and evaluate compliance against general standard legal best practices.

Contract Text:
---
{truncated_text}
---
"""
        return _generate_structured(
            prompt=prompt,
            response_schema=ComprehensiveContractAnalysis,
            provider=provider,
            api_key=api_key,
            model=model,
            truncation_warnings=warnings,
        )
    except ValueError:
        raise
    except Exception as e:
        logger.error("Error during LLM extraction: %s", e)
        raise RuntimeError(f"Failed to analyze contract using LLM. Details: {e}") from e


def compare_contracts(
    target_text: str,
    template_text: str,
    api_key: str,
    provider: str = config.PROVIDER_GEMINI,
    model: Optional[str] = None,
) -> LLMResult[ContractComparison]:
    """Semantically compare a target contract against a template contract."""
    try:
        warnings: List[str] = []
        truncated_template, template_warning = _truncate_text(
            template_text, config.COMPARISON_MAX_CHARS, "Template contract"
        )
        if template_warning:
            warnings.append(template_warning)

        truncated_target, target_warning = _truncate_text(
            target_text, config.COMPARISON_MAX_CHARS, "Target contract"
        )
        if target_warning:
            warnings.append(target_warning)

        prompt = f"""
You are an expert corporate lawyer. Semantically compare the following two contracts (a Target and a Template).
Identify and list all material differences, focusing on meaning, added/removed obligations, and changed terms.
Do not just do a simple text diff; explain the legal impact of the changes.

Template Contract:
---
{truncated_template}
---

Target Contract:
---
{truncated_target}
---
"""
        return _generate_structured(
            prompt=prompt,
            response_schema=ContractComparison,
            provider=provider,
            api_key=api_key,
            model=model,
            truncation_warnings=warnings,
        )
    except ValueError:
        raise
    except Exception as e:
        logger.error("Error during LLM comparison: %s", e)
        raise RuntimeError(f"Failed to compare contracts using LLM. Details: {e}") from e

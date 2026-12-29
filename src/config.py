"""Centralized configuration for LLM providers, models, budgets, and pipeline settings."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Dict


def _load_dotenv(env_path: Path) -> None:
    """Minimal stdlib .env loader (does not overwrite existing environment variables)."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and not os.environ.get(key, "").strip():
                os.environ[key] = value
    except OSError:
        return


_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
_load_dotenv(_ENV_PATH)

PROVIDER_GEMINI = "gemini"
PROVIDER_GROQ = "groq"
SUPPORTED_PROVIDERS = (PROVIDER_GEMINI, PROVIDER_GROQ)

PROVIDER_API_KEY_ENV: Dict[str, str] = {
    PROVIDER_GEMINI: "GEMINI_API_KEY",
    PROVIDER_GROQ: "GROQ_API_KEY",
}

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_API_BASE_URL = os.environ.get("GROQ_API_BASE_URL", "https://api.groq.com/openai/v1")

# Backwards-compatible character safeguards
ANALYSIS_MAX_CHARS = 40_000
COMPARISON_MAX_CHARS = 20_000
CHUNK_MAX_CHARS = 24_000
CHUNK_OVERLAP_CHARS = 900
PREAMBLE_CONTEXT_CHARS = 1_200
MAX_REFERENCE_DEFINITIONS_CHARS = 1_200

# Token-aware budgeting defaults
MIN_CHUNK_TOKENS = 500
CHUNK_MAX_INPUT_TOKENS = 8_000
CHUNK_OVERLAP_TOKENS = 250
MAX_OUTPUT_TOKENS = 2_048
SAFETY_MARGIN_TOKENS = 300

# Execution, retry, and rate-limiting defaults
MAX_CONCURRENCY = 1
MAX_RETRIES = 3
BASE_RETRY_DELAY = 1.0
MAX_RETRY_DELAY = 30.0
LLM_TIMEOUT_SECONDS = 120

# Feature flags
ENABLE_LLM_REDUCE = False
ENABLE_SEMANTIC_ALIGNMENT = True
ENABLE_OCR = True
ENABLE_FINDING_VALIDATION = True
ENABLE_DOCUMENT_CACHE = True
ENABLE_CHUNK_CACHE = True
ENABLE_REDUCTION_CACHE = True
ENABLE_GEMINI_EMBEDDINGS = False

# Semantic alignment thresholds
SEMANTIC_SIMILARITY_MATCH_THRESHOLD = 0.28
SEMANTIC_SIMILARITY_RELOCATION_THRESHOLD = 0.42
GEMINI_EMBEDDING_MODEL = os.environ.get("GEMINI_EMBEDDING_MODEL", "text-embedding-004")

# Local cache settings
CACHE_DIR = os.environ.get("CONTRACT_CACHE_DIR", ".cache")

# Version identifiers for cache invalidation
PARSER_VERSION = "2.1.1"
CHUNKER_VERSION = "2.1.0"
PROMPT_VERSION = "3.1.0"
SCHEMA_VERSION = "3.1.0"

# PDF ingestion guardrails
MAX_PDF_PAGES = 200
MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB

# Ingestion & profiling thresholds
DIGITAL_MIN_CHARS = 50
SCANNED_IMAGE_COVERAGE_MIN = 0.50
QUALITY_CHECK_IMAGE_COVERAGE_MIN = 0.25
SIGNIFICANT_IMAGE_COVERAGE_MIN = 0.05
BAD_TEXT_GARBLED_RATIO_MAX = 0.05
MIN_ACCEPTABLE_DPI = 150.0
CRITICAL_LOW_DPI = 100.0
QUALITY_BLUR_LAPLACIAN_MIN = 100.0
QUALITY_SKEW_DEG_MAX = 2.0
MULTICOLUMN_GAP_RATIO = 0.03
HANDWRITING_DRAWING_THRESHOLD = 15


@dataclass(frozen=True)
class ProviderConfig:
    """Provider-specific token, rate-limit, and concurrency preset."""

    provider: str
    default_model: str
    context_window_tokens: int
    max_input_tokens: int
    max_output_tokens: int
    chunk_max_input_tokens: int
    chunk_max_chars: int
    chunk_overlap_tokens: int
    safety_margin_tokens: int
    tpm_limit: int
    rpm_limit: int
    max_concurrency: int
    chars_per_token_estimate: float


PROVIDER_CONFIGS: Dict[str, ProviderConfig] = {
    PROVIDER_GEMINI: ProviderConfig(
        provider=PROVIDER_GEMINI,
        default_model=GEMINI_MODEL,
        context_window_tokens=1_000_000,
        max_input_tokens=32_000,
        max_output_tokens=4_096,
        chunk_max_input_tokens=12_000,
        chunk_max_chars=36_000,
        chunk_overlap_tokens=350,
        safety_margin_tokens=512,
        tpm_limit=250_000,
        rpm_limit=15,
        max_concurrency=2,
        chars_per_token_estimate=3.5,
    ),
    PROVIDER_GROQ: ProviderConfig(
        provider=PROVIDER_GROQ,
        default_model=GROQ_MODEL,
        context_window_tokens=131_072,
        max_input_tokens=5_500,
        max_output_tokens=2_048,
        chunk_max_input_tokens=3_500,
        chunk_max_chars=11_000,
        chunk_overlap_tokens=200,
        safety_margin_tokens=300,
        tpm_limit=8_000,
        rpm_limit=10,
        max_concurrency=1,
        chars_per_token_estimate=3.2,
    ),
}


def get_provider_config(provider: str) -> ProviderConfig:
    """Return provider-specific budget and rate-limit configuration."""
    normalized = (provider or "").strip().lower()
    if normalized not in PROVIDER_CONFIGS:
        raise ValueError(
            f"Unsupported provider '{provider}'. Expected one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )
    return PROVIDER_CONFIGS[normalized]


def get_default_model(provider: str) -> str:
    """Return the configured default model ID for the given provider."""
    return get_provider_config(provider).default_model


def get_api_key(provider: str) -> str:
    """Read provider API key strictly from backend environment variables / .env."""
    normalized = (provider or "").strip().lower()
    if normalized not in PROVIDER_API_KEY_ENV:
        raise ValueError(
            f"Unsupported provider '{provider}'. Expected one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )
    env_name = PROVIDER_API_KEY_ENV[normalized]
    value = os.environ.get(env_name, "").strip()
    if not value:
        # Re-read .env in case credentials were added after the server started.
        _load_dotenv(_ENV_PATH)
        value = os.environ.get(env_name, "").strip()
    return value


def is_provider_configured(provider: str) -> bool:
    """Return True if the provider has a non-empty backend API key configured."""
    return bool(get_api_key(provider))

"""Centralized configuration for LLM providers, models, and limits."""

import os

PROVIDER_GEMINI = "gemini"
PROVIDER_GROQ = "groq"
SUPPORTED_PROVIDERS = (PROVIDER_GEMINI, PROVIDER_GROQ)

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_API_BASE_URL = os.environ.get("GROQ_API_BASE_URL", "https://api.groq.com/openai/v1")

ANALYSIS_MAX_CHARS = 40_000
COMPARISON_MAX_CHARS = 20_000
LLM_TIMEOUT_SECONDS = 120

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


def get_default_model(provider: str) -> str:
    """Return the configured default model ID for the given provider."""
    normalized = provider.strip().lower()
    if normalized == PROVIDER_GEMINI:
        return GEMINI_MODEL
    if normalized == PROVIDER_GROQ:
        return GROQ_MODEL
    raise ValueError(
        f"Unsupported provider '{provider}'. Expected one of: {', '.join(SUPPORTED_PROVIDERS)}."
    )

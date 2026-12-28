"""Pluggable OCR backend interface with conditional PyMuPDF/Tesseract support."""

from dataclasses import dataclass, field
import logging
import shutil
from typing import List, Optional, Protocol

import pymupdf

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OCRResult:
    """Result of attempting OCR on a single PDF page."""

    text: str
    backend: str
    available: bool
    confidence: Optional[float] = None
    warnings: List[str] = field(default_factory=list)


class OCRBackend(Protocol):
    """Protocol for pluggable OCR engines (e.g., Tesseract, future RapidOCR)."""

    name: str

    def is_available(self) -> bool:
        """Return True when the OCR backend is ready to run locally."""
        ...

    def extract_page_text(
        self,
        page: pymupdf.Page,
        language: Optional[str] = None,
    ) -> OCRResult:
        """Run OCR on a PyMuPDF page and return extracted text and quality metadata."""
        ...


_PYMUPDF_LANG_MAP = {
    "en": "eng",
    "es": "spa",
    "fr": "fra",
    "de": "deu",
    "pt": "por",
    "it": "ita",
}


class TesseractOCRBackend:
    """Conditional OCR backend using PyMuPDF's built-in Tesseract integration."""

    name = "tesseract"

    def __init__(self, dpi: int = 200) -> None:
        self.dpi = dpi

    def is_available(self) -> bool:
        if not shutil.which("tesseract"):
            return False
        try:
            tessdata = pymupdf.get_tessdata()
            return bool(tessdata)
        except Exception:
            return False

    def extract_page_text(
        self,
        page: pymupdf.Page,
        language: Optional[str] = None,
    ) -> OCRResult:
        if not self.is_available():
            return OCRResult(
                text="",
                backend=self.name,
                available=False,
                confidence=0.0,
                warnings=["ocr_unavailable: Tesseract / tessdata is not installed"],
            )

        lang_code = _PYMUPDF_LANG_MAP.get((language or "en").lower(), "eng")
        try:
            tp = page.get_textpage_ocr(language=lang_code, dpi=self.dpi, full=True)
            text = page.get_text("text", textpage=tp) or ""
            # PyMuPDF doesn't expose per-word Tesseract confidences directly; estimate conservatively.
            non_ws = sum(1 for ch in text if not ch.isspace())
            confidence = 0.7 if non_ws >= 20 else (0.3 if non_ws > 0 else 0.0)
            warnings: List[str] = []
            if non_ws == 0:
                warnings.append("ocr_empty_output: OCR produced no text for page")
            return OCRResult(
                text=text,
                backend=self.name,
                available=True,
                confidence=confidence,
                warnings=warnings,
            )
        except Exception as e:
            logger.warning("Tesseract OCR failed on page: %s", e)
            return OCRResult(
                text="",
                backend=self.name,
                available=True,
                confidence=0.0,
                warnings=[f"ocr_failed: {e}"],
            )


def get_default_ocr_backend() -> OCRBackend:
    """Return the default modular OCR backend (swap here for RapidOCR later)."""
    return TesseractOCRBackend()

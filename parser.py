import logging
import re

import pymupdf

logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extracts text from a PDF file provided as bytes.
    Includes basic whitespace cleanup.
    """
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            text_pages = [page.get_text("text") for page in doc]

        full_text = "\n".join(text_pages)

        # Basic cleanup: remove multiple consecutive newlines and spaces
        clean_text = re.sub(r"\n+", "\n", full_text)
        clean_text = re.sub(r" +", " ", clean_text)

        return clean_text.strip()
    except Exception as e:
        logger.error("Error extracting text from PDF: %s", e)
        raise ValueError(
            "Failed to parse PDF file. Ensure it is a valid PDF document."
        ) from e

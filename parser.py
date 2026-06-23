import fitz  # PyMuPDF
import re
import logging

logger = logging.getLogger(__name__)

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extracts text from a PDF file provided as bytes.
    Includes basic whitespace cleanup.
    """
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text_pages = []
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text_pages.append(page.get_text("text"))
        
        full_text = "\n".join(text_pages)
        
        # Basic cleanup: remove multiple consecutive newlines and spaces
        clean_text = re.sub(r'\n+', '\n', full_text)
        clean_text = re.sub(r' +', ' ', clean_text)
        
        return clean_text.strip()
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        raise ValueError(f"Failed to parse PDF file. Ensure it is a valid PDF document. Details: {e}")

"""Page-aware PDF text and structured table extraction with conditional OCR."""

import logging
import re
from typing import List, Optional, Tuple

import pymupdf

from src import config
from src.ingestion.ocr import OCRBackend, get_default_ocr_backend
from src.ingestion.profiler import DocumentProfile, _measure_garbled_ratio
from src.models import PageText, TableData

logger = logging.getLogger(__name__)


def _extract_tables_for_page(page: pymupdf.Page, page_number: int) -> Tuple[List[TableData], List[pymupdf.Rect]]:
    """Extract structured tables from a page along with their bounding boxes."""
    tables: List[TableData] = []
    bboxes: List[pymupdf.Rect] = []
    try:
        found = page.find_tables()
        if not found or not found.tables:
            return tables, bboxes
        for idx, tbl in enumerate(found.tables, start=1):
            raw_rows = tbl.extract() or []
            cleaned_rows = [
                ["" if cell is None else str(cell).strip() for cell in row]
                for row in raw_rows
            ]
            if not cleaned_rows:
                continue
            headers = cleaned_rows[0]
            body = cleaned_rows[1:] if len(cleaned_rows) > 1 else []
            # Skip trivial 1x1 noise "tables"
            if len(headers) <= 1 and not body:
                continue
            table_id = f"p{page_number}_t{idx}"
            tables.append(
                TableData(
                    table_id=table_id,
                    page_number=page_number,
                    headers=headers,
                    rows=body,
                )
            )
            if getattr(tbl, "bbox", None):
                bboxes.append(pymupdf.Rect(tbl.bbox))
    except Exception as e:
        logger.debug("Table extraction skipped on page %d: %s", page_number, e)
    return tables, bboxes


def _rect_overlaps_any(rect: pymupdf.Rect, regions: List[pymupdf.Rect], threshold: float = 0.5) -> bool:
    area = float(rect.width * rect.height)
    if area <= 0:
        return False
    for region in regions:
        inter = rect & region
        if not inter.is_empty and (float(inter.width * inter.height) / area) >= threshold:
            return True
    return False


def _sort_blocks_reading_order(
    blocks: List[tuple],
    page_width: float,
) -> List[tuple]:
    """Order text blocks preserving left-to-right column reading order when multi-column."""
    if len(blocks) <= 1 or page_width <= 0:
        return sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))

    # Identify narrow blocks that could sit in columns
    narrow = [b for b in blocks if (b[2] - b[0]) < 0.52 * page_width]
    if len(narrow) < 4:
        return sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))

    mid_x = page_width / 2.0
    left = [b for b in narrow if ((b[0] + b[2]) / 2.0) < mid_x]
    right = [b for b in narrow if ((b[0] + b[2]) / 2.0) >= mid_x]
    if len(left) >= 2 and len(right) >= 2:
        # Check that left/right actually sit on separate halves horizontally
        left_max_x = max(b[2] for b in left)
        right_min_x = min(b[0] for b in right)
        if right_min_x >= left_max_x - 10:
            wide = [b for b in blocks if b not in narrow]
            if not wide:
                return (
                    sorted(left, key=lambda b: (round(b[1], 1), round(b[0], 1)))
                    + sorted(right, key=lambda b: (round(b[1], 1), round(b[0], 1)))
                )
            # Keep wide header/footer bands in vertical position relative to column body
            col_top = min(b[1] for b in narrow)
            col_bottom = max(b[3] for b in narrow)
            top_wide = sorted([b for b in wide if b[3] <= col_top + 10], key=lambda b: (b[1], b[0]))
            bot_wide = sorted([b for b in wide if b[1] >= col_bottom - 10], key=lambda b: (b[1], b[0]))
            mid_wide = sorted(
                [b for b in wide if b not in top_wide and b not in bot_wide],
                key=lambda b: (b[1], b[0]),
            )
            return (
                top_wide
                + sorted(left, key=lambda b: (round(b[1], 1), round(b[0], 1)))
                + sorted(right, key=lambda b: (round(b[1], 1), round(b[0], 1)))
                + mid_wide
                + bot_wide
            )

    return sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))


def _extract_digital_page_text(
    page: pymupdf.Page,
    tables: List[TableData],
    table_bboxes: List[pymupdf.Rect],
) -> str:
    """Extract text preserving paragraph breaks, reading order, and deterministic table blocks."""
    raw_blocks = page.get_text("blocks") or []
    text_blocks = [
        b for b in raw_blocks if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
    ]
    if not text_blocks and not tables:
        return ""

    # Filter out raw text blocks covered by reconstructed tables and insert tables at their y position.
    entries: List[Tuple[float, float, str]] = []
    ordered_text = _sort_blocks_reading_order(text_blocks, float(page.rect.width))

    if table_bboxes:
        non_table_blocks = [
            b
            for b in ordered_text
            if not _rect_overlaps_any(pymupdf.Rect(b[:4]), table_bboxes)
        ]
        # Preserve reading order while interleaving tables by vertical top coordinate.
        for idx, b in enumerate(non_table_blocks):
            entries.append((float(b[1]), float(idx), str(b[4]).rstrip()))
        for tbl, rect in zip(tables, table_bboxes):
            entries.append((float(rect.y0), 10_000.0, tbl.to_deterministic_text()))
        entries.sort(key=lambda item: (item[0], item[1]))
        return "\n\n".join(text for _, _, text in entries).strip()

    return "\n\n".join(str(b[4]).rstrip() for b in ordered_text).strip()


def extract_pages(
    file_bytes: bytes,
    profile: Optional[DocumentProfile] = None,
    enable_ocr: Optional[bool] = None,
    ocr_backend: Optional[OCRBackend] = None,
) -> List[PageText]:
    """
    Extract structured PageText objects preserving page numbers, reading order,
    table structures, blank-page flags, and conditional OCR fallbacks.
    """
    use_ocr = config.ENABLE_OCR if enable_ocr is None else enable_ocr
    backend = ocr_backend if ocr_backend is not None else get_default_ocr_backend()
    page_profiles = {p.page_number: p for p in profile.pages} if profile else {}

    pages: List[PageText] = []
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            if doc.is_encrypted:
                raise ValueError("PDF is password-protected and cannot be parsed.")

            for idx, page in enumerate(doc):
                page_number = idx + 1
                prof = page_profiles.get(page_number)
                warnings: List[str] = []

                tables, table_bboxes = _extract_tables_for_page(page, page_number)
                raw_text = _extract_digital_page_text(page, tables, table_bboxes)
                non_ws = len(re.sub(r"\s+", "", raw_text))
                garbled = _measure_garbled_ratio(raw_text)

                is_blank = (prof.page_kind == "blank" and non_ws == 0 and not tables) if prof else (non_ws == 0 and not tables)
                needs_ocr = False
                if prof:
                    needs_ocr = prof.page_kind in ("scanned", "hybrid") or prof.bad_text_layer
                elif non_ws < config.DIGITAL_MIN_CHARS and len(page.get_image_info(xrefs=False)) > 0:
                    needs_ocr = True
                elif non_ws > 0 and garbled >= config.BAD_TEXT_GARBLED_RATIO_MAX:
                    needs_ocr = True

                extraction_method = "blank" if is_blank else "pymupdf_text"
                extraction_quality: Optional[float] = (
                    1.0 if is_blank else round(max(0.0, 1.0 - garbled), 3)
                )

                if garbled >= config.BAD_TEXT_GARBLED_RATIO_MAX and non_ws > 0:
                    warnings.append(f"bad_text_layer: {garbled * 100:.1f}% garbled characters")

                if needs_ocr and not is_blank:
                    if use_ocr:
                        lang = prof.language if prof and prof.language != "unknown" else "en"
                        ocr_res = backend.extract_page_text(page, language=lang)
                        warnings.extend(ocr_res.warnings)
                        if ocr_res.available and ocr_res.text.strip():
                            if non_ws < config.DIGITAL_MIN_CHARS or garbled >= config.BAD_TEXT_GARBLED_RATIO_MAX:
                                raw_text = ocr_res.text.strip()
                                extraction_method = f"ocr:{ocr_res.backend}"
                                extraction_quality = ocr_res.confidence
                            else:
                                # Hybrid page: keep clean digital text and append OCR supplement
                                raw_text = f"{raw_text}\n\n{ocr_res.text.strip()}"
                                extraction_method = f"hybrid_ocr:{ocr_res.backend}"
                                extraction_quality = (
                                    min(extraction_quality or 1.0, ocr_res.confidence or 0.7)
                                )
                        elif not ocr_res.available:
                            extraction_method = "ocr_unavailable"
                            extraction_quality = 0.0 if non_ws < config.DIGITAL_MIN_CHARS else extraction_quality
                            warnings.append(
                                f"Page {page_number} requires OCR ({prof.route if prof else 'scanned'}), "
                                "but no OCR backend is available."
                            )
                        else:
                            extraction_method = f"ocr_failed:{ocr_res.backend}"
                            extraction_quality = 0.0 if non_ws < config.DIGITAL_MIN_CHARS else extraction_quality
                    else:
                        extraction_method = "ocr_disabled"
                        warnings.append(
                            f"Page {page_number} flagged for OCR, but ENABLE_OCR is False."
                        )

                pages.append(
                    PageText(
                        page_number=page_number,
                        text=raw_text,
                        raw_text=raw_text,
                        extraction_method=extraction_method,
                        extraction_quality=extraction_quality,
                        is_blank=is_blank,
                        tables=tables,
                        warnings=warnings,
                    )
                )
    except ValueError:
        raise
    except Exception as e:
        logger.error("Error extracting pages from PDF: %s", e)
        raise ValueError(
            "Failed to parse PDF file. Ensure it is a valid PDF document."
        ) from e

    return pages


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Backward-compatible flat text extractor built on top of extract_pages().
    """
    pages = extract_pages(file_bytes, profile=None, enable_ocr=False)
    combined = "\n\n".join(p.text for p in pages if p.text.strip())
    clean_text = re.sub(r"\n{3,}", "\n\n", combined)
    return clean_text.strip()

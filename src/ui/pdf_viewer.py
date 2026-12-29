"""PyMuPDF-based PDF page renderer with quote/search highlighting for Extraction Studio."""

import io
import re
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw
import pymupdf


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


_QUOTE_TRANS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u00a0": " ",
})


def find_highlight_rects_with_mode(
    page: pymupdf.Page,
    query: str,
) -> Tuple[List[pymupdf.Rect], str]:
    """Locate highlight rectangles and report match mode: 'full', 'partial', or 'none'."""
    cleaned = (query or "").strip()
    if len(cleaned) < 2:
        return [], "none"
    rects = page.search_for(cleaned)
    if rects:
        return rects, "full"
    ws_norm = re.sub(r"\s+", " ", cleaned)
    rects = page.search_for(ws_norm)
    if rects:
        return rects, "full"
    ascii_norm = ws_norm.translate(_QUOTE_TRANS)
    if ascii_norm != ws_norm:
        rects = page.search_for(ascii_norm)
        if rects:
            return rects, "full"
    for candidate in (ws_norm, ascii_norm):
        for slice_len in (65, 40):
            if len(candidate) > slice_len:
                rects = page.search_for(candidate[:slice_len])
                if rects:
                    return rects, "partial"
    return [], "none"


def _find_highlight_rects(page: pymupdf.Page, query: str) -> List[pymupdf.Rect]:
    """Backward-compatible wrapper returning highlight rectangles only."""
    rects, _mode = find_highlight_rects_with_mode(page, query)
    return rects


def render_pdf_page_with_highlight_status(
    file_bytes: bytes,
    page_number: int,
    highlight_query: Optional[str] = None,
    accent_hex: str = "#873F3A",
    dpi: int = 130,
) -> Tuple[bytes, int, int, str]:
    """
    Render a 1-indexed PDF page to PNG bytes with highlight match mode.
    Returns (png_bytes, total_pages, match_count, highlight_mode) where
    highlight_mode is 'full', 'partial', or 'none'.
    """
    with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError("PDF contains no pages.")
        idx = max(0, min(total_pages - 1, page_number - 1))
        page = doc[idx]

        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("RGBA")

        match_count = 0
        highlight_mode = "none"
        query = (highlight_query or "").strip()
        if query and len(query) >= 2:
            rects, highlight_mode = find_highlight_rects_with_mode(page, query)

            if rects:
                match_count = len(rects)
                overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)
                r, g, b = _hex_to_rgb(accent_hex)
                alpha_fill = 58 if highlight_mode == "full" else 34
                for rect in rects:
                    x0 = int(rect.x0 * zoom) - 2
                    y0 = int(rect.y0 * zoom) - 1
                    x1 = int(rect.x1 * zoom) + 2
                    y1 = int(rect.y1 * zoom) + 1
                    draw.rectangle(
                        [x0, y0, x1, y1],
                        fill=(r, g, b, alpha_fill),
                        outline=(r, g, b, 190),
                        width=1,
                    )
                img = Image.alpha_composite(img, overlay)

        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return buf.getvalue(), total_pages, match_count, highlight_mode


def render_pdf_page_with_highlights(
    file_bytes: bytes,
    page_number: int,
    highlight_query: Optional[str] = None,
    accent_hex: str = "#873F3A",
    dpi: int = 130,
) -> Tuple[bytes, int, int]:
    """
    Backward-compatible wrapper returning (png_bytes, total_pages, match_count).
    """
    png_bytes, total_pages, match_count, _mode = render_pdf_page_with_highlight_status(
        file_bytes,
        page_number,
        highlight_query=highlight_query,
        accent_hex=accent_hex,
        dpi=dpi,
    )
    return png_bytes, total_pages, match_count


def find_query_pages(file_bytes: bytes, query: str, max_hits: int = 20) -> List[int]:
    """Return 1-indexed page numbers matching a case-insensitive text search."""
    q = (query or "").strip()
    if not q or len(q) < 3:
        return []
    hits: List[int] = []
    with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
        for idx, page in enumerate(doc):
            if page.search_for(q):
                hits.append(idx + 1)
                if len(hits) >= max_hits:
                    break
    return hits


def render_page_thumbnails(
    file_bytes: bytes,
    page_numbers: List[int],
    width_px: int = 110,
) -> List[Tuple[int, bytes]]:
    """Render compact PNG thumbnails for selected 1-indexed pages."""
    thumbs: List[Tuple[int, bytes]] = []
    with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
        total = len(doc)
        for pno in page_numbers:
            if not (1 <= pno <= total):
                continue
            page = doc[pno - 1]
            scale = width_px / max(float(page.rect.width), 1.0)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            thumbs.append((pno, pix.tobytes("png")))
    return thumbs

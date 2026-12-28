"""PyMuPDF-based PDF page renderer with quote/search highlighting for Extraction Studio."""

import io
import re
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw
import pymupdf


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def render_pdf_page_with_highlights(
    file_bytes: bytes,
    page_number: int,
    highlight_query: Optional[str] = None,
    accent_hex: str = "#873F3A",
    dpi: int = 130,
) -> Tuple[bytes, int, int]:
    """
    Render a 1-indexed PDF page to PNG bytes, optionally highlighting matching text passages.
    Returns (png_bytes, total_pages, match_count).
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
        query = (highlight_query or "").strip()
        if query and len(query) >= 4:
            # Try full query first, then a shorter anchor slice if multiline quote wrapped awkwardly
            rects = page.search_for(query)
            if not rects:
                normalized = re.sub(r"\s+", " ", query)
                rects = page.search_for(normalized)
            if not rects and len(normalized) > 65:
                rects = page.search_for(normalized[:65])

            if rects:
                match_count = len(rects)
                overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)
                r, g, b = _hex_to_rgb(accent_hex)
                for rect in rects:
                    x0 = int(rect.x0 * zoom) - 2
                    y0 = int(rect.y0 * zoom) - 1
                    x1 = int(rect.x1 * zoom) + 2
                    y1 = int(rect.y1 * zoom) + 1
                    draw.rectangle(
                        [x0, y0, x1, y1],
                        fill=(r, g, b, 58),
                        outline=(r, g, b, 190),
                        width=1,
                    )
                img = Image.alpha_composite(img, overlay)

        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return buf.getvalue(), total_pages, match_count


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

"""Ingestion profiling for PDFs: identity, page classification, quality, layout, and language."""

from collections import Counter
import hashlib
import logging
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
import pymupdf

from src import config

logger = logging.getLogger(__name__)

PageKind = Literal["digital", "scanned", "hybrid", "blank"]
PageRoute = Literal[
    "direct_text",
    "layout_parser",
    "ocr",
    "ocr_with_cleanup",
    "human_review",
    "skip_blank",
]
DocumentType = Literal["digital", "scanned", "mixed", "blank"]

_CID_TOKEN_RE = re.compile(r"\(cid:\d+\)")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+")
_SIGNATURE_CUE_RE = re.compile(
    r"\b(signature|signed\s+by|witness|initials|authorized\s+signatory|date\s+signed)\b",
    re.IGNORECASE,
)

# Compact stopword sets for fast offline Latin-script language identification.
_STOPWORDS: Dict[str, set[str]] = {
    "en": {
        "the", "and", "of", "to", "in", "shall", "for", "that", "with", "this",
        "is", "or", "by", "as", "be", "not", "any", "from", "agreement", "party",
    },
    "es": {
        "el", "la", "los", "las", "de", "del", "que", "en", "para", "con",
        "por", "una", "uno", "como", "este", "esta", "sobre", "entre", "contrato", "parte",
    },
    "fr": {
        "le", "la", "les", "des", "une", "que", "qui", "dans", "pour", "avec",
        "par", "sur", "est", "sont", "pas", "aux", "cette", "entre", "contrat", "partie",
    },
    "de": {
        "der", "die", "das", "und", "den", "des", "ist", "von", "mit", "für",
        "auf", "eine", "ein", "nicht", "wird", "auch", "sind", "bei", "vertrag", "partei",
    },
    "pt": {
        "de", "do", "da", "dos", "das", "que", "em", "para", "com", "por",
        "uma", "como", "não", "mais", "este", "esta", "entre", "pela", "contrato", "parte",
    },
    "it": {
        "il", "la", "le", "gli", "di", "del", "della", "che", "per", "con",
        "una", "uno", "non", "sono", "come", "questo", "questa", "tra", "contratto", "parte",
    },
}


class PageProfile(BaseModel):
    """Per-page ingestion classification and routing recommendation."""

    page_number: int = Field(ge=1)
    page_kind: PageKind
    route: PageRoute
    route_reason: str
    text_length: int
    image_count: int
    image_coverage: float = Field(ge=0.0, le=1.0)
    garbled_ratio: float = Field(ge=0.0, le=1.0)
    bad_text_layer: bool
    column_count: int = Field(ge=1)
    table_count: int = Field(ge=0)
    form_field_count: int = Field(ge=0)
    handwriting_suspect: bool
    effective_dpi: Optional[float] = None
    blur_score: Optional[float] = None
    skew_angle_deg: Optional[float] = None
    quality_issues: List[str] = Field(default_factory=list)
    script: str
    language: str


class DocumentProfile(BaseModel):
    """Document-level ingestion profile built from per-page classifications."""

    sha256: str
    file_size_bytes: int
    page_count: int
    is_encrypted: bool
    document_type: DocumentType
    recommended_route: str
    dominant_script: str
    dominant_language: str
    pages: List[PageProfile] = Field(default_factory=list)

    def to_dataframe_rows(self) -> List[Dict[str, Any]]:
        """Return flat row dictionaries suitable for pandas DataFrame display/export."""
        short_hash = self.sha256[:12]
        rows: List[Dict[str, Any]] = []
        for page in self.pages:
            rows.append(
                {
                    "SHA-256": short_hash,
                    "Page": page.page_number,
                    "Type": page.page_kind,
                    "Route": page.route,
                    "Text Chars": page.text_length,
                    "Image Cov (%)": round(page.image_coverage * 100, 1),
                    "Images": page.image_count,
                    "Garbled (%)": round(page.garbled_ratio * 100, 2),
                    "Bad Text": page.bad_text_layer,
                    "Columns": page.column_count,
                    "Tables": page.table_count,
                    "Forms": page.form_field_count,
                    "Handwriting?": page.handwriting_suspect,
                    "DPI": round(page.effective_dpi, 1) if page.effective_dpi is not None else None,
                    "Blur Score": round(page.blur_score, 1) if page.blur_score is not None else None,
                    "Skew (°)": round(page.skew_angle_deg, 2) if page.skew_angle_deg is not None else None,
                    "Quality Issues": ", ".join(page.quality_issues) if page.quality_issues else "ok",
                    "Script": page.script,
                    "Language": page.language,
                    "Reason": page.route_reason,
                }
            )
        return rows


def compute_sha256(file_bytes: bytes) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of raw file bytes."""
    return hashlib.sha256(file_bytes).hexdigest()


def _measure_garbled_ratio(text: str) -> float:
    if not text:
        return 0.0
    cid_chars = sum(len(m.group(0)) for m in _CID_TOKEN_RE.finditer(text))
    text_no_cid = _CID_TOKEN_RE.sub("", text)

    total = len(re.sub(r"\s+", "", text))
    if total == 0:
        return 0.0

    bad = cid_chars
    for ch in text_no_cid:
        if ch.isspace():
            continue
        code = ord(ch)
        if (
            ch == "\ufffd"
            or (code < 32 and ch not in ("\n", "\r", "\t"))
            or code == 127
            or (0xE000 <= code <= 0xF8FF)
            or (0xFFF0 <= code <= 0xFFFF)
        ):
            bad += 1
    return min(1.0, bad / total)


def _compute_image_coverage_and_dpi(
    page: pymupdf.Page,
) -> Tuple[int, float, Optional[float]]:
    """Compute deduplicated image coverage via a 100x100 occupancy grid and min significant DPI."""
    rect = page.rect
    page_w = float(rect.width)
    page_h = float(rect.height)
    page_area = page_w * page_h
    if page_area <= 0:
        return 0, 0.0, None

    images = page.get_image_info(xrefs=False)
    if not images:
        return 0, 0.0, None

    grid_size = 100
    grid = np.zeros((grid_size, grid_size), dtype=bool)
    min_dpi: Optional[float] = None

    for info in images:
        bbox_raw = info.get("bbox")
        if not bbox_raw:
            continue
        bbox = pymupdf.Rect(bbox_raw) & rect
        if bbox.is_empty or bbox.width <= 0 or bbox.height <= 0:
            continue

        x0 = max(0, min(grid_size - 1, int(((bbox.x0 - rect.x0) / page_w) * grid_size)))
        x1 = max(x0 + 1, min(grid_size, int(np.ceil(((bbox.x1 - rect.x0) / page_w) * grid_size))))
        y0 = max(0, min(grid_size - 1, int(((bbox.y0 - rect.y0) / page_h) * grid_size)))
        y1 = max(y0 + 1, min(grid_size, int(np.ceil(((bbox.y1 - rect.y0) / page_h) * grid_size))))
        grid[y0:y1, x0:x1] = True

        img_frac = (bbox.width * bbox.height) / page_area
        px_w = info.get("width") or 0
        px_h = info.get("height") or 0
        if img_frac >= config.SIGNIFICANT_IMAGE_COVERAGE_MIN and px_w > 0 and px_h > 0:
            dpi_x = px_w / (bbox.width / 72.0)
            dpi_y = px_h / (bbox.height / 72.0)
            eff_dpi = min(dpi_x, dpi_y)
            min_dpi = eff_dpi if min_dpi is None else min(min_dpi, eff_dpi)

    coverage = float(grid.mean())
    return len(images), coverage, min_dpi


def _estimate_columns(page: pymupdf.Page) -> int:
    """Estimate text column count from horizontal projection gaps of body blocks."""
    page_w = float(page.rect.width)
    if page_w <= 0:
        return 1

    blocks = page.get_text("blocks")
    text_blocks = [
        b for b in blocks if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
    ]
    if len(text_blocks) < 4:
        return 1

    # Exclude wide blocks (titles, headers, full-width paragraphs) that bridge columns.
    narrow_blocks = [b for b in text_blocks if (b[2] - b[0]) < 0.6 * page_w]
    if len(narrow_blocks) < 4:
        return 1

    bins = 100
    occupancy = np.zeros(bins, dtype=bool)
    x_origin = float(page.rect.x0)
    for b in narrow_blocks:
        start = max(0, min(bins - 1, int(((b[0] - x_origin) / page_w) * bins)))
        end = max(start + 1, min(bins, int(np.ceil(((b[2] - x_origin) / page_w) * bins))))
        occupancy[start:end] = True

    active = np.flatnonzero(occupancy)
    if active.size == 0:
        return 1

    min_gap_bins = max(2, int(round(config.MULTICOLUMN_GAP_RATIO * bins)))
    columns = 1
    gap = 0
    for is_occ in occupancy[active[0] : active[-1] + 1]:
        if is_occ:
            if gap >= min_gap_bins:
                columns += 1
            gap = 0
        else:
            gap += 1
    return columns


def _count_tables(page: pymupdf.Page) -> int:
    try:
        found = page.find_tables()
        return len(found.tables) if found and found.tables else 0
    except Exception:
        return 0


def _count_form_fields(page: pymupdf.Page) -> int:
    try:
        widgets = page.widgets()
        return sum(1 for _ in widgets) if widgets else 0
    except Exception:
        return 0


def _detect_handwriting_suspect(
    page: pymupdf.Page,
    text: str,
    page_kind: PageKind,
) -> bool:
    """Heuristic flag for likely handwritten signatures or annotations."""
    has_sig_cue = bool(_SIGNATURE_CUE_RE.search(text))
    try:
        drawings = page.get_drawings()
        dense_strokes = len(drawings) >= config.HANDWRITING_DRAWING_THRESHOLD
    except Exception:
        dense_strokes = False

    if page_kind in ("scanned", "hybrid") and has_sig_cue:
        return True
    if dense_strokes and (has_sig_cue or page_kind == "hybrid"):
        return True
    return False


def _render_grayscale(page: pymupdf.Page, target_dpi: int = 120) -> np.ndarray:
    """Render a page to a grayscale uint8 numpy array capped at ~1000px wide."""
    page_w_in = max(float(page.rect.width) / 72.0, 1.0)
    capped_dpi = min(target_dpi, int(1000 / page_w_in))
    dpi = max(36, capped_dpi)
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    return arr.copy()


def _compute_blur_score(gray: np.ndarray) -> float:
    """Variance of a 3x3 discrete Laplacian; lower values indicate blurrier pages."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    g = gray.astype(np.float32)
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(lap.var())


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate page skew in degrees via horizontal projection-profile variance."""
    if gray.shape[0] < 16 or gray.shape[1] < 16:
        return 0.0

    img = Image.fromarray(gray, mode="L")
    max_dim = 360
    if img.width > max_dim:
        new_h = max(16, int(img.height * (max_dim / img.width)))
        img = img.resize((max_dim, new_h), Image.Resampling.BILINEAR)

    arr = np.asarray(img, dtype=np.float32)
    std = float(arr.std())
    if std < 1e-3:
        return 0.0

    threshold = float(arr.mean()) - 0.5 * std
    ink = (arr < threshold).astype(np.uint8) * 255
    if ink.sum() == 0:
        return 0.0

    ink_img = Image.fromarray(ink, mode="L")

    def _score(angle: float) -> float:
        rotated = np.asarray(
            ink_img.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0),
            dtype=np.float32,
        )
        row_sums = rotated.sum(axis=1)
        return float(row_sums.var())

    coarse_angles = np.arange(-10.0, 10.5, 2.0)
    best_angle = float(max(coarse_angles, key=_score))

    fine_angles = np.arange(best_angle - 1.5, best_angle + 1.51, 0.5)
    best_angle = float(max(fine_angles, key=_score))
    return best_angle


def _detect_script_and_language(text: str) -> Tuple[str, str]:
    """Detect dominant Unicode script and (for Latin text) likely language."""
    script_counts: Counter[str] = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        code = ord(ch)
        if code <= 0x024F or (0x1E00 <= code <= 0x1EFF):
            script_counts["latin"] += 1
        elif 0x0900 <= code <= 0x097F:
            script_counts["devanagari"] += 1
        elif 0x0400 <= code <= 0x04FF:
            script_counts["cyrillic"] += 1
        elif 0x0600 <= code <= 0x06FF:
            script_counts["arabic"] += 1
        elif 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF:
            script_counts["cjk"] += 1
        elif 0xAC00 <= code <= 0xD7AF:
            script_counts["hangul"] += 1
        elif 0x0370 <= code <= 0x03FF:
            script_counts["greek"] += 1
        elif 0x0590 <= code <= 0x05FF:
            script_counts["hebrew"] += 1
        else:
            script_counts["other"] += 1

    total_alpha = sum(script_counts.values())
    if total_alpha == 0:
        return "unknown", "unknown"

    dominant_script, top_count = script_counts.most_common(1)[0]
    if top_count / total_alpha < 0.65:
        script = "mixed"
    else:
        script = dominant_script

    if script != "latin":
        return script, f"non-latin:{script}"

    words = [w.lower() for w in _WORD_RE.findall(text)]
    if len(words) < 10:
        return script, "unknown"

    word_counts = Counter(words)
    scores = {
        lang: sum(word_counts.get(sw, 0) for sw in sw_set)
        for lang, sw_set in _STOPWORDS.items()
    }
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_lang, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0
    if top_score >= 2 and top_score > second_score:
        return script, top_lang
    return script, "unknown"


def _classify_page_kind(text_length: int, image_coverage: float) -> PageKind:
    has_text = text_length >= config.DIGITAL_MIN_CHARS
    heavy_image = image_coverage >= config.SCANNED_IMAGE_COVERAGE_MIN
    if not has_text and image_coverage < 0.05:
        return "blank"
    if not has_text and image_coverage >= 0.05:
        return "scanned"
    if has_text and heavy_image:
        return "hybrid"
    return "digital"


def _decide_route(
    page_kind: PageKind,
    bad_text_layer: bool,
    column_count: int,
    table_count: int,
    form_field_count: int,
    handwriting_suspect: bool,
    effective_dpi: Optional[float],
    quality_issues: List[str],
) -> Tuple[PageRoute, str]:
    if page_kind == "blank" and form_field_count == 0:
        return "skip_blank", "No text or significant images detected"

    needs_ocr = page_kind in ("scanned", "hybrid") or bad_text_layer
    if needs_ocr:
        if effective_dpi is not None and effective_dpi < config.CRITICAL_LOW_DPI:
            return "human_review", f"Critical low resolution ({effective_dpi:.0f} DPI)"
        if handwriting_suspect and page_kind == "scanned":
            return "human_review", "Scanned page with possible handwriting/signature"
        if quality_issues:
            return "ocr_with_cleanup", f"OCR needed; quality issues: {', '.join(quality_issues)}"
        reason = "Unusable text layer" if bad_text_layer else f"{page_kind.capitalize()} page"
        return "ocr", reason

    layout_signals: List[str] = []
    if table_count > 0:
        layout_signals.append(f"{table_count} table(s)")
    if column_count > 1:
        layout_signals.append(f"{column_count} columns")
    if form_field_count > 0:
        layout_signals.append(f"{form_field_count} form field(s)")

    if layout_signals:
        return "layout_parser", f"Structured layout: {', '.join(layout_signals)}"
    return "direct_text", "Clean digital text page"


def _profile_page(page: pymupdf.Page, page_number: int) -> PageProfile:
    raw_text = page.get_text("text") or ""
    text_length = len(re.sub(r"\s+", "", raw_text))
    garbled_ratio = _measure_garbled_ratio(raw_text)
    bad_text_layer = text_length > 0 and garbled_ratio >= config.BAD_TEXT_GARBLED_RATIO_MAX

    image_count, image_coverage, effective_dpi = _compute_image_coverage_and_dpi(page)
    page_kind = _classify_page_kind(text_length, image_coverage)

    column_count = _estimate_columns(page) if text_length >= config.DIGITAL_MIN_CHARS else 1
    table_count = _count_tables(page)
    form_field_count = _count_form_fields(page)
    handwriting_suspect = _detect_handwriting_suspect(page, raw_text, page_kind)

    blur_score: Optional[float] = None
    skew_angle_deg: Optional[float] = None
    quality_issues: List[str] = []

    if effective_dpi is not None and effective_dpi < config.MIN_ACCEPTABLE_DPI:
        quality_issues.append("low_resolution")

    should_inspect_raster = (
        image_coverage >= config.QUALITY_CHECK_IMAGE_COVERAGE_MIN or bad_text_layer
    )
    if should_inspect_raster:
        gray = _render_grayscale(page)
        blur_score = _compute_blur_score(gray)
        skew_angle_deg = _estimate_skew_angle(gray)
        if blur_score < config.QUALITY_BLUR_LAPLACIAN_MIN:
            quality_issues.append("blurry")
        if abs(skew_angle_deg) > config.QUALITY_SKEW_DEG_MAX:
            quality_issues.append("skewed")

    script, language = _detect_script_and_language(raw_text)
    route, route_reason = _decide_route(
        page_kind=page_kind,
        bad_text_layer=bad_text_layer,
        column_count=column_count,
        table_count=table_count,
        form_field_count=form_field_count,
        handwriting_suspect=handwriting_suspect,
        effective_dpi=effective_dpi,
        quality_issues=quality_issues,
    )

    return PageProfile(
        page_number=page_number,
        page_kind=page_kind,
        route=route,
        route_reason=route_reason,
        text_length=text_length,
        image_count=image_count,
        image_coverage=round(image_coverage, 4),
        garbled_ratio=round(garbled_ratio, 4),
        bad_text_layer=bad_text_layer,
        column_count=column_count,
        table_count=table_count,
        form_field_count=form_field_count,
        handwriting_suspect=handwriting_suspect,
        effective_dpi=round(effective_dpi, 1) if effective_dpi is not None else None,
        blur_score=round(blur_score, 1) if blur_score is not None else None,
        skew_angle_deg=round(skew_angle_deg, 2) if skew_angle_deg is not None else None,
        quality_issues=quality_issues,
        script=script,
        language=language,
    )


def profile_pdf(file_bytes: bytes) -> DocumentProfile:
    """Profile a PDF document per page before text extraction or OCR routing."""
    if not file_bytes:
        raise ValueError("PDF file is empty (0 bytes).")

    file_size = len(file_bytes)
    if file_size > config.MAX_PDF_BYTES:
        mb = file_size / (1024 * 1024)
        limit_mb = config.MAX_PDF_BYTES / (1024 * 1024)
        raise ValueError(
            f"PDF is too large ({mb:.1f} MB). Maximum supported size is {limit_mb:.0f} MB."
        )

    sha256 = compute_sha256(file_bytes)

    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            is_encrypted = bool(doc.is_encrypted)
            if is_encrypted:
                raise ValueError(
                    "PDF is encrypted or password-protected. Provide an unlocked copy."
                )

            if len(doc) == 0:
                raise ValueError("PDF contains 0 pages and cannot be analyzed.")

            if len(doc) > config.MAX_PDF_PAGES:
                raise ValueError(
                    f"PDF has {len(doc)} pages, exceeding the {config.MAX_PDF_PAGES}-page limit."
                )

            pages = [
                _profile_page(page, idx + 1)
                for idx, page in enumerate(doc)
            ]
    except ValueError:
        raise
    except Exception as e:
        logger.error("Error profiling PDF (sha256=%s): %s", sha256[:12], e)
        raise ValueError(
            "PDF appears corrupt or invalid. Ensure it is a valid, unencrypted PDF document."
        ) from e

    kinds = {p.page_kind for p in pages if p.page_kind != "blank"}
    if not kinds:
        document_type: DocumentType = "blank"
    elif kinds == {"digital"}:
        document_type = "digital"
    elif kinds == {"scanned"}:
        document_type = "scanned"
    else:
        document_type = "mixed"

    route_counts = Counter(p.route for p in pages if p.route != "skip_blank")
    if not route_counts:
        recommended_route = "skip_blank"
    elif len(route_counts) == 1:
        recommended_route = next(iter(route_counts))
    else:
        ordered = ", ".join(r for r, _ in route_counts.most_common())
        recommended_route = f"mixed ({ordered})"

    script_counts = Counter(p.script for p in pages if p.script != "unknown")
    dominant_script = script_counts.most_common(1)[0][0] if script_counts else "unknown"

    lang_counts = Counter(
        p.language
        for p in pages
        if p.language != "unknown" and not p.language.startswith("non-latin:")
    )
    if lang_counts:
        dominant_language = lang_counts.most_common(1)[0][0]
    elif dominant_script not in ("unknown", "latin", "mixed"):
        dominant_language = f"non-latin:{dominant_script}"
    else:
        dominant_language = "unknown"

    logger.info(
        "Profiled PDF sha256=%s pages=%d type=%s route='%s' script=%s lang=%s",
        sha256[:12],
        len(pages),
        document_type,
        recommended_route,
        dominant_script,
        dominant_language,
    )

    return DocumentProfile(
        sha256=sha256,
        file_size_bytes=file_size,
        page_count=len(pages),
        is_encrypted=is_encrypted,
        document_type=document_type,
        recommended_route=recommended_route,
        dominant_script=dominant_script,
        dominant_language=dominant_language,
        pages=pages,
    )

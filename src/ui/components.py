"""Reusable editorial HTML components, theme-locked tables, and Altair styling."""

import html
from typing import List, Optional, Sequence, Tuple

import altair as alt
import pandas as pd
import streamlit as st

from src.ui.theme import get_palette


def render_masthead(eyebrow: str, title: str, subtitle: str) -> None:
    eyebrow_html = (
        f'<div class="ci-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    )
    markup = (
        f'{eyebrow_html}'
        f'<h1 class="ci-title">{html.escape(title)}</h1>'
        f'<p class="ci-subtitle">{html.escape(subtitle)}</p>'
        f'<hr class="ci-rule-strong" />'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_section_head(title: str) -> None:
    st.markdown(
        f'<div class="ci-section-head">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )


def render_panel_label(label: str) -> None:
    st.markdown(
        f'<div class="ci-panel-label">{html.escape(label)}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: Sequence[Tuple[str, str, Optional[str]]]) -> None:
    """Render a flat hairline-divided KPI strip with zero leading indentation."""
    cells: List[str] = []
    for label, value, sub in items:
        sub_html = f'<div class="ci-kpi-sub">{html.escape(sub)}</div>' if sub else ""
        cells.append(
            f'<div class="ci-kpi-cell">'
            f'<div class="ci-kpi-label">{html.escape(label)}</div>'
            f'<div class="ci-kpi-value">{html.escape(str(value))}</div>'
            f'{sub_html}'
            f'</div>'
        )
    st.markdown(f'<div class="ci-kpi-row">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_data_table(df: pd.DataFrame, max_height: Optional[int] = None) -> None:
    """
    Render a flat, theme-locked archival HTML table that obeys CSS variables
    identically in both Light and Dark modes (avoiding canvas theme mismatches).
    """
    if df is None or df.empty:
        return
    headers = "".join(
        f"<th>{html.escape(str(col))}</th>" for col in df.columns
    )
    body_rows: List[str] = []
    for row in df.itertuples(index=False, name=None):
        tds = "".join(
            f"<td>{html.escape('—' if val is None or (isinstance(val, float) and pd.isna(val)) else str(val))}</td>"
            for val in row
        )
        body_rows.append(f"<tr>{tds}</tr>")
    style_attr = f' style="max-height:{int(max_height)}px;"' if max_height else ""
    markup = (
        f'<div class="ci-table-wrap"{style_attr}>'
        f'<table class="ci-table">'
        f'<thead><tr>{headers}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        f'</table>'
        f'</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_memo_finding(
    number: int,
    title: str,
    body: str,
    severity: Optional[str] = None,
    quote: Optional[str] = None,
    citation: Optional[str] = None,
    mitigation: Optional[str] = None,
    status: Optional[str] = None,
) -> None:
    """Render a numbered legal-memorandum finding with zero leading indentation."""
    sev_text = (severity or "UNRATED").upper()
    sev_cls = "ci-memo-meta-accent" if sev_text in ("HIGH", "CRITICAL", "NON-COMPLIANT") else ""
    meta_parts = [f'<span class="{sev_cls}">SEVERITY: {html.escape(sev_text)}</span>']
    if status:
        meta_parts.append(f"<span>{html.escape(status.upper())}</span>")
    meta_html = " &middot; ".join(meta_parts)

    quote_html = (
        f'<div class="ci-memo-quote">&ldquo;{html.escape(quote.strip()[:600])}&rdquo;</div>'
        if quote and quote.strip()
        else ""
    )
    mit_html = (
        f'<div class="ci-memo-body" style="margin-top:0.35rem;">'
        f'<strong>Mitigation:</strong> {html.escape(mitigation)}</div>'
        if mitigation
        else ""
    )
    cite_html = (
        f'<div class="ci-memo-cite">{html.escape(citation)}</div>' if citation else ""
    )

    markup = (
        f'<div class="ci-memo-item">'
        f'<div class="ci-memo-head">'
        f'<div class="ci-memo-num">{number:02d}</div>'
        f'<div class="ci-memo-title">{html.escape(title)}</div>'
        f'<div class="ci-memo-meta">{meta_html}</div>'
        f'</div>'
        f'<div class="ci-memo-body">{html.escape(body)}</div>'
        f'{quote_html}{mit_html}{cite_html}'
        f'</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def style_altair_chart(chart: alt.Chart, theme: str, height: int = 240) -> alt.Chart:
    """Apply consistent typography, flat hairline grid, and color tokens to an Altair chart."""
    p = get_palette(theme)
    return (
        chart.properties(height=height, background=p["bg"])
        .configure_view(stroke=p["border"], strokeWidth=1, fill=p["surface"])
        .configure_axis(
            domainColor=p["border_strong"],
            gridColor=p["border"],
            gridDash=[2, 3],
            tickColor=p["border_strong"],
            labelColor=p["muted"],
            titleColor=p["ink"],
            labelFont="IBM Plex Mono, monospace",
            titleFont="IBM Plex Mono, monospace",
            labelFontSize=10,
            titleFontSize=10,
        )
        .configure_legend(
            labelColor=p["ink"],
            titleColor=p["muted"],
            labelFont="IBM Plex Mono, monospace",
            titleFont="IBM Plex Mono, monospace",
            labelFontSize=10,
        )
        .configure_title(
            color=p["ink"],
            font="Instrument Serif, Georgia, serif",
            fontSize=16,
            fontWeight="normal",
            anchor="start",
        )
    )

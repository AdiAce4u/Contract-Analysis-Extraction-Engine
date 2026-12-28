"""Centralized CSS design system with complete Light (Warm Ivory) and Dark (Graphite) parity."""

from typing import Dict

PALETTES: Dict[str, Dict[str, str]] = {
    "light": {
        "bg": "#F1EFE8",          # Warm Ivory
        "surface": "#E8E4DA",     # Subtle paper surface
        "stone": "#D9D5CA",       # Stone (secondary surface)
        "border": "#C7C2B6",      # Thin archival hairline
        "border_strong": "#A9A497",
        "ink": "#242522",         # Ink Black (primary text)
        "muted": "#6E7063",       # Muted Olive Grey (legible on Ivory)
        "accent": "#873F3A",      # Deep Burgundy
        "accent_soft": "rgba(135, 63, 58, 0.11)",
        "accent_text": "#F1EFE8",
        "chart_secondary": "#5E6056",
        "chart_tertiary": "#A5A196",
        "chart_quaternary": "#3C3D38",
        "color_scheme": "light",
    },
    "dark": {
        "bg": "#191A19",          # Graphite
        "surface": "#20211F",     # Elevated graphite
        "stone": "#242522",       # Charcoal (secondary surface)
        "border": "#363833",      # Thin hairline
        "border_strong": "#50524B",
        "ink": "#D0CCC2",         # Crisp warm grey on Graphite
        "muted": "#929487",       # Readable muted grey
        "accent": "#C59B57",      # Antique Amber
        "accent_soft": "rgba(197, 155, 87, 0.16)",
        "accent_text": "#191A19",
        "chart_secondary": "#8E8A80",
        "chart_tertiary": "#5B5D56",
        "chart_quaternary": "#E2DAC7",
        "color_scheme": "dark",
    },
}


def get_palette(theme: str) -> Dict[str, str]:
    return PALETTES["dark"] if theme == "dark" else PALETTES["light"]


def build_theme_css(theme: str) -> str:
    """Generate exhaustive CSS tokens and overrides guaranteeing Light/Dark widget parity."""
    p = get_palette(theme)
    return f"""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap');

:root {{
    color-scheme: {p["color_scheme"]} !important;
    --ci-bg: {p["bg"]};
    --ci-surface: {p["surface"]};
    --ci-stone: {p["stone"]};
    --ci-border: {p["border"]};
    --ci-border-strong: {p["border_strong"]};
    --ci-ink: {p["ink"]};
    --ci-muted: {p["muted"]};
    --ci-accent: {p["accent"]};
    --ci-accent-soft: {p["accent_soft"]};
    --ci-accent-text: {p["accent_text"]};
    --ci-serif: 'Instrument Serif', Georgia, 'Times New Roman', serif;
    --ci-sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    --ci-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, monospace;

    /* Scrollbars */
    scrollbar-color: {p["border_strong"]} {p["bg"]};
}}

/* Global canvas & scrollbar */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stAppViewBlockContainer"], [data-testid="stVerticalBlock"] {{
    color: var(--ci-ink);
}}
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
    background-color: var(--ci-bg) !important;
    color: var(--ci-ink) !important;
    font-family: var(--ci-sans) !important;
}}
::-webkit-scrollbar {{
    width: 8px;
    height: 8px;
}}
::-webkit-scrollbar-track {{
    background: var(--ci-bg);
}}
::-webkit-scrollbar-thumb {{
    background: var(--ci-border-strong);
}}

/* Top header bar & sidebar collapse/expand buttons (>> and <<) */
header[data-testid="stHeader"],
div[data-testid="stToolbar"],
div[data-testid="stDecoration"] {{
    background-color: var(--ci-bg) !important;
    color: var(--ci-ink) !important;
}}
header[data-testid="stHeader"] {{
    border-bottom: 1px solid var(--ci-border) !important;
    height: 3.1rem !important;
}}
header[data-testid="stHeader"] button,
button[data-testid="stSidebarCollapseButton"],
button[data-testid="stExpandSidebarButton"],
div[data-testid="collapsedControl"] button,
div[data-testid="stSidebarHeader"] button {{
    background-color: var(--ci-surface) !important;
    color: var(--ci-ink) !important;
    border: 1px solid var(--ci-border-strong) !important;
    border-radius: 2px !important;
    opacity: 1 !important;
    visibility: visible !important;
    box-shadow: none !important;
}}
header[data-testid="stHeader"] button:hover,
button[data-testid="stSidebarCollapseButton"]:hover,
button[data-testid="stExpandSidebarButton"]:hover,
div[data-testid="collapsedControl"] button:hover,
div[data-testid="stSidebarHeader"] button:hover {{
    border-color: var(--ci-accent) !important;
    background-color: var(--ci-accent-soft) !important;
}}
header[data-testid="stHeader"] button svg,
header[data-testid="stHeader"] button span,
button[data-testid="stSidebarCollapseButton"] svg,
button[data-testid="stExpandSidebarButton"] svg,
div[data-testid="collapsedControl"] button svg,
div[data-testid="stSidebarHeader"] button svg {{
    fill: var(--ci-ink) !important;
    color: var(--ci-ink) !important;
    stroke: var(--ci-ink) !important;
}}

/* Generous top clearance so content never overlaps the header */
.block-container,
[data-testid="stMainBlockContainer"] {{
    padding-top: 4.1rem !important;
    padding-bottom: 3rem !important;
    padding-left: 2.25rem !important;
    padding-right: 2.25rem !important;
    max-width: 1480px !important;
}}

/* Sidebar */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
    background-color: var(--ci-stone) !important;
    color: var(--ci-ink) !important;
}}
section[data-testid="stSidebar"] {{
    border-right: 1px solid var(--ci-border) !important;
}}
section[data-testid="stSidebar"] * {{
    color: var(--ci-ink);
}}
section[data-testid="stSidebar"] hr {{
    border-color: var(--ci-border-strong) !important;
    margin: 0.85rem 0 !important;
}}

/* Typography */
h1, h2, h3 {{
    font-family: var(--ci-serif) !important;
    font-weight: 400 !important;
    color: var(--ci-ink) !important;
    letter-spacing: -0.01em !important;
}}
p, label, li, span {{
    font-family: var(--ci-sans);
    color: inherit;
}}
code, pre, .ci-mono {{
    font-family: var(--ci-mono) !important;
}}
:not(pre) > code {{
    background-color: var(--ci-surface) !important;
    color: var(--ci-ink) !important;
    border: 1px solid var(--ci-border) !important;
    border-radius: 2px !important;
    padding: 0.08rem 0.32rem !important;
    font-size: 0.82em !important;
}}
pre {{
    background-color: var(--ci-surface) !important;
    color: var(--ci-ink) !important;
    border: 1px solid var(--ci-border) !important;
    border-radius: 2px !important;
}}

/* Editorial Masthead & section headers */
.ci-eyebrow {{
    font-family: var(--ci-mono);
    font-size: 0.7rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--ci-muted);
    margin: 0 0 0.3rem 0;
    line-height: 1.4;
}}
.ci-title {{
    font-family: var(--ci-serif);
    font-size: 2.65rem;
    font-weight: 400;
    line-height: 1.06;
    color: var(--ci-ink);
    margin: 0 0 0.45rem 0;
    letter-spacing: -0.015em;
}}
.ci-subtitle {{
    font-family: var(--ci-sans);
    font-size: 0.94rem;
    color: var(--ci-muted);
    margin: 0 0 1.1rem 0;
    max-width: 74ch;
    line-height: 1.5;
}}
.ci-rule {{
    border: 0;
    border-top: 1px solid var(--ci-border);
    margin: 0.9rem 0 1.15rem 0;
}}
.ci-rule-strong {{
    border: 0;
    border-top: 1px solid var(--ci-ink);
    margin: 0.45rem 0 1.25rem 0;
}}
.ci-section-head {{
    font-family: var(--ci-serif);
    font-size: 1.5rem;
    font-weight: 400;
    color: var(--ci-ink);
    border-bottom: 1px solid var(--ci-border);
    padding-bottom: 0.32rem;
    margin: 1.2rem 0 0.85rem 0;
}}
.ci-panel-label {{
    font-family: var(--ci-mono);
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--ci-muted);
    border-bottom: 1px solid var(--ci-border);
    padding-bottom: 0.35rem;
    margin-bottom: 0.75rem;
}}

/* Sidebar brand */
.ci-brand-name {{
    font-family: var(--ci-serif);
    font-size: 1.65rem;
    line-height: 1.1;
    color: var(--ci-ink);
    margin: 0.15rem 0 0.2rem 0;
}}
.ci-brand-sub {{
    font-family: var(--ci-mono);
    font-size: 0.66rem;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--ci-muted);
    margin: 0 0 0.5rem 0;
}}

/* Hairline KPI strip */
.ci-kpi-row {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    border-top: 1px solid var(--ci-border);
    border-bottom: 1px solid var(--ci-border);
    margin: 0.65rem 0 1.4rem 0;
}}
.ci-kpi-cell {{
    padding: 0.85rem 1rem 0.8rem 0;
    margin-right: 1rem;
    border-right: 1px solid var(--ci-border);
}}
.ci-kpi-cell:last-child {{
    border-right: none;
    margin-right: 0;
}}
.ci-kpi-label {{
    font-family: var(--ci-mono);
    font-size: 0.66rem;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: var(--ci-muted);
    margin-bottom: 0.3rem;
}}
.ci-kpi-value {{
    font-family: var(--ci-mono);
    font-size: 1.35rem;
    font-weight: 500;
    color: var(--ci-ink);
    line-height: 1.15;
}}
.ci-kpi-sub {{
    font-family: var(--ci-sans);
    font-size: 0.74rem;
    color: var(--ci-muted);
    margin-top: 0.2rem;
}}

/* Theme-locked archival HTML tables */
.ci-table-wrap {{
    width: 100%;
    overflow-x: auto;
    overflow-y: auto;
    border: 1px solid var(--ci-border);
    background-color: var(--ci-bg);
    margin-bottom: 0.85rem;
}}
table.ci-table {{
    border-collapse: collapse;
    width: 100%;
    background-color: var(--ci-bg);
    color: var(--ci-ink);
    font-family: var(--ci-sans);
    font-size: 0.82rem;
}}
table.ci-table thead th {{
    position: sticky;
    top: 0;
    z-index: 1;
    background-color: var(--ci-stone);
    color: var(--ci-ink);
    border-bottom: 1px solid var(--ci-border-strong);
    font-family: var(--ci-mono);
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    text-align: left;
    padding: 0.5rem 0.65rem;
    white-space: nowrap;
}}
table.ci-table tbody td {{
    background-color: var(--ci-bg);
    color: var(--ci-ink);
    border-bottom: 1px solid var(--ci-border);
    padding: 0.44rem 0.65rem;
    vertical-align: top;
    line-height: 1.42;
}}
table.ci-table tbody tr:hover td {{
    background-color: var(--ci-accent-soft);
}}
table.ci-table tbody tr:last-child td {{
    border-bottom: none;
}}

/* Legal memorandum findings */
.ci-memo-item {{
    padding: 1rem 0;
    border-bottom: 1px solid var(--ci-border);
}}
.ci-memo-head {{
    display: flex;
    align-items: baseline;
    gap: 0.85rem;
    margin-bottom: 0.35rem;
}}
.ci-memo-num {{
    font-family: var(--ci-mono);
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--ci-accent);
    min-width: 2rem;
}}
.ci-memo-title {{
    font-family: var(--ci-serif);
    font-size: 1.25rem;
    color: var(--ci-ink);
    flex: 1;
}}
.ci-memo-meta {{
    font-family: var(--ci-mono);
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--ci-muted);
}}
.ci-memo-meta-accent {{
    color: var(--ci-accent);
    font-weight: 500;
}}
.ci-memo-body {{
    margin-left: 2.85rem;
    font-family: var(--ci-sans);
    font-size: 0.9rem;
    line-height: 1.55;
    color: var(--ci-ink);
}}
.ci-memo-quote {{
    margin: 0.55rem 0 0.4rem 2.85rem;
    padding: 0.5rem 0.85rem;
    border-left: 2px solid var(--ci-accent);
    background-color: var(--ci-surface);
    font-family: var(--ci-mono);
    font-size: 0.78rem;
    line-height: 1.5;
    color: var(--ci-ink);
}}
.ci-memo-cite {{
    margin-left: 2.85rem;
    font-family: var(--ci-mono);
    font-size: 0.72rem;
    color: var(--ci-muted);
}}

/* Buttons, Download buttons, Popover icon triggers — full light & dark lock */
.stButton > button,
.stDownloadButton > button,
div[data-testid="stPopover"] > button,
button[data-testid="stBaseButton-secondary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="baseButton-secondary"],
button[data-testid="baseButton-primary"] {{
    background-color: var(--ci-surface) !important;
    color: var(--ci-ink) !important;
    border: 1px solid var(--ci-border-strong) !important;
    border-radius: 2px !important;
    font-family: var(--ci-mono) !important;
    font-size: 0.73rem !important;
    letter-spacing: 0.07em !important;
    text-transform: uppercase !important;
    box-shadow: none !important;
    padding: 0.4rem 0.78rem !important;
}}
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="baseButton-primary"] {{
    background-color: var(--ci-ink) !important;
    color: var(--ci-bg) !important;
    border-color: var(--ci-ink) !important;
}}
.stButton > button[kind="primary"] *,
button[data-testid="stBaseButton-primary"] *,
button[data-testid="baseButton-primary"] * {{
    color: var(--ci-bg) !important;
    fill: var(--ci-bg) !important;
}}
.stButton > button *,
.stDownloadButton > button *,
div[data-testid="stPopover"] > button * {{
    color: var(--ci-ink) !important;
    fill: var(--ci-ink) !important;
}}
.stButton > button:hover,
.stDownloadButton > button:hover,
div[data-testid="stPopover"] > button:hover {{
    background-color: var(--ci-accent) !important;
    border-color: var(--ci-accent) !important;
    color: var(--ci-accent-text) !important;
}}
.stButton > button:hover *,
.stDownloadButton > button:hover *,
div[data-testid="stPopover"] > button:hover * {{
    color: var(--ci-accent-text) !important;
    fill: var(--ci-accent-text) !important;
}}
.stButton > button:disabled,
button[disabled] {{
    background-color: var(--ci-stone) !important;
    color: var(--ci-muted) !important;
    border-color: var(--ci-border) !important;
    opacity: 0.65 !important;
}}
.stButton > button:disabled *,
button[disabled] * {{
    color: var(--ci-muted) !important;
    fill: var(--ci-muted) !important;
}}

/* Hide only a second trailing chevron icon on the icon-only Settings popover button */
div[data-testid="stPopover"] > button svg[data-testid="stPopoverIcon"] {{
    display: none !important;
}}
div[data-testid="stPopover"] > button [data-testid="stIconMaterial"] ~ [data-testid="stIconMaterial"] {{
    display: none !important;
}}

/* Popover panel, BaseWeb dropdowns, menus, listboxes (mounted on body!) */
div[data-testid="stPopoverBody"],
div[data-testid="stPopoverBody"] > div,
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="menu"],
div[data-baseweb="menu"] > div,
ul[role="listbox"],
ul[role="menu"],
div[data-baseweb="tooltip"],
div[data-baseweb="tooltip"] > div,
div[data-testid="stTooltipContent"] {{
    background-color: var(--ci-stone) !important;
    color: var(--ci-ink) !important;
    border: 1px solid var(--ci-border-strong) !important;
    border-radius: 2px !important;
    box-shadow: none !important;
}}
div[data-testid="stPopoverBody"] p,
div[data-testid="stPopoverBody"] label,
div[data-testid="stPopoverBody"] span,
div[data-testid="stTooltipContent"] * {{
    color: var(--ci-ink) !important;
}}
li[role="option"],
div[role="option"],
li[role="menuitem"] {{
    background-color: var(--ci-stone) !important;
    color: var(--ci-ink) !important;
    font-family: var(--ci-sans) !important;
    font-size: 0.86rem !important;
}}
li[role="option"]:hover,
li[role="option"][aria-selected="true"],
div[role="option"]:hover,
div[role="option"][aria-selected="true"],
li[role="menuitem"]:hover {{
    background-color: var(--ci-accent-soft) !important;
    color: var(--ci-ink) !important;
}}

/* Inputs, selects, text areas, placeholders — override browser & BaseWeb defaults */
input,
textarea,
div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea,
div[data-testid="stNumberInput"] input,
div[data-baseweb="input"],
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"],
div[data-baseweb="textarea"] > div,
div[data-baseweb="base-input"],
div[data-baseweb="base-input"] > input,
div[data-baseweb="base-input"] > textarea,
div[data-baseweb="select"],
div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div > div {{
    background-color: var(--ci-surface) !important;
    color: var(--ci-ink) !important;
    -webkit-text-fill-color: var(--ci-ink) !important;
    border-color: var(--ci-border-strong) !important;
    border-radius: 2px !important;
    font-family: var(--ci-sans) !important;
    box-shadow: none !important;
    caret-color: var(--ci-accent) !important;
}}
div[data-baseweb="select"] span,
div[data-baseweb="select"] input,
div[data-baseweb="select"] svg {{
    color: var(--ci-ink) !important;
    -webkit-text-fill-color: var(--ci-ink) !important;
    fill: var(--ci-ink) !important;
}}
input::placeholder,
textarea::placeholder,
input::-webkit-input-placeholder,
textarea::-webkit-input-placeholder {{
    color: var(--ci-muted) !important;
    -webkit-text-fill-color: var(--ci-muted) !important;
    opacity: 1 !important;
}}

/* Number input stepper buttons (- / +) */
div[data-testid="stNumberInput"] button,
div[data-testid="stNumberInputContainer"] button,
div[data-testid="stNumberInput"] button[data-testid] {{
    background-color: var(--ci-stone) !important;
    color: var(--ci-ink) !important;
    border: none !important;
    border-left: 1px solid var(--ci-border-strong) !important;
    border-radius: 0px !important;
    box-shadow: none !important;
}}
div[data-testid="stNumberInput"] button:hover,
div[data-testid="stNumberInputContainer"] button:hover {{
    background-color: var(--ci-accent-soft) !important;
}}
div[data-testid="stNumberInput"] button svg,
div[data-testid="stNumberInputContainer"] button svg {{
    fill: var(--ci-ink) !important;
    color: var(--ci-ink) !important;
}}

/* File uploader — lock EVERY sub-element for both Light and Dark */
div[data-testid="stFileUploader"],
div[data-testid="stFileUploader"] > div {{
    background-color: transparent !important;
}}
div[data-testid="stFileUploader"] label,
div[data-testid="stFileUploader"] label p,
div[data-testid="stFileUploaderDropzoneInstructions"],
div[data-testid="stFileUploaderDropzoneInstructions"] span,
div[data-testid="stFileUploaderDropzoneInstructions"] div {{
    color: var(--ci-ink) !important;
}}
div[data-testid="stFileUploaderDropzoneInstructions"] small,
div[data-testid="stFileUploader"] section small {{
    color: var(--ci-muted) !important;
}}
div[data-testid="stFileUploaderDropzone"],
div[data-testid="stFileUploader"] section {{
    background-color: var(--ci-surface) !important;
    border: 1px dashed var(--ci-border-strong) !important;
    border-radius: 2px !important;
    color: var(--ci-ink) !important;
}}
div[data-testid="stFileUploader"] button,
div[data-testid="stFileUploaderDropzone"] button,
div[data-testid="stFileUploaderFile"] button {{
    background-color: var(--ci-stone) !important;
    color: var(--ci-ink) !important;
    border: 1px solid var(--ci-border-strong) !important;
    border-radius: 2px !important;
    font-family: var(--ci-mono) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    box-shadow: none !important;
}}
div[data-testid="stFileUploader"] button *,
div[data-testid="stFileUploaderDropzone"] button * {{
    color: var(--ci-ink) !important;
    fill: var(--ci-ink) !important;
}}
div[data-testid="stFileUploader"] button:hover,
div[data-testid="stFileUploaderDropzone"] button:hover {{
    background-color: var(--ci-accent) !important;
    border-color: var(--ci-accent) !important;
    color: var(--ci-accent-text) !important;
}}
div[data-testid="stFileUploader"] button:hover *,
div[data-testid="stFileUploaderDropzone"] button:hover * {{
    color: var(--ci-accent-text) !important;
    fill: var(--ci-accent-text) !important;
}}
div[data-testid="stFileUploaderDropzone"] svg,
div[data-testid="stFileUploaderFile"] svg {{
    fill: var(--ci-ink) !important;
    color: var(--ci-ink) !important;
}}
div[data-testid="stFileUploaderFile"],
div[data-testid="stFileUploaderFile"] > div {{
    background-color: var(--ci-surface) !important;
    color: var(--ci-ink) !important;
    border-color: var(--ci-border) !important;
}}
div[data-testid="stFileUploaderFileName"],
div[data-testid="stFileUploaderFile"] small {{
    color: var(--ci-ink) !important;
}}

/* Expander — lock header, open state, hover state, and body */
div[data-testid="stExpander"],
div[data-testid="stExpander"] details,
div[data-testid="stExpanderDetails"] {{
    border: 1px solid var(--ci-border) !important;
    border-radius: 2px !important;
    background-color: var(--ci-bg) !important;
    color: var(--ci-ink) !important;
    box-shadow: none !important;
}}
section[data-testid="stSidebar"] div[data-testid="stExpanderDetails"] {{
    background-color: var(--ci-stone) !important;
}}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary:hover,
div[data-testid="stExpander"] details[open] > summary {{
    background-color: var(--ci-surface) !important;
    color: var(--ci-ink) !important;
    border-bottom: 1px solid var(--ci-border) !important;
    font-family: var(--ci-mono) !important;
    font-size: 0.74rem !important;
}}
div[data-testid="stExpander"] summary *,
div[data-testid="stExpander"] summary svg {{
    color: var(--ci-ink) !important;
    fill: var(--ci-ink) !important;
}}

/* Checkboxes */
div[data-testid="stCheckbox"] label span,
div[data-testid="stCheckbox"] label p {{
    color: var(--ci-ink) !important;
}}
div[data-testid="stCheckbox"] span[data-baseweb="checkbox"] {{
    background-color: var(--ci-surface) !important;
    border-color: var(--ci-border-strong) !important;
}}
div[data-testid="stCheckbox"] input:checked + span,
div[data-testid="stCheckbox"] label:has(input:checked) span[data-baseweb="checkbox"] {{
    background-color: var(--ci-accent) !important;
    border-color: var(--ci-accent) !important;
}}

/* Labels, captions, tooltips */
div[data-testid="stWidgetLabel"] label,
div[data-testid="stWidgetLabel"] p {{
    color: var(--ci-ink) !important;
}}
div[data-testid="stCaptionContainer"],
div[data-testid="stCaptionContainer"] p {{
    color: var(--ci-muted) !important;
}}
div[data-testid="stTooltipIcon"] svg,
div[data-testid="stTooltipHoverTarget"] svg {{
    color: var(--ci-muted) !important;
    fill: var(--ci-muted) !important;
    stroke: var(--ci-muted) !important;
    opacity: 0.9 !important;
}}

/* Radio circles & sidebar nav */
div[role="radiogroup"] label,
div[role="radiogroup"] label p {{
    color: var(--ci-ink) !important;
}}
div[role="radiogroup"] label > div:first-child {{
    background-color: var(--ci-bg) !important;
    border: 1.5px solid var(--ci-border-strong) !important;
}}
div[role="radiogroup"] label:has(input:checked) > div:first-child {{
    background-color: var(--ci-accent) !important;
    border-color: var(--ci-accent) !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    padding: 0.38rem 0.55rem !important;
    border-left: 2px solid transparent !important;
    border-radius: 0px !important;
    margin-bottom: 0.1rem !important;
    font-family: var(--ci-sans) !important;
    font-size: 0.87rem !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    border-left: 2px solid var(--ci-accent) !important;
    background-color: var(--ci-accent-soft) !important;
    color: var(--ci-ink) !important;
    font-weight: 500 !important;
}}

/* JSON viewer (Raw JSON expanders) */
div[data-testid="stJson"],
div[data-testid="stJson"] * {{
    background-color: var(--ci-surface) !important;
    color: var(--ci-ink) !important;
}}

/* Alerts */
div[data-testid="stAlert"] {{
    border-radius: 0px !important;
    border: 1px solid var(--ci-border) !important;
    border-left: 3px solid var(--ci-accent) !important;
    background-color: var(--ci-surface) !important;
    color: var(--ci-ink) !important;
    box-shadow: none !important;
}}
div[data-testid="stAlert"] p {{
    color: var(--ci-ink) !important;
    font-size: 0.86rem !important;
}}

/* Progress bar */
div[data-testid="stProgress"] > div > div {{
    background-color: var(--ci-stone) !important;
    border-radius: 0px !important;
}}
div[data-testid="stProgress"] > div > div > div {{
    background-color: var(--ci-accent) !important;
    border-radius: 0px !important;
}}

/* Tabs */
button[data-baseweb="tab"] {{
    font-family: var(--ci-mono) !important;
    font-size: 0.73rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: var(--ci-muted) !important;
    background-color: transparent !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: var(--ci-ink) !important;
    border-bottom-color: var(--ci-accent) !important;
}}

/* Multiselect chips */
span[data-baseweb="tag"] {{
    background-color: var(--ci-stone) !important;
    color: var(--ci-ink) !important;
    border: 1px solid var(--ci-border-strong) !important;
    border-radius: 2px !important;
}}
span[data-baseweb="tag"] svg {{
    fill: var(--ci-ink) !important;
}}

/* Studio & Topbar utility classes */
.ci-studio-meta {{
    font-family: var(--ci-mono);
    font-size: 0.72rem;
    color: var(--ci-muted);
    padding: 0.45rem 0;
    border-top: 1px solid var(--ci-border);
    border-bottom: 1px solid var(--ci-border);
    margin-bottom: 0.85rem;
}}
.ci-viewer-frame {{
    border: 1px solid var(--ci-border);
    background-color: var(--ci-stone);
    padding: 0.4rem;
}}
.ci-topbar-spacer {{
    font-family: var(--ci-mono);
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--ci-muted);
    padding-top: 0.55rem;
}}
</style>"""

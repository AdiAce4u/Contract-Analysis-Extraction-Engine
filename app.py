"""Contract Intelligence — Institutional Document Research Workstation."""

from collections import Counter
import datetime
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import streamlit as st

from src import config
from src.ingestion.parser import extract_pages
from src.ingestion.profiler import DocumentProfile, compute_sha256, profile_pdf
from src.llm.client import AuthError
from src.models import ComparisonPipelineResult, PipelineResult
from src.pipeline.analysis import run_analysis_pipeline
from src.pipeline.comparison import run_comparison_pipeline
from src.review_store import ReviewStore
from src.ui.components import (
    render_data_table,
    render_kpi_strip,
    render_masthead,
    render_memo_finding,
    render_panel_label,
    render_section_head,
    style_altair_chart,
)
from src.ui.pdf_viewer import (
    find_query_pages,
    render_page_thumbnails,
    render_pdf_page_with_highlight_status,
)
from src.ui.theme import build_theme_css, get_palette

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

logger = logging.getLogger(__name__)

# --- Page Configuration ---
st.set_page_config(
    page_title="Contract Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_SECTIONS = [
    "Overview",
    "Document Register",
    "Extraction Studio",
    "Risk Analysis",
    "Structured Data",
    "Comparison",
    "Pipeline Inspector",
    "Analytics",
]

PROVIDER_LABELS = {
    "Gemini": config.PROVIDER_GEMINI,
    "Groq": config.PROVIDER_GROQ,
}

CORPUS_PDF_ROOT = Path(__file__).resolve().parent / "data" / "CUAD_v1" / "full_contract_pdf"


# --- Session State Initialization ---
def _init_state() -> None:
    st.session_state.setdefault("ui_theme", "light")
    st.session_state.setdefault("ui_nav", "Overview")
    st.session_state.setdefault("selected_provider_label", "Gemini")
    st.session_state.setdefault("enable_reduce", config.ENABLE_LLM_REDUCE)
    st.session_state.setdefault("enable_validation", config.ENABLE_FINDING_VALIDATION)
    st.session_state.setdefault("pdf_profile_cache", {})
    st.session_state.setdefault("doc_store", {})
    st.session_state.setdefault("analysis_results", {})
    st.session_state.setdefault("comparison_results", {})
    st.session_state.setdefault("active_doc_sha", None)
    st.session_state.setdefault("activity_log", [])
    st.session_state.setdefault("studio_page", 1)
    st.session_state.setdefault("studio_highlight", "")
    st.session_state.setdefault("studio_last_sha", None)


_init_state()

active_theme: str = st.session_state["ui_theme"]
palette = get_palette(active_theme)
st.markdown(build_theme_css(active_theme), unsafe_allow_html=True)


# --- Helpers ---
def _log_activity(event: str, detail: str) -> None:
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S UTC")
    st.session_state["activity_log"].insert(
        0, {"Timestamp": ts, "Event": event, "Detail": detail}
    )
    st.session_state["activity_log"] = st.session_state["activity_log"][:40]


def _get_cached_profile(file_bytes: bytes) -> DocumentProfile:
    cache = st.session_state["pdf_profile_cache"]
    digest = compute_sha256(file_bytes)
    if digest not in cache:
        cache[digest] = profile_pdf(file_bytes)
    return cache[digest]


def _register_document(name: str, file_bytes: bytes, source: str = "upload") -> str:
    digest = compute_sha256(file_bytes)
    if digest not in st.session_state["doc_store"]:
        st.session_state["doc_store"][digest] = {
            "name": name,
            "bytes": file_bytes,
            "source": source,
            "size_bytes": len(file_bytes),
            "added_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
        _log_activity("REGISTERED", f"{name} ({digest[:12]}) via {source}")
    return digest


def _navigate_to(section: str) -> None:
    """Safely switch the active page and sync the sidebar radio on next rerun."""
    st.session_state["pending_nav"] = section
    st.rerun()


def _set_active_document(digest: str, reset_viewer: bool = True) -> None:
    st.session_state["active_doc_sha"] = digest
    if reset_viewer or st.session_state.get("studio_last_sha") != digest:
        st.session_state["studio_page"] = 1
        st.session_state["studio_highlight"] = ""
        st.session_state["studio_last_sha"] = digest


def _jump_to_evidence(page: Optional[int], quote: Optional[str]) -> None:
    if page is not None and page >= 1:
        st.session_state["studio_page"] = int(page)
    st.session_state["studio_highlight"] = (quote or "").strip()


@st.cache_data(show_spinner=False)
def _scan_local_corpus() -> List[Dict[str, Any]]:
    """Index local CUAD_v1 PDFs (case-insensitive .pdf/.PDF)."""
    if not CORPUS_PDF_ROOT.is_dir():
        return []
    entries: List[Dict[str, Any]] = []
    for path in sorted(CORPUS_PDF_ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".pdf":
            continue
        rel = path.relative_to(CORPUS_PDF_ROOT)
        parts = rel.parts
        corpus_part = parts[0] if len(parts) >= 2 else "Root"
        category = parts[1] if len(parts) >= 3 else "Uncategorized"
        entries.append(
            {
                "filename": path.name,
                "part": corpus_part,
                "category": category.replace("_", " "),
                "size_kb": round(path.stat().st_size / 1024, 1),
                "path": str(path),
            }
        )
    return entries


def _get_cache_stats() -> Tuple[int, int]:
    db_path = Path(config.CACHE_DIR) / "pipeline_cache.sqlite3"
    if not db_path.is_file():
        return 0, 0
    try:
        with sqlite3.connect(str(db_path), timeout=5.0) as conn:
            row = conn.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
            count = int(row[0]) if row else 0
        return count, int(db_path.stat().st_size // 1024)
    except Exception:
        return 0, 0


def _get_review_store() -> ReviewStore:
    store = st.session_state.get("review_store_instance")
    if store is None:
        store = ReviewStore()
        st.session_state["review_store_instance"] = store
    return store


def _build_field_review_rows(
    sha: str,
    result: PipelineResult,
    decisions: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for fid, fr in result.field_results.items():
        dec = decisions.get(fid)
        human_decision = dec["decision"] if dec else None
        corrected_val = dec.get("corrected_value") if dec else None
        note = dec.get("reviewer_note") if dec else None
        final_value = corrected_val if (human_decision == "corrected" and corrected_val is not None) else (fr.value or "")
        rows.append(
            {
                "Field": fid,
                "Final Value": final_value or "—",
                "Original Value": fr.value or "—",
                "Confidence Band": fr.confidence_band,
                "Review Flag": fr.review_status,
                "Human Decision": human_decision or "—",
                "Reviewer Note": note or "—",
                "Status": fr.status,
                "Reasons": ", ".join(fr.review_reasons) if fr.review_reasons else "—",
                "Page": fr.page if fr.page is not None else "—",
                "Match": fr.quote_match_method or "—",
                "Offsets": (
                    f"{fr.quote_char_start}-{fr.quote_char_end}"
                    if fr.quote_char_start is not None
                    else "—"
                ),
                "Spans": len(fr.spans) if fr.spans else (1 if fr.status in ("found", "conflict") else 0),
                "Conflicts": len(fr.alternatives) if fr.status == "conflict" else 0,
                "Quote": fr.quote or "",
                "SHA-256": sha[:12],
            }
        )
    return rows


def _get_active_context() -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[DocumentProfile], Optional[PipelineResult]]:
    sha = st.session_state.get("active_doc_sha")
    if not sha or sha not in st.session_state["doc_store"]:
        return None, None, None, None
    entry = st.session_state["doc_store"][sha]
    prof = st.session_state["pdf_profile_cache"].get(sha)
    res = st.session_state["analysis_results"].get(sha)
    return sha, entry, prof, res


# --- Sidebar (Navigation Rail + Pipeline Options) ---
with st.sidebar:
    st.markdown(
        '<div class="ci-brand-sub">Archival Workbench</div>'
        '<div class="ci-brand-name">Contract Intelligence</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    if "pending_nav" in st.session_state:
        target_nav = st.session_state.pop("pending_nav")
        if target_nav in NAV_SECTIONS:
            st.session_state["nav_radio"] = target_nav
            st.session_state["ui_nav"] = target_nav
    st.session_state.setdefault("nav_radio", st.session_state["ui_nav"])
    nav_choice = st.radio(
        "Workspace",
        options=NAV_SECTIONS,
        label_visibility="collapsed",
        key="nav_radio",
    )
    st.session_state["ui_nav"] = nav_choice

    st.markdown("---")
    _cur_provider = PROVIDER_LABELS[st.session_state["selected_provider_label"]]
    _cur_pcfg = config.get_provider_config(_cur_provider)
    conc_key = f"max_conc_{_cur_provider}"
    st.session_state.setdefault(conc_key, _cur_pcfg.max_concurrency)
    with st.expander("Pipeline Options", expanded=False):
        st.caption("Single-pass 15-field extraction with deterministic code merge (no LLM reduce).")
        st.checkbox(
            "Verify quote evidence",
            key="enable_validation",
            help="Checks extracted quotations against actual document text.",
        )
        st.number_input(
            "Max concurrency",
            min_value=1,
            max_value=8,
            key=conc_key,
            help="Bounded worker count sharing the provider TPM/RPM rate limiter.",
        )


# --- Top-Right Icon Bar (Theme Toggle Icon + Settings Gear Icon) ---
top_label_col, top_theme_col, top_settings_col = st.columns([8.2, 0.48, 0.48], gap="small")
with top_label_col:
    st.markdown(
        f'<div class="ci-topbar-spacer">{st.session_state["ui_nav"]}</div>',
        unsafe_allow_html=True,
    )
with top_theme_col:
    theme_icon = ":material/dark_mode:" if active_theme == "light" else ":material/light_mode:"
    theme_help = "Switch to dark mode" if active_theme == "light" else "Switch to light mode"
    if st.button("", icon=theme_icon, help=theme_help, key="top_theme_toggle", width="stretch"):
        st.session_state["ui_theme"] = "dark" if active_theme == "light" else "light"
        st.rerun()
with top_settings_col:
    with st.popover("", icon=":material/settings:", help="Model & provider settings", width="stretch"):
        render_panel_label("Model & Provider")
        sel_label = st.radio(
            "Provider",
            options=list(PROVIDER_LABELS.keys()),
            index=list(PROVIDER_LABELS.keys()).index(st.session_state["selected_provider_label"]),
            horizontal=True,
            key="settings_provider_radio",
        )
        st.session_state["selected_provider_label"] = sel_label
        _sel_provider = PROVIDER_LABELS[sel_label]
        _sel_pcfg = config.get_provider_config(_sel_provider)

        model_key = f"model_id_{_sel_provider}"
        st.session_state.setdefault(model_key, _sel_pcfg.default_model)
        st.text_input(
            "Model ID",
            help="Defaults to the configured model ID. Override if needed.",
            key=model_key,
        )

# Active provider settings resolved strictly from session state + backend environment
selected_provider_label: str = st.session_state["selected_provider_label"]
provider: str = PROVIDER_LABELS[selected_provider_label]
pcfg = config.get_provider_config(provider)
model_id: str = st.session_state.get(f"model_id_{provider}", pcfg.default_model)
enable_reduce: bool = bool(st.session_state.get("enable_reduce", config.ENABLE_LLM_REDUCE))
enable_validation: bool = bool(st.session_state.get("enable_validation", config.ENABLE_FINDING_VALIDATION))
max_concurrency: int = int(st.session_state.get(f"max_conc_{provider}", pcfg.max_concurrency))
backend_api_key: str = config.get_api_key(provider)


# --- Shared Run Action Helper ---
def _execute_analysis(
    sha: str,
    entry: Dict[str, Any],
    profile: DocumentProfile,
) -> None:
    if not backend_api_key:
        st.error(
            f"{selected_provider_label} is currently unavailable. "
            "Verify backend configuration or choose another provider in Settings."
        )
        return

    progress_bar = st.progress(0.0)
    status_slot = st.empty()

    def _on_progress(msg: str, frac: float) -> None:
        status_slot.caption(msg)
        progress_bar.progress(max(0.0, min(1.0, frac)))

    try:
        pipe_res = run_analysis_pipeline(
            file_bytes=entry["bytes"],
            api_key=backend_api_key,
            provider=provider,
            model=model_id,
            profile=profile,
            enable_llm_reduce=enable_reduce,
            enable_validation=enable_validation,
            max_concurrency=max_concurrency,
            progress_callback=_on_progress,
        )
        st.session_state["analysis_results"][sha] = pipe_res
        _log_activity(
            pipe_res.status,
            f"{entry['name']} — {pipe_res.successful_chunks}/{pipe_res.total_chunks} chunks "
            f"({pipe_res.mode}, {provider})",
        )
        progress_bar.empty()
        status_slot.empty()
        st.rerun()
    except AuthError:
        progress_bar.empty()
        status_slot.empty()
        logger.warning("Backend authentication failed for provider=%s", provider)
        st.error(f"Authentication failed for {selected_provider_label}. Check server configuration.")
    except Exception:
        progress_bar.empty()
        status_slot.empty()
        logger.exception("Analysis pipeline failed for %s", entry["name"])
        st.error("Analysis failed. Check server logs for details.")


# --- SECTION 1: OVERVIEW ---
def _page_overview() -> None:
    corpus = _scan_local_corpus()
    cache_entries, cache_kb = _get_cache_stats()
    doc_store = st.session_state["doc_store"]
    results: Dict[str, PipelineResult] = st.session_state["analysis_results"]
    total_findings = sum(len(r.findings) for r in results.values())
    total_verified = sum(r.coverage.validated_findings for r in results.values())
    completed_runs = sum(1 for r in results.values() if r.status == "COMPLETED")

    render_masthead(
        eyebrow="Contract Research Workstation",
        title="Contract Intelligence",
        subtitle=(
            "Structure-aware ingestion, hierarchical chunking, evidence-grounded extraction, "
            "and semantic comparison with page and quotation traceability."
        ),
    )

    render_kpi_strip(
        [
            ("Session Documents", str(len(doc_store)), "Loaded in register"),
            ("Analyzed Runs", f"{completed_runs}/{len(results)}", "Completed / total"),
            ("Verified Evidence", f"{total_verified}/{total_findings}", "Quotes grounded in source"),
            ("Local Corpus PDFs", f"{len(corpus):,}", "CUAD_v1 indexed" if corpus else "No local corpus"),
            ("Cache Store", f"{cache_entries}", f"{cache_kb} KB SQLite"),
        ]
    )

    col_left, col_right = st.columns([1.25, 1.0], gap="large")
    with col_left:
        render_section_head("Quick Ingestion")
        uploaded = st.file_uploader(
            "Upload a contract PDF to register and open in Extraction Studio",
            type=["pdf"],
            key="overview_uploader",
        )
        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            sha = _register_document(uploaded.name, file_bytes, source="upload")
            try:
                _get_cached_profile(file_bytes)
                _set_active_document(sha)
                st.caption(f"Registered {uploaded.name} — SHA-256: {sha[:16]}")
                if st.button("Open in Extraction Studio", type="primary", key="ov_open_studio"):
                    _navigate_to("Extraction Studio")
            except ValueError as e:
                st.error(str(e))

    with col_right:
        render_section_head("Recent Activity")
        log = st.session_state["activity_log"]
        if log:
            render_data_table(pd.DataFrame(log[:12]))
        else:
            st.caption("No activity recorded in this session yet.")


# --- SECTION 2: DOCUMENT REGISTER ---
def _page_document_register() -> None:
    render_masthead(
        eyebrow="Archival Catalogue",
        title="Document Register",
        subtitle="Session-uploaded agreements and local CUAD_v1 PDF corpus index.",
    )

    render_section_head("Session Register")
    store: Dict[str, Dict[str, Any]] = st.session_state["doc_store"]
    if store:
        rows = []
        for sha, entry in store.items():
            prof = st.session_state["pdf_profile_cache"].get(sha)
            res = st.session_state["analysis_results"].get(sha)
            rows.append(
                {
                    "SHA-256": sha[:12],
                    "Document": entry["name"],
                    "Source": entry["source"],
                    "Pages": prof.page_count if prof else "—",
                    "Type": prof.document_type if prof else "—",
                    "Route": prof.recommended_route if prof else "—",
                    "Analysis": res.status if res else "NOT RUN",
                    "Added": entry["added_at"],
                }
            )
        render_data_table(pd.DataFrame(rows))

        options = {f"{v['name']} ({k[:10]})": k for k, v in store.items()}
        chosen_label = st.selectbox("Select session document", list(options.keys()), key="reg_sel_doc")
        if st.button("Open Selected in Studio", type="primary", key="reg_open_session"):
            _set_active_document(options[chosen_label])
            _navigate_to("Extraction Studio")
    else:
        st.caption("No documents uploaded in this session yet.")

    uploaded = st.file_uploader("Add PDF to Register", type=["pdf"], key="reg_uploader")
    if uploaded is not None:
        raw = uploaded.getvalue()
        sha = _register_document(uploaded.name, raw, source="upload")
        try:
            _get_cached_profile(raw)
            _set_active_document(sha)
            st.caption(f"Added {uploaded.name} ({sha[:12]}).")
        except ValueError as e:
            st.error(str(e))

    render_section_head("Local Corpus Archive (CUAD_v1)")
    corpus = _scan_local_corpus()
    if not corpus:
        st.caption("No local PDFs found under data/CUAD_v1/full_contract_pdf.")
        return

    c1, c2, c3 = st.columns([2, 1, 1])
    search_q = c1.text_input("Search filename", placeholder="e.g., Manufacturing, License, Bellring", key="reg_search")
    parts = ["All", *sorted({r["part"] for r in corpus})]
    sel_part = c2.selectbox("Part", parts, key="reg_part")
    cats = ["All", *sorted({r["category"] for r in corpus})]
    sel_cat = c3.selectbox("Contract Type", cats, key="reg_cat")

    filtered = [
        r
        for r in corpus
        if (sel_part == "All" or r["part"] == sel_part)
        and (sel_cat == "All" or r["category"] == sel_cat)
        and (not search_q.strip() or search_q.strip().lower() in r["filename"].lower())
    ]
    st.caption(f"Showing {len(filtered):,} of {len(corpus):,} archived PDFs.")
    display_df = pd.DataFrame(
        [
            {
                "Filename": r["filename"],
                "Part": r["part"],
                "Category": r["category"],
                "Size (KB)": r["size_kb"],
            }
            for r in filtered[:250]
        ]
    )
    render_data_table(display_df, max_height=340)

    if filtered:
        pick_map = {r["filename"]: r["path"] for r in filtered[:250]}
        pick_name = st.selectbox("Load archived PDF into Extraction Studio", list(pick_map.keys()), key="reg_pick_corpus")
        if st.button("Load & Inspect", type="primary", key="reg_load_corpus"):
            path = Path(pick_map[pick_name])
            try:
                raw = path.read_bytes()
                sha = _register_document(path.name, raw, source="CUAD_v1")
                with st.spinner("Profiling document pages..."):
                    _get_cached_profile(raw)
                _set_active_document(sha)
                _navigate_to("Extraction Studio")
            except ValueError as e:
                st.error(str(e))
            except Exception:
                logger.exception("Failed loading corpus PDF: %s", pick_name)
                st.error("Unable to load selected archived PDF.")


# --- SECTION 3: EXTRACTION STUDIO (3-PANEL WORKSTATION) ---
def _page_extraction_studio() -> None:
    render_masthead(
        eyebrow="Document Research Workstation",
        title="Extraction Studio",
        subtitle=(
            "Inspect source pages side by side with structured extractions and validation evidence. "
            "Selecting any finding navigates to and highlights its originating passage."
        ),
    )

    bar_l, bar_m, bar_r = st.columns([2.2, 1.3, 1.0], gap="medium")
    with bar_l:
        up = st.file_uploader(
            "Upload Contract PDF",
            type=["pdf"],
            key="studio_uploader",
            label_visibility="collapsed",
        )
        if up is not None:
            raw = up.getvalue()
            sha_new = _register_document(up.name, raw, source="upload")
            try:
                _get_cached_profile(raw)
                if st.session_state.get("active_doc_sha") != sha_new:
                    _set_active_document(sha_new)
            except ValueError as e:
                st.error(str(e))

    with bar_m:
        store = st.session_state["doc_store"]
        if store:
            opts = {f"{v['name']} ({k[:8]})": k for k, v in store.items()}
            inv = {v: k for k, v in opts.items()}
            cur_sha = st.session_state.get("active_doc_sha")
            if cur_sha not in inv:
                cur_sha = next(iter(opts.values()))
                _set_active_document(cur_sha)
            target_label = inv[cur_sha]
            if st.session_state.get("studio_doc_picker_synced") != cur_sha:
                st.session_state["studio_doc_picker"] = target_label
                st.session_state["studio_doc_picker_synced"] = cur_sha
            elif st.session_state.get("studio_doc_picker") not in opts:
                st.session_state["studio_doc_picker"] = target_label
            picked = st.selectbox(
                "Active Document",
                list(opts.keys()),
                label_visibility="collapsed",
                key="studio_doc_picker",
            )
            if opts[picked] != cur_sha:
                _set_active_document(opts[picked])
                st.session_state["studio_doc_picker_synced"] = opts[picked]

    sha, entry, profile, result = _get_active_context()
    with bar_r:
        if entry and profile:
            btn_label = (
                "Retry Failed Chunks"
                if result and result.status == "PARTIALLY_COMPLETED"
                else "Run Analysis"
            )
            run_clicked = st.button(
                btn_label,
                type="primary",
                width="stretch",
                key="studio_run_btn",
            )
        else:
            run_clicked = False
            st.button("Run Analysis", width="stretch", disabled=True, key="studio_run_disabled")

    if not entry or not profile or not sha:
        st.caption(
            "Upload a PDF above or select an archived contract from Document Register to open the workstation."
        )
        return

    if run_clicked:
        _execute_analysis(sha, entry, profile)

    st.markdown(
        f'<div class="ci-studio-meta">'
        f'DOC: {entry["name"]} &nbsp;|&nbsp; SHA-256: {sha[:16]} &nbsp;|&nbsp; '
        f'PAGES: {profile.page_count} &nbsp;|&nbsp; TYPE: {profile.document_type.upper()} &nbsp;|&nbsp; '
        f'ROUTE: {profile.recommended_route.upper()} &nbsp;|&nbsp; '
        f'SCRIPT/LANG: {profile.dominant_script}/{profile.dominant_language}'
        f'</div>',
        unsafe_allow_html=True,
    )

    if result and result.status == "FAILED":
        err_detail = result.error_summary or (
            "; ".join(result.failed_chunk_errors[:2]) if result.failed_chunk_errors else "All chunks failed."
        )
        st.error(f"ANALYSIS FAILED — {err_detail}")
    elif result and result.status == "PARTIALLY_COMPLETED":
        extra_bits: List[str] = []
        if result.failed_chunks:
            extra_bits.append(f"failed chunks: {result.failed_chunks}")
        if result.unread_pages:
            extra_bits.append(f"unread pages: {result.unread_pages}")
        if result.stopped_reason:
            extra_bits.append(f"stopped: {result.stopped_reason}")
        detail = f" ({'; '.join(extra_bits)})" if extra_bits else ""
        st.warning(
            f"PARTIALLY COMPLETED — {result.successful_chunks}/{result.total_chunks} chunks succeeded"
            f"{detail}. Use Retry Failed Chunks to resume via cache."
        )

    col_doc, col_ext, col_val = st.columns([1.22, 1.05, 0.98], gap="medium")

    # LEFT PANEL — Document Viewer
    with col_doc:
        render_panel_label("I · Document Viewer")
        view_mode = st.radio(
            "View Mode",
            options=["Rendered PDF", "Reading-Order Text"],
            horizontal=True,
            label_visibility="collapsed",
            key="studio_view_mode",
        )
        search_col, jump_col = st.columns([2.2, 1.0])
        doc_search = search_col.text_input(
            "Search document",
            placeholder="Find term or quote...",
            label_visibility="collapsed",
            key="studio_search",
        )
        if jump_col.button("Highlight", width="stretch", key="studio_search_btn"):
            if doc_search.strip():
                st.session_state["studio_highlight"] = doc_search.strip()
                hit_pages = find_query_pages(entry["bytes"], doc_search.strip(), max_hits=10)
                if hit_pages:
                    st.session_state["studio_page"] = hit_pages[0]
                    st.caption(f"Matches on page(s): {', '.join(map(str, hit_pages))}")
                else:
                    st.caption("No exact matches found.")

        cur_page = max(1, min(profile.page_count, int(st.session_state.get("studio_page", 1))))
        nav_prev, nav_num, nav_next = st.columns([1, 1.4, 1])
        if nav_prev.button("Prev", width="stretch", key="pv_prev") and cur_page > 1:
            st.session_state["studio_page"] = cur_page - 1
            st.rerun()
        chosen_page = nav_num.number_input(
            "Page",
            min_value=1,
            max_value=profile.page_count,
            value=cur_page,
            label_visibility="collapsed",
            key=f"pv_num_{sha}_{cur_page}",
        )
        if int(chosen_page) != cur_page:
            st.session_state["studio_page"] = int(chosen_page)
            cur_page = int(chosen_page)
        if nav_next.button("Next", width="stretch", key="pv_next") and cur_page < profile.page_count:
            st.session_state["studio_page"] = cur_page + 1
            st.rerun()

        hl_query = st.session_state.get("studio_highlight", "")
        if view_mode == "Rendered PDF":
            try:
                png_bytes, total_pg, hits, hl_mode = render_pdf_page_with_highlight_status(
                    entry["bytes"],
                    page_number=cur_page,
                    highlight_query=hl_query,
                    accent_hex=palette["accent"],
                    dpi=130,
                )
                st.markdown('<div class="ci-viewer-frame">', unsafe_allow_html=True)
                st.image(png_bytes, width="stretch")
                st.markdown("</div>", unsafe_allow_html=True)
                if hl_mode == "full":
                    hl_note = f" · Highlighted {hits} region(s) (full quote)"
                elif hl_mode == "partial":
                    hl_note = f" · Partial highlight only ({hits} region(s) — leading excerpt matched)"
                elif hl_query:
                    hl_note = " · Highlight not on this page"
                else:
                    hl_note = ""
                st.caption(f"Page {cur_page} / {total_pg}{hl_note}")
                if hl_mode == "partial":
                    st.warning("Partial highlight only: the full quote could not be matched verbatim on this page; verify the surrounding text.")
            except Exception:
                logger.exception("Failed to render PDF page %d", cur_page)
                st.error("Unable to render PDF page.")

            with st.expander("Page Thumbnails", expanded=False):
                start_t = max(1, cur_page - 2)
                end_t = min(profile.page_count, start_t + 5)
                thumbs = render_page_thumbnails(entry["bytes"], list(range(start_t, end_t + 1)))
                t_cols = st.columns(len(thumbs)) if thumbs else []
                for col, (pno, t_bytes) in zip(t_cols, thumbs):
                    col.image(t_bytes, width="stretch")
                    if col.button(f"p.{pno}", key=f"th_{sha}_{pno}"):
                        st.session_state["studio_page"] = pno
                        st.rerun()
        else:
            pages = extract_pages(entry["bytes"], profile=profile, enable_ocr=False)
            pg_obj = next((p for p in pages if p.page_number == cur_page), None)
            if pg_obj:
                st.caption(
                    f"Method: {pg_obj.extraction_method} · Quality: {pg_obj.extraction_quality} · "
                    f"Tables: {len(pg_obj.tables)}"
                )
                st.text_area(
                    "Extracted Page Text",
                    value=pg_obj.text or "(no text extracted on this page)",
                    height=520,
                    label_visibility="collapsed",
                )

    # CENTRE PANEL — Extraction Results
    with col_ext:
        render_panel_label("II · Extraction Results")
        if not result or not result.analysis:
            st.caption("Run analysis to extract metadata, entities, clauses, obligations, and tables.")
            pg_prof = next((p for p in profile.pages if p.page_number == cur_page), None)
            if pg_prof:
                st.markdown(f"**Page {cur_page} Profile**")
                st.caption(
                    f"Type: {pg_prof.page_kind} · Route: {pg_prof.route} · "
                    f"Text chars: {pg_prof.text_length} · Tables: {pg_prof.table_count} · "
                    f"Columns: {pg_prof.column_count}"
                )
        else:
            analysis = result.analysis
            review_store = _get_review_store()
            decisions = review_store.get_for_document(sha)
            t_fields, t_ent, t_cls, t_obl = st.tabs(["15 Fields & Review", "Entities", "Clauses", "Obligations"])
            with t_fields:
                if not result.field_results:
                    st.caption("No tracked field results.")
                else:
                    fr_rows = _build_field_review_rows(sha, result, decisions)
                    display_cols = ["Field", "Final Value", "Confidence Band", "Review Flag", "Human Decision", "Page"]
                    render_data_table(pd.DataFrame(fr_rows)[display_cols], max_height=290)

                    field_ids = list(result.field_results.keys())
                    sel_fid = st.selectbox("Select field to inspect / review", options=field_ids, key="studio_review_fid")
                    sel_fr = result.field_results[sel_fid]
                    sel_dec = decisions.get(sel_fid)
                    st.caption(
                        f"Status: {sel_fr.status} · Band: {sel_fr.confidence_band} · "
                        f"Match: {sel_fr.quote_match_method or '—'} · Page: {sel_fr.page or '—'}"
                        + (f" · Reasons: {', '.join(sel_fr.review_reasons)}" if sel_fr.review_reasons else "")
                    )
                    if sel_fr.quote:
                        st.caption(f"Quote: {sel_fr.quote[:240]}")
                    if sel_fr.page or sel_fr.quote:
                        if st.button("Show Page & Highlight Quote", key="studio_hl_btn", width="stretch"):
                            _jump_to_evidence(sel_fr.page, sel_fr.quote)
                            st.rerun()

                    with st.form(key=f"review_form_{sha[:8]}_{sel_fid}"):
                        default_val = (
                            sel_dec.get("corrected_value")
                            if (sel_dec and sel_dec.get("decision") == "corrected" and sel_dec.get("corrected_value"))
                            else (sel_fr.value or "")
                        )
                        corr_input = st.text_input("Value (edit to correct)", value=default_val)
                        note_input = st.text_input("Reviewer note (optional)", value=(sel_dec.get("reviewer_note") or "") if sel_dec else "")
                        c_acc, c_cor = st.columns(2)
                        acc_clicked = c_acc.form_submit_button("Accept", width="stretch")
                        cor_clicked = c_cor.form_submit_button("Save Correction", width="stretch")
                        if acc_clicked:
                            review_store.save_decision(
                                doc_sha256=sha,
                                field_id=sel_fid,
                                decision="accepted",
                                reviewer_note=note_input,
                                original_value=sel_fr.value,
                                original_review_status=sel_fr.review_status,
                                prompt_version=result.prompt_version,
                                schema_version=result.schema_version,
                                parser_version=result.parser_version,
                                chunker_version=result.chunker_version,
                            )
                            st.success(f"Accepted '{sel_fid}'.")
                            st.rerun()
                        if cor_clicked:
                            review_store.save_decision(
                                doc_sha256=sha,
                                field_id=sel_fid,
                                decision="corrected",
                                corrected_value=corr_input,
                                reviewer_note=note_input,
                                original_value=sel_fr.value,
                                original_review_status=sel_fr.review_status,
                                prompt_version=result.prompt_version,
                                schema_version=result.schema_version,
                                parser_version=result.parser_version,
                                chunker_version=result.chunker_version,
                            )
                            st.success(f"Saved correction for '{sel_fid}'.")
                            st.rerun()
            with t_ent:
                ent_rows = [
                    {"Field": k.replace("_", " "), "Value": v if v else "—"}
                    for k, v in analysis.Entities.model_dump().items()
                ]
                render_data_table(pd.DataFrame(ent_rows))
                if analysis.Entity_Evidence:
                    st.caption("Select an entity citation to locate in viewer:")
                    for idx, ev in enumerate(analysis.Entity_Evidence[:12]):
                        if ev.source_quote or ev.source_page:
                            lbl = f"{ev.entity}: {ev.value or '—'} (p.{ev.source_page or '?'})"
                            if st.button(lbl, width="stretch", key=f"ev_loc_{idx}"):
                                _jump_to_evidence(ev.source_page, ev.source_quote)
                                st.rerun()

            with t_cls:
                if not analysis.Clauses:
                    st.caption("No key clauses extracted.")
                for idx, cl in enumerate(analysis.Clauses):
                    st.markdown(
                        f"**{cl.Type}** · {cl.Importance.upper()} · p.{cl.source_page or '?'}"
                    )
                    st.caption(cl.Description)
                    if cl.source_quote or cl.source_page:
                        if st.button(f"Locate Clause {idx + 1}", key=f"cl_loc_{idx}"):
                            _jump_to_evidence(cl.source_page, cl.source_quote)
                            st.rerun()
                    st.markdown('<hr class="ci-rule"/>', unsafe_allow_html=True)

            with t_obl:
                if not analysis.Obligations:
                    st.caption("No specific obligations extracted.")
                for idx, ob in enumerate(analysis.Obligations):
                    st.markdown(
                        f"**{ob.Party or 'Party'}** · Deadline: {ob.Deadline or '—'} · p.{ob.source_page or '?'}"
                    )
                    st.caption(ob.Action)
                    if ob.source_quote or ob.source_page:
                        if st.button(f"Locate Obligation {idx + 1}", key=f"ob_loc_{idx}"):
                            _jump_to_evidence(ob.source_page, ob.source_quote)
                            st.rerun()
                    st.markdown('<hr class="ci-rule"/>', unsafe_allow_html=True)

    # RIGHT PANEL — Analysis & Validation
    with col_val:
        render_panel_label("III · Analysis & Validation")
        if not result or not result.analysis:
            st.caption("Validation metrics, risks, and contradiction checks appear here after analysis.")
            flagged = [p for p in profile.pages if p.route in ("ocr", "ocr_with_cleanup", "human_review")]
            if flagged:
                st.warning(
                    "Flagged pages: " + ", ".join(f"p.{p.page_number} ({p.route})" for p in flagged)
                )
        else:
            cov = result.coverage
            analysis = result.analysis
            st.caption(
                f"Status: {result.status} · Chunks: {cov.successful_chunks}/{cov.total_chunks} · "
                f"Grounded: {cov.validated_findings}/{cov.total_findings} · "
                f"Discarded: {result.discarded_findings}"
            )
            if cov.unread_pages:
                st.warning(f"Unread page(s) requiring OCR/review: {cov.unread_pages}")
            if cov.unvalidated_findings:
                st.warning(f"{cov.unvalidated_findings} finding(s) could not be grounded in source text.")

            st.markdown("**Risk Classifications**")
            if not analysis.Risks:
                st.caption("No major risks flagged.")
            for idx, r in enumerate(analysis.Risks):
                st.markdown(f"**{idx + 1:02d} · {r.Severity.upper()}** · p.{r.source_page or '?'}")
                st.caption(r.Description)
                if r.source_quote or r.source_page:
                    if st.button(f"Inspect Evidence {idx + 1:02d}", key=f"rk_loc_{idx}"):
                        _jump_to_evidence(r.source_page, r.source_quote)
                        st.rerun()
                st.markdown('<hr class="ci-rule"/>', unsafe_allow_html=True)

            if analysis.Inconsistencies:
                st.markdown("**Contradictions / Inconsistencies**")
                for inc in analysis.Inconsistencies:
                    st.warning(inc)

            if cov.finding_validations:
                with st.expander("Validation Grounding Detail", expanded=False):
                    render_data_table(
                        pd.DataFrame([v.model_dump() for v in cov.finding_validations]),
                        max_height=280,
                    )


# --- SECTION 4: RISK ANALYSIS (LEGAL MEMORANDUM) ---
def _page_risk_analysis() -> None:
    render_masthead(
        eyebrow="Legal Review Memorandum",
        title="Risk Analysis",
        subtitle="Numbered risk findings, supporting excerpts, clause citations, and review status.",
    )
    sha, entry, profile, result = _get_active_context()
    if not result or not result.analysis or not entry or not profile:
        st.caption("Analyze a contract in Extraction Studio to generate a legal review memorandum.")
        return

    analysis = result.analysis
    cov = result.coverage
    sev_counts = Counter((r.Severity or "Unrated").upper() for r in analysis.Risks)
    render_kpi_strip(
        [
            ("Document", entry["name"][:22], f"SHA-256 {sha[:12]}"),
            ("Total Findings", str(len(analysis.Risks)), "Risk memorandum items"),
            ("High Severity", str(sev_counts.get("HIGH", 0)), "Priority review"),
            ("Grounded Quotes", f"{cov.validated_findings}/{cov.total_findings}", "Source validated"),
        ]
    )

    sev_options = sorted({(r.Severity or "Unrated").upper() for r in analysis.Risks}) or ["HIGH", "MEDIUM", "LOW"]
    sev_filter = st.multiselect(
        "Filter by severity",
        options=sev_options,
        default=sorted({(r.Severity or "Unrated").upper() for r in analysis.Risks}),
        key="memo_sev_filter",
    )

    render_section_head("I. Risk Findings")
    shown = 0
    for idx, risk in enumerate(analysis.Risks, start=1):
        sev_up = (risk.Severity or "Unrated").upper()
        if sev_filter and sev_up not in sev_filter:
            continue
        shown += 1
        cite = (
            f"REF · Page {risk.source_page or '—'} · Section: {risk.source_section or '—'} · "
            f"Chunk: {risk.source_chunk_id or '—'} · Findings: {', '.join(risk.source_finding_ids) or '—'}"
        )
        render_memo_finding(
            number=idx,
            title=f"Risk Observation — {sev_up}",
            body=risk.Description,
            severity=risk.Severity,
            quote=risk.source_quote,
            citation=cite,
            mitigation=risk.Mitigation,
            status=risk.reconciliation_status,
        )
    if shown == 0:
        st.caption("No risk findings match the selected severity filter.")

    if analysis.Inconsistencies:
        render_section_head("II. Cross-Section Inconsistencies")
        for idx, inc in enumerate(analysis.Inconsistencies, start=1):
            render_memo_finding(
                number=idx,
                title="Potential Contractual Contradiction",
                body=inc,
                severity="MEDIUM",
                status="CONFLICTING",
            )


# --- SECTION 5: STRUCTURED DATA ---
def _page_structured_data() -> None:
    render_masthead(
        eyebrow="Tabular Extraction Archive",
        title="Structured Data",
        subtitle="Compact research tables for entities, obligations, clauses, compliance checks, and raw export.",
    )
    sha, entry, profile, result = _get_active_context()
    if not result or not result.analysis or not entry or not profile:
        st.caption("No analyzed document active. Run Extraction Studio first.")
        return

    analysis = result.analysis
    review_store = _get_review_store()
    decisions = review_store.get_for_document(sha)
    review_rows = _build_field_review_rows(sha, result, decisions) if result.field_results else []
    if review_rows:
        render_section_head("Tracked Fields (15) — Review & Overrides")
        display_df = pd.DataFrame(review_rows).drop(columns=["SHA-256"])
        display_df["Quote"] = display_df["Quote"].apply(lambda q: (q or "—")[:180])
        render_data_table(display_df)
        if result.discarded_findings:
            st.caption(
                f"Discarded {result.discarded_findings} finding(s): {result.discarded_reasons}"
            )
        jump_fid = st.selectbox(
            "Jump to field evidence in Extraction Studio",
            options=[r["Field"] for r in review_rows],
            key="sd_jump_fid",
        )
        if st.button("Open Page & Highlight in Studio", key="sd_jump_btn"):
            jfr = result.field_results[jump_fid]
            _jump_to_evidence(jfr.page, jfr.quote)
            _navigate_to("Extraction Studio")
            st.rerun()

    render_section_head("Core Entities")
    ent_rows = [
        {"Field": k.replace("_", " "), "Value": v or "—", "SHA-256": sha[:12]}
        for k, v in analysis.Entities.model_dump().items()
    ]
    render_data_table(pd.DataFrame(ent_rows))

    t1, t2, t3 = st.tabs(["Obligations", "Clauses", "Compliance"])
    with t1:
        rows = [
            {
                "SHA-256": sha[:12],
                "Page": o.source_page,
                "Section": o.source_section,
                "Party": o.Party,
                "Action": o.Action,
                "Deadline": o.Deadline,
                "Status": o.reconciliation_status,
            }
            for o in analysis.Obligations
        ]
        if rows:
            render_data_table(pd.DataFrame(rows))
        else:
            st.caption("No obligations.")
    with t2:
        rows = [
            {
                "SHA-256": sha[:12],
                "Page": c.source_page,
                "Section": c.source_section,
                "Type": c.Type,
                "Importance": c.Importance,
                "Description": c.Description,
                "Status": c.reconciliation_status,
            }
            for c in analysis.Clauses
        ]
        if rows:
            render_data_table(pd.DataFrame(rows))
        else:
            st.caption("No clauses.")
    with t3:
        rows = [
            {
                "SHA-256": sha[:12],
                "Page": cp.source_page,
                "Section": cp.source_section,
                "Rule": cp.Rule,
                "Compliance": cp.Status,
                "Explanation": cp.Explanation,
            }
            for cp in analysis.Compliance
        ]
        if rows:
            render_data_table(pd.DataFrame(rows))
        else:
            st.caption("No compliance checks.")

    export_payload = {
        "document": entry["name"],
        "sha256": sha,
        "versions": {
            "provider": result.provider,
            "requested_model": result.requested_model,
            "reported_models": result.reported_models,
            "prompt_version": result.prompt_version,
            "schema_version": result.schema_version,
            "parser_version": result.parser_version,
            "chunker_version": result.chunker_version,
        },
        "token_usage": {
            "input_tokens": result.actual_input_tokens,
            "output_tokens": result.actual_output_tokens,
            "total_tokens": result.actual_total_tokens,
        },
        "unread_pages": result.unread_pages,
        "stopped_reason": result.stopped_reason,
        "ingestion_profile": profile.model_dump(),
        "coverage": result.coverage.model_dump(),
        "discarded_findings": result.discarded_findings,
        "discarded_reasons": result.discarded_reasons,
        "field_results": {k: v.model_dump() for k, v in result.field_results.items()},
        "human_reviews": decisions,
        "analysis": analysis.model_dump(),
    }
    dl_json_col, dl_csv_col = st.columns(2)
    with dl_json_col:
        st.download_button(
            "Export JSON Bundle",
            data=json.dumps(export_payload, indent=2),
            file_name=f"{Path(entry['name']).stem}_analysis.json",
            mime="application/json",
            width="stretch",
        )
    with dl_csv_col:
        csv_df = pd.DataFrame(review_rows) if review_rows else pd.DataFrame(ent_rows)
        st.download_button(
            "Export CSV Table",
            data=csv_df.to_csv(index=False),
            file_name=f"{Path(entry['name']).stem}_fields.csv",
            mime="text/csv",
            width="stretch",
        )


# --- SECTION 6: COMPARISON ---
def _page_comparison() -> None:
    render_masthead(
        eyebrow="Three-Stage Semantic Alignment",
        title="Contract Comparison",
        subtitle="Structural alignment, TF-IDF / embedding relocation matching, and LLM verification.",
    )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        render_panel_label("Template / Original")
        t_up = st.file_uploader("Template PDF", type=["pdf"], key="cmp_tmpl_up")
    with col_b:
        render_panel_label("Target / Revised")
        g_up = st.file_uploader("Target PDF", type=["pdf"], key="cmp_tgt_up")

    t_bytes = t_up.getvalue() if t_up else None
    g_bytes = g_up.getvalue() if g_up else None

    if t_bytes and g_bytes:
        t_sha = _register_document(t_up.name, t_bytes, source="comparison")
        g_sha = _register_document(g_up.name, g_bytes, source="comparison")
        try:
            t_prof = _get_cached_profile(t_bytes)
            g_prof = _get_cached_profile(g_bytes)
        except ValueError as e:
            st.error(str(e))
            return

        if t_sha == g_sha:
            st.info("Both uploaded PDFs share an identical SHA-256 hash.")

        if st.button("Run 3-Stage Comparison", type="primary", key="cmp_run"):
            if not backend_api_key:
                st.error(
                    f"{selected_provider_label} is currently unavailable. "
                    "Choose another provider in Settings or check server configuration."
                )
            else:
                pbar = st.progress(0.0)
                pslot = st.empty()

                def _cb(msg: str, frac: float) -> None:
                    pslot.caption(msg)
                    pbar.progress(max(0.0, min(1.0, frac)))

                try:
                    cres = run_comparison_pipeline(
                        template_bytes=t_bytes,
                        target_bytes=g_bytes,
                        api_key=backend_api_key,
                        provider=provider,
                        model=model_id,
                        template_profile=t_prof,
                        target_profile=g_prof,
                        progress_callback=_cb,
                    )
                    st.session_state["comparison_results"][f"{t_sha}:{g_sha}"] = cres
                    _log_activity(cres.status, f"Comparison {t_up.name} vs {g_up.name}")
                    pbar.empty()
                    pslot.empty()
                except AuthError:
                    pbar.empty()
                    pslot.empty()
                    st.error(f"Authentication failed for {selected_provider_label}.")
                except Exception:
                    pbar.empty()
                    pslot.empty()
                    logger.exception("Comparison pipeline failed")
                    st.error("Comparison failed. Check server logs for details.")

        cmp_res: Optional[ComparisonPipelineResult] = st.session_state["comparison_results"].get(f"{t_sha}:{g_sha}")
        if cmp_res and cmp_res.comparison:
            render_kpi_strip(
                [
                    ("Status", cmp_res.status, None),
                    ("Aligned Pairs", str(cmp_res.aligned_pairs), None),
                    ("Relocated", str(cmp_res.relocated_count), "Moved clauses"),
                    ("Differences", str(len(cmp_res.comparison.Material_Differences)), None),
                    ("Cache Hits", str(cmp_res.cache_hits), f"Retries: {cmp_res.retry_count}"),
                ]
            )
            st.markdown(f"**Summary:** {cmp_res.comparison.Summary}")
            if cmp_res.comparison.Material_Differences:
                rows = [
                    {
                        "Template SHA": t_sha[:10],
                        "Target SHA": g_sha[:10],
                        "Category": d.category or "MODIFIED",
                        "Severity": d.severity or d.Impact,
                        "Template Sec": d.template_section or d.Section,
                        "Target Sec": d.target_section or d.Section,
                        "Pages": f"p.{d.template_page or '—'} → p.{d.target_page or '—'}",
                        "Change": d.Nature_of_Change,
                        "Legal Impact": d.legal_impact,
                    }
                    for d in cmp_res.comparison.Material_Differences
                ]
                render_data_table(pd.DataFrame(rows))
            else:
                st.caption("No material differences detected.")

            with st.expander("Raw Comparison JSON", expanded=False):
                st.json(cmp_res.model_dump())


# --- SECTION 7: PIPELINE INSPECTOR ---
def _page_pipeline_inspector() -> None:
    render_masthead(
        eyebrow="Execution Telemetry & Provenance",
        title="Pipeline Inspector",
        subtitle="Ingestion routing, chunk token budgets, model versions, caching, and validation coverage.",
    )
    sha, entry, profile, result = _get_active_context()
    cache_entries, cache_kb = _get_cache_stats()
    render_kpi_strip(
        [
            ("Cache Entries", str(cache_entries), f"{cache_kb} KB SQLite"),
            ("Parser Ver", config.PARSER_VERSION, None),
            ("Chunker Ver", config.CHUNKER_VERSION, None),
            ("Prompt Ver", config.PROMPT_VERSION, None),
            ("Schema Ver", config.SCHEMA_VERSION, None),
        ]
    )

    if profile:
        render_section_head("Per-Page Ingestion Profile")
        st.caption(f"Full SHA-256: {profile.sha256} · Size: {profile.file_size_bytes:,} bytes")
        render_data_table(pd.DataFrame(profile.to_dataframe_rows()), max_height=340)

    if result:
        render_section_head("Chunk Execution Ledger")
        st.caption(
            f"Mode: {result.mode} · Status: {result.status} · "
            f"Reported model(s): {', '.join(result.reported_models) or '—'} · "
            f"Cache hits: {result.cache_hits} · Retries: {result.retry_count}"
        )
        if result.chunks:
            ch_rows = [
                {
                    "Chunk ID": c.chunk_id,
                    "Pages": f"{c.page_start}–{c.page_end}",
                    "Chars": c.char_count,
                    "Est. Tokens": c.estimated_tokens,
                    "Overlap Chars": len(c.overlap_text),
                    "Sections": " > ".join(c.section_path[:2]),
                    "Chunk SHA-256": c.chunk_sha256[:12],
                }
                for c in result.chunks
            ]
            render_data_table(pd.DataFrame(ch_rows), max_height=340)

        if result.warnings or result.coverage.warnings:
            render_section_head("Warnings")
            for w in dict.fromkeys([*result.warnings, *result.coverage.warnings]):
                st.warning(w)

    render_section_head("Session Activity Log")
    if st.session_state["activity_log"]:
        render_data_table(pd.DataFrame(st.session_state["activity_log"]), max_height=300)
    else:
        st.caption("No session events logged yet.")


# --- SECTION 8: ANALYTICS ---
def _page_analytics() -> None:
    render_masthead(
        eyebrow="Quantitative Research View",
        title="Analytics",
        subtitle="Corpus composition and active-document finding distributions.",
    )
    corpus = _scan_local_corpus()
    sha, entry, profile, result = _get_active_context()

    c1, c2 = st.columns(2, gap="large")
    with c1:
        render_section_head("Local Corpus by Category (Top 12)")
        if corpus:
            cat_counts = Counter(r["category"] for r in corpus).most_common(12)
            df = pd.DataFrame(cat_counts, columns=["Category", "Contracts"])
            chart = (
                alt.Chart(df)
                .mark_bar(color=palette["accent"], cornerRadius=0)
                .encode(
                    x=alt.X("Contracts:Q", title="Contracts"),
                    y=alt.Y("Category:N", sort="-x", title=None),
                    tooltip=["Category", "Contracts"],
                )
            )
            st.altair_chart(style_altair_chart(chart, active_theme, height=300), width="stretch")
        else:
            st.caption("No local CUAD_v1 corpus detected.")

    with c2:
        render_section_head("Findings & Evidence Breakdown")
        if result and result.findings:
            cat_counts = Counter(f.category for f in result.findings)
            df = pd.DataFrame(cat_counts.items(), columns=["Category", "Count"])
            chart = (
                alt.Chart(df)
                .mark_bar(color=palette["ink"], cornerRadius=0)
                .encode(
                    x=alt.X("Category:N", title=None),
                    y=alt.Y("Count:Q", title="Extracted Findings"),
                    tooltip=["Category", "Count"],
                )
            )
            st.altair_chart(style_altair_chart(chart, active_theme, height=300), width="stretch")
        else:
            st.caption("Analyze a contract in Extraction Studio to view finding analytics.")

    if result and result.chunks:
        render_section_head("Chunk Token Distribution")
        ch_df = pd.DataFrame(
            [{"Chunk": c.chunk_id, "Tokens": c.estimated_tokens} for c in result.chunks]
        )
        ch_chart = (
            alt.Chart(ch_df)
            .mark_bar(color=palette["chart_secondary"], cornerRadius=0)
            .encode(
                x=alt.X("Chunk:N", title=None),
                y=alt.Y("Tokens:Q", title="Estimated Input Tokens"),
                tooltip=["Chunk", "Tokens"],
            )
        )
        st.altair_chart(style_altair_chart(ch_chart, active_theme, height=220), width="stretch")


# --- Router ---
PAGE_DISPATCH = {
    "Overview": _page_overview,
    "Document Register": _page_document_register,
    "Extraction Studio": _page_extraction_studio,
    "Risk Analysis": _page_risk_analysis,
    "Structured Data": _page_structured_data,
    "Comparison": _page_comparison,
    "Pipeline Inspector": _page_pipeline_inspector,
    "Analytics": _page_analytics,
}

PAGE_DISPATCH[st.session_state["ui_nav"]]()

import logging

import pandas as pd
import streamlit as st

import config
from llm_client import compare_contracts, extract_contract_entities
from parser import extract_text_from_pdf
from profiler import DocumentProfile, compute_sha256, profile_pdf

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

logger = logging.getLogger(__name__)

# --- Page Configuration ---
st.set_page_config(
    page_title="Advanced Contract Analysis",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS ---
st.markdown(
    """
<style>
    .main-header { font-size: 2.5rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0px; }
    .sub-header { font-size: 1.1rem; color: #4B5563; margin-bottom: 2rem; }
    .stButton>button { background-color: #1E3A8A; color: white; border-radius: 6px; font-weight: 600; border: none; }
    .stButton>button:hover { background-color: #1D4ED8; color: white; }
</style>
""",
    unsafe_allow_html=True,
)

# --- Sidebar ---
PROVIDER_LABELS = {
    "Gemini": config.PROVIDER_GEMINI,
    "Groq": config.PROVIDER_GROQ,
}

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135692.png", width=60)
    st.markdown("### Settings")

    selected_provider_label = st.radio(
        "LLM Provider",
        options=list(PROVIDER_LABELS.keys()),
        horizontal=True,
        key="llm_provider",
    )
    provider = PROVIDER_LABELS[selected_provider_label]
    default_model = config.get_default_model(provider)

    if provider == config.PROVIDER_GEMINI:
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            help="Get a key from Google AI Studio.",
            key="gemini_api_key",
        )
    else:
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            help="Get a key from the Groq Console (console.groq.com).",
            key="groq_api_key",
        )

    model_id = st.text_input(
        "Model ID",
        value=default_model,
        help="Defaults to the configured model ID in config.py.",
        key=f"model_id_{provider}",
    )

    st.markdown("---")
    st.markdown(
        """
    **Core Functionalities:**
    - Entity Extraction
    - Clause Classification
    - Risk Assessment
    - Obligation Tracking
    - Compliance Checking
    - Contract Comparison
    """
    )

st.markdown(
    '<p class="main-header">Advanced Contract Analysis Engine</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="sub-header">Comprehensive AI-powered legal review, risk assessment, and redlining.</p>',
    unsafe_allow_html=True,
)

if not api_key:
    st.warning(
        f"⚠️ Please enter your {selected_provider_label} API Key in the sidebar to proceed."
    )


def _render_truncation_warnings(warnings_list):
    for warning in warnings_list:
        st.warning(f"⚠️ {warning}")


def _render_model_caption(provider_label, reported_version):
    st.caption(f"Provider: {provider_label} | Reported model version: `{reported_version}`")


def _get_cached_profile(file_bytes: bytes) -> DocumentProfile:
    """Profile a PDF once per SHA-256 hash in the current Streamlit session."""
    cache = st.session_state.setdefault("pdf_profile_cache", {})
    digest = compute_sha256(file_bytes)
    if digest not in cache:
        cache[digest] = profile_pdf(file_bytes)
    return cache[digest]


def _render_profile_summary(profile: DocumentProfile, heading: str = "Ingestion & Document Profile"):
    st.markdown(f"#### {heading}")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("SHA-256", profile.sha256[:12])
    m2.metric("Document Type", profile.document_type)
    m3.metric("Pages", profile.page_count)
    m4.metric("Script / Lang", f"{profile.dominant_script} / {profile.dominant_language}")
    m5.metric("Recommended Route", profile.recommended_route)

    flagged_pages = [
        p for p in profile.pages if p.route in ("ocr", "ocr_with_cleanup", "human_review")
    ]
    if flagged_pages:
        page_desc = ", ".join(f"p.{p.page_number} ({p.route})" for p in flagged_pages)
        st.warning(
            f"⚠️ Some pages require OCR, cleanup, or human review before relying on direct text extraction: {page_desc}."
        )

    with st.expander(f"Per-Page Ingestion Profile ({profile.page_count} page(s))", expanded=False):
        st.caption(f"Full SHA-256: `{profile.sha256}` | Size: {profile.file_size_bytes:,} bytes")
        profile_df = pd.DataFrame(profile.to_dataframe_rows())
        st.dataframe(profile_df, hide_index=True, width="stretch")


tab_analysis, tab_compare = st.tabs(["📝 Single Contract Analysis", "⚖️ Contract Comparison"])

with tab_analysis:
    st.markdown("### Upload a contract for deep analysis")
    uploaded_file = st.file_uploader("Upload Contract (PDF)", type=["pdf"], key="single_upload")
    single_bytes = uploaded_file.getvalue() if uploaded_file else None
    single_profile = None

    if single_bytes:
        try:
            with st.spinner("Profiling PDF pages..."):
                single_profile = _get_cached_profile(single_bytes)
            _render_profile_summary(single_profile)
        except ValueError as e:
            st.error(str(e))
        except Exception:
            logger.exception("Failed to profile uploaded PDF")
            st.error("Failed to inspect the uploaded PDF. Ensure it is a valid, unencrypted PDF.")

    if uploaded_file and single_profile and api_key:
        if st.button("Run Full Analysis", width="stretch", key="run_analysis"):
            with st.spinner("Extracting text, analyzing risks, obligations, and compliance..."):
                try:
                    raw_text = extract_text_from_pdf(single_bytes)
                    if not raw_text.strip():
                        st.error("No text could be extracted from the uploaded PDF.")
                    else:
                        result = extract_contract_entities(
                            text=raw_text,
                            api_key=api_key,
                            provider=provider,
                            model=model_id,
                        )
                        analysis = result.data

                        st.success("Analysis Complete!")
                        _render_model_caption(selected_provider_label, result.model_version)
                        _render_truncation_warnings(result.truncation_warnings)

                        # 1. Entities (with file identity & routing metadata)
                        st.markdown("#### 1. Core Entities")
                        entity_items = [
                            ("File SHA-256", single_profile.sha256[:12]),
                            ("Document Type", single_profile.document_type),
                            ("Ingestion Route", single_profile.recommended_route),
                            ("Language / Script", f"{single_profile.dominant_language} ({single_profile.dominant_script})"),
                            *analysis.Entities.model_dump().items(),
                        ]
                        entities_df = pd.DataFrame(entity_items, columns=["Entity", "Value"])
                        st.dataframe(entities_df, hide_index=True, width="stretch")

                        col1, col2 = st.columns(2)
                        # 2. Risks
                        with col1:
                            st.markdown("#### 2. Risk Assessment")
                            if analysis.Risks:
                                risks_df = pd.DataFrame([r.model_dump() for r in analysis.Risks])
                                risks_df.insert(0, "File SHA-256", single_profile.sha256[:12])
                                st.dataframe(risks_df, hide_index=True, width="stretch")
                            else:
                                st.info("No major risks identified.")

                        # 3. Obligations
                        with col2:
                            st.markdown("#### 3. Obligations Tracking")
                            if analysis.Obligations:
                                obs_df = pd.DataFrame([o.model_dump() for o in analysis.Obligations])
                                obs_df.insert(0, "File SHA-256", single_profile.sha256[:12])
                                st.dataframe(obs_df, hide_index=True, width="stretch")
                            else:
                                st.info("No specific obligations identified.")

                        # 4. Clauses
                        st.markdown("#### 4. Clause Classification")
                        if analysis.Clauses:
                            clauses_df = pd.DataFrame([c.model_dump() for c in analysis.Clauses])
                            clauses_df.insert(0, "File SHA-256", single_profile.sha256[:12])
                            st.dataframe(clauses_df, hide_index=True, width="stretch")
                        else:
                            st.info("No key clauses identified.")

                        # 5. Compliance
                        st.markdown("#### 5. Compliance Check (Legal Best Practices)")
                        if analysis.Compliance:
                            comp_df = pd.DataFrame([c.model_dump() for c in analysis.Compliance])
                            comp_df.insert(0, "File SHA-256", single_profile.sha256[:12])
                            st.dataframe(comp_df, hide_index=True, width="stretch")
                        else:
                            st.info("No compliance checks returned.")

                        with st.expander("View Raw JSON Output"):
                            st.json(
                                {
                                    "ingestion_profile": single_profile.model_dump(),
                                    "analysis": analysis.model_dump(),
                                }
                            )

                except Exception:
                    logger.exception("Single contract analysis failed")
                    st.error(
                        "Failed to analyze the contract. Please check your PDF, API key, "
                        "and model settings, then try again."
                    )

with tab_compare:
    st.markdown("### Semantic Contract Comparison")
    st.markdown("Upload two versions of a contract to perform a semantic difference analysis.")

    colA, colB = st.columns(2)
    with colA:
        template_file = st.file_uploader(
            "Upload Template / Original (PDF)", type=["pdf"], key="template_upload"
        )
    with colB:
        target_file = st.file_uploader(
            "Upload Target / Revised (PDF)", type=["pdf"], key="target_upload"
        )

    template_bytes = template_file.getvalue() if template_file else None
    target_bytes = target_file.getvalue() if target_file else None
    template_profile = None
    target_profile = None

    if template_bytes:
        try:
            with st.spinner("Profiling Template PDF..."):
                template_profile = _get_cached_profile(template_bytes)
            _render_profile_summary(template_profile, heading="Template PDF Profile")
        except ValueError as e:
            st.error(f"Template PDF: {e}")
        except Exception:
            logger.exception("Failed to profile template PDF")
            st.error("Failed to inspect the Template / Original PDF.")

    if target_bytes:
        try:
            with st.spinner("Profiling Target PDF..."):
                target_profile = _get_cached_profile(target_bytes)
            _render_profile_summary(target_profile, heading="Target PDF Profile")
        except ValueError as e:
            st.error(f"Target PDF: {e}")
        except Exception:
            logger.exception("Failed to profile target PDF")
            st.error("Failed to inspect the Target / Revised PDF.")

    if template_profile and target_profile and template_profile.sha256 == target_profile.sha256:
        st.info(
            "ℹ️ Both uploaded PDFs have the exact same SHA-256 hash — they are identical files."
        )

    if template_profile and target_profile and api_key:
        if st.button("Compare Contracts", width="stretch", key="run_compare"):
            with st.spinner("Analyzing semantic differences between documents..."):
                try:
                    template_text = extract_text_from_pdf(template_bytes)
                    target_text = extract_text_from_pdf(target_bytes)

                    if not template_text.strip():
                        st.error("No text could be extracted from the Template / Original PDF.")
                    elif not target_text.strip():
                        st.error("No text could be extracted from the Target / Revised PDF.")
                    else:
                        result = compare_contracts(
                            target_text=target_text,
                            template_text=template_text,
                            api_key=api_key,
                            provider=provider,
                            model=model_id,
                        )
                        comparison = result.data

                        st.success("Comparison Complete!")
                        _render_model_caption(selected_provider_label, result.model_version)
                        _render_truncation_warnings(result.truncation_warnings)
                        st.markdown(f"**Summary of Changes:** {comparison.Summary}")

                        st.markdown("#### Material Differences")
                        if comparison.Material_Differences:
                            diff_df = pd.DataFrame(
                                [d.model_dump() for d in comparison.Material_Differences]
                            )
                            diff_df.insert(0, "Target SHA-256", target_profile.sha256[:12])
                            diff_df.insert(0, "Template SHA-256", template_profile.sha256[:12])
                            st.dataframe(diff_df, hide_index=True, width="stretch")
                        else:
                            st.info("No material differences found.")

                        with st.expander("View Raw JSON Output"):
                            st.json(
                                {
                                    "template_profile": template_profile.model_dump(),
                                    "target_profile": target_profile.model_dump(),
                                    "comparison": comparison.model_dump(),
                                }
                            )

                except Exception:
                    logger.exception("Contract comparison failed")
                    st.error(
                        "Failed to compare the contracts. Please check your PDFs, API key, "
                        "and model settings, then try again."
                    )

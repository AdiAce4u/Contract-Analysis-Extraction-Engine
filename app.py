import streamlit as st
import pandas as pd
import traceback

from parser import extract_text_from_pdf
from llm_client import extract_contract_entities, compare_contracts

# --- Page Configuration ---
st.set_page_config(
    page_title="Advanced Contract Analysis",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS ---
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: 700; color: #1E3A8A; margin-bottom: 0px; }
    .sub-header { font-size: 1.1rem; color: #4B5563; margin-bottom: 2rem; }
    .stButton>button { background-color: #1E3A8A; color: white; border-radius: 6px; font-weight: 600; border: none; }
    .stButton>button:hover { background-color: #1D4ED8; color: white; }
    .status-high { color: #DC2626; font-weight: 600; }
    .status-medium { color: #D97706; font-weight: 600; }
    .status-low { color: #059669; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135692.png", width=60)
    st.markdown("### Settings")
    api_key = st.text_input("Gemini API Key", type="password", help="Get a free key from Google AI Studio")
    if api_key:
        import os
        os.environ["GEMINI_API_KEY"] = api_key
    
    st.markdown("---")
    st.markdown("""
    **Core Functionalities:**
    - Entity Extraction
    - Clause Classification
    - Risk Assessment
    - Obligation Tracking
    - Compliance Checking
    - Contract Comparison
    """)

st.markdown('<p class="main-header">Advanced Contract Analysis Engine</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Comprehensive AI-powered legal review, risk assessment, and redlining.</p>', unsafe_allow_html=True)

if not api_key:
    st.warning("⚠️ Please enter your Gemini API Key in the sidebar to proceed.")

tab_analysis, tab_compare = st.tabs(["📝 Single Contract Analysis", "⚖️ Contract Comparison"])

with tab_analysis:
    st.markdown("### Upload a contract for deep analysis")
    uploaded_file = st.file_uploader("Upload Contract (PDF)", type=["pdf"], key="single_upload")
    
    if uploaded_file and api_key:
        if st.button("Run Full Analysis", use_container_width=True, key="run_analysis"):
            with st.spinner("Extracting text, analyzing risks, obligations, and compliance..."):
                try:
                    raw_text = extract_text_from_pdf(uploaded_file.read())
                    if not raw_text.strip():
                        st.error("No text could be extracted.")
                    else:
                        analysis = extract_contract_entities(raw_text)
                        
                        st.success("Analysis Complete!")
                        
                        # 1. Entities
                        st.markdown("#### 1. Core Entities")
                        entities_df = pd.DataFrame(list(analysis.Entities.model_dump().items()), columns=["Entity", "Value"])
                        st.dataframe(entities_df, hide_index=True, use_container_width=True)
                        
                        col1, col2 = st.columns(2)
                        # 2. Risks
                        with col1:
                            st.markdown("#### 2. Risk Assessment")
                            if analysis.Risks:
                                risks_df = pd.DataFrame([r.model_dump() for r in analysis.Risks])
                                st.dataframe(risks_df, hide_index=True, use_container_width=True)
                            else:
                                st.info("No major risks identified.")
                        
                        # 3. Obligations
                        with col2:
                            st.markdown("#### 3. Obligations Tracking")
                            if analysis.Obligations:
                                obs_df = pd.DataFrame([o.model_dump() for o in analysis.Obligations])
                                st.dataframe(obs_df, hide_index=True, use_container_width=True)
                            else:
                                st.info("No specific obligations identified.")
                        
                        # 4. Clauses
                        st.markdown("#### 4. Clause Classification")
                        if analysis.Clauses:
                            clauses_df = pd.DataFrame([c.model_dump() for c in analysis.Clauses])
                            st.dataframe(clauses_df, hide_index=True, use_container_width=True)
                            
                        # 5. Compliance
                        st.markdown("#### 5. Compliance Check (Legal Best Practices)")
                        if analysis.Compliance:
                            comp_df = pd.DataFrame([c.model_dump() for c in analysis.Compliance])
                            st.dataframe(comp_df, hide_index=True, use_container_width=True)
                        
                        with st.expander("View Raw JSON Output"):
                            st.json(analysis.model_dump())

                except Exception as e:
                    st.error(f"Error: {e}")
                    st.text(traceback.format_exc())

with tab_compare:
    st.markdown("### Semantic Contract Comparison")
    st.markdown("Upload two versions of a contract to perform a semantic difference analysis.")
    
    colA, colB = st.columns(2)
    with colA:
        template_file = st.file_uploader("Upload Template / Original (PDF)", type=["pdf"], key="template_upload")
    with colB:
        target_file = st.file_uploader("Upload Target / Revised (PDF)", type=["pdf"], key="target_upload")
        
    if template_file and target_file and api_key:
        if st.button("Compare Contracts", use_container_width=True, key="run_compare"):
            with st.spinner("Analyzing semantic differences between documents..."):
                try:
                    template_text = extract_text_from_pdf(template_file.read())
                    target_text = extract_text_from_pdf(target_file.read())
                    
                    comparison = compare_contracts(target_text=target_text, template_text=template_text)
                    
                    st.success("Comparison Complete!")
                    st.markdown(f"**Summary of Changes:** {comparison.Summary}")
                    
                    st.markdown("#### Material Differences")
                    if comparison.Material_Differences:
                        diff_df = pd.DataFrame([d.model_dump() for d in comparison.Material_Differences])
                        st.dataframe(diff_df, hide_index=True, use_container_width=True)
                    else:
                        st.info("No material differences found.")
                        
                except Exception as e:
                    st.error(f"Error: {e}")
                    st.text(traceback.format_exc())

<h1 align="center">📄 Contract Analysis & Extraction Engine</h1>
<p align="center">
  <em>An enterprise-grade, LLM-powered document intelligence system for automated legal review.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B.svg" alt="Streamlit">
  <img src="https://img.shields.io/badge/Pydantic-Validation-e92063.svg" alt="Pydantic">
  <img src="https://img.shields.io/badge/LLM-Google_Gemini-4285F4.svg" alt="Gemini">
</p>

---

## 📖 Overview

Manual contract review is notoriously slow, expensive, and error-prone. Traditional Machine Learning (ML) workflows require massive annotated datasets, while simple Named Entity Recognition (NER) fails to capture semantic meaning, legal risks, or complex obligations.

This project implements an **LLM-as-a-Parser architecture**. By utilizing large language models (Google Gemini) combined with strictly nested schema validation (Pydantic), this engine extracts highly complex, structured insights from unstructured legal text with **zero model training required**.

It was built to prioritize clean, professional engineering architecture, rapid development, and production-ready deterministic outputs.

## ✨ Core Features

-  **Entity Extraction:** Automatically identifies parties, key dates, monetary amounts, and jurisdiction.
-  **Clause Classification:** Categorizes clauses by legal type and business importance.
-  **Risk Assessment Engine:** Analyzes contract language for unfavorable terms, outputting severity scores and actionable mitigation strategies.
-  **Obligation Tracking:** Extracts and monitors binding commitments and deadlines for all involved parties.
-  **Compliance Auditing:** Validates contract clauses against standard legal best practices.
-  **Semantic Contract Redlining:** Compares two contracts (e.g., a received draft vs. a company standard template) to identify material legal differences without relying on brittle text-diffing tools.

##  System Architecture

The system is built on a strict, modular three-layer architecture designed for maintainability and scalability:

```mermaid
graph TD
    A[Raw PDF Contract] -->|PyMuPDF| B(Parser Layer)
    B -->|Cleaned Text| C{Orchestration Layer}
    C <-->|Pydantic Schemas| D[Data Models]
    C <-->|Prompts & JSON Response| E((Gemini LLM API))
    C -->|Structured Insights| F[Streamlit UI Layer]
```

### Tech Stack Justification
*   **Google Gemini (Free Tier):** Chosen for its massive context window (allowing full contract ingestion without complex chunking/RAG) and excellent native JSON structured output capabilities.
*   **Pydantic:** Crucial for enforcing deterministic, strictly typed outputs from the LLM. It guarantees that the downstream application receives reliable, predictable data structures instead of raw text.
*   **PyMuPDF:** Selected for its high-speed text extraction and robust handling of complex PDF formatting.
*   **Streamlit:** Enables rapid, Python-native development of a professional, interactive user interface.

##  Getting Started

### Prerequisites
*   Python 3.9 or higher
*   A free [Google Gemini API Key](https://aistudio.google.com/)

### Installation

1.  **Clone the repository** (or navigate to the project directory):
    ```bash
    git clone https://github.com/yourusername/contract-analysis-engine.git
    cd contract-analysis-engine
    ```

2.  **Create a virtual environment (Recommended):**
    ```bash
    python -m venv venv
    
    # On macOS/Linux:
    source venv/bin/activate  
    
    # On Windows:
    venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### Usage

1.  **Launch the Streamlit application:**
    ```bash
    streamlit run app.py
    ```
2.  **Interact with the UI:**
    *   Open the provided local URL (usually `http://localhost:8501`) in your web browser.
    *   Enter your Gemini API key in the sidebar.
    *   **Tab 1 (Analysis):** Upload a single contract PDF to see entity extraction, risk assessment, and obligation tracking.
    *   **Tab 2 (Comparison):** Upload a Template PDF and a Target PDF to run a semantic redline comparison.

##  Project Structure

```text
├── app.py                # Streamlit UI & Presentation Layer
├── llm_client.py         # LLM orchestration, prompting, and structured output handling
├── models.py             # Pydantic schemas defining the strict data structures
├── parser.py             # PDF text extraction and regex cleanup utilities
├── requirements.txt      # Project dependencies
└── README.md             # Project documentation
```

##  What I Learned

Building this project solidified my understanding of modern AI engineering patterns:
*   **LLM Determinism:** Moving beyond basic chat interfaces to use LLMs as reliable data-transformation engines via strict JSON schemas.
*   **Context Window Optimization:** Managing large documents effectively within API constraints.
*   **Modular Architecture:** Keeping UI, extraction logic, and data models strictly separated (PEP-8 compliant).

##  Contact & Portfolio

Created by **Aditya** – Undergraduate Student. 

*   **[LinkedIn](https://linkedin.com/in/aditya-atreya-51336331b)** 
*   **[Github](https://github.com/AdiAce4u)** 

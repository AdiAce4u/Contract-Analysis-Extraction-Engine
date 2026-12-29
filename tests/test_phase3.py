"""Unit tests covering every Phase 3 review, guardrail, token, daily-limit, and version rule."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import pymupdf

from src import config
from src.cache import PipelineCache
from src.ingestion.profiler import profile_pdf
from src.llm.client import (
    DailyLimitError,
    LLMResult,
    _call_gemini,
    _call_groq,
    _classify_exception,
)
from src.models import (
    ChunkFieldExtraction,
    FieldRecord,
    NormalizedDocument,
    PageText,
)
from src.pipeline.analysis import run_analysis_pipeline
from src.pipeline.validator import (
    check_value_supported_by_quote,
    evaluate_field_review,
    locate_quote_with_offsets,
)


def _make_scanned_pdf(num_pages: int = 1) -> bytes:
    doc = pymupdf.open()
    arr = np.full((350, 260), 255, dtype=np.uint8)
    arr[60:66, 25:235] = 0
    arr[120:126, 25:200] = 0
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    img_bytes = buf.getvalue()
    for _ in range(num_pages):
        sp = doc.new_page()
        sp.insert_image(pymupdf.Rect(10, 10, 585, 830), stream=img_bytes)
    out = doc.tobytes()
    doc.close()
    return out


class TestPhase3ValidationAndReview(unittest.TestCase):
    def test_exact_normalized_and_fuzzy_offsets(self) -> None:
        doc = NormalizedDocument(
            pages=[
                PageText(
                    page_number=1,
                    text="Effective Date:   January 1, 2026.\nPayment due in 30 days.",
                    raw_text="Effective Date:   January 1, 2026.\nPayment due in 30 days.",
                )
            ],
            full_text="Effective Date:   January 1, 2026.\nPayment due in 30 days.",
        )

        # Exact verbatim match returns exact char offsets
        ok, meth, score, pg, s, e = locate_quote_with_offsets("Payment due in 30 days.", doc, hint_page=1)
        self.assertTrue(ok)
        self.assertEqual(meth, "exact")
        self.assertEqual(pg, 1)
        self.assertEqual(doc.pages[0].text[s:e], "Payment due in 30 days.")

        # Whitespace-only normalized match returns mapped offsets and counts as verbatim
        ok2, meth2, _, pg2, s2, e2 = locate_quote_with_offsets("Effective Date: January 1, 2026.", doc, hint_page=1)
        self.assertTrue(ok2)
        self.assertEqual(meth2, "normalized")
        self.assertEqual(pg2, 1)
        self.assertIn("January 1, 2026", doc.pages[0].text[s2:e2])

        # Punctuation-stripped / OCR-tolerant match is now FUZZY (never auto-accepted!)
        ok3, meth3, _, _, _, _ = locate_quote_with_offsets("Payment due in 30 days", doc, hint_page=1)
        self.assertTrue(ok3)  # exact substring without trailing period
        ok4, meth4, _, _, _, _ = locate_quote_with_offsets("Payment, due in 30-days!", doc, hint_page=1)
        self.assertFalse(ok4)
        self.assertEqual(meth4, "fuzzy")

    def test_value_supported_and_derived_date_detection(self) -> None:
        # Exact date supported
        self.assertEqual(
            check_value_supported_by_quote(
                "effective_date", "date", "January 1, 2026", "Effective as of January 1, 2026."
            ),
            (True, False, None),
        )
        # Calculated expiry date NOT in quote while quote states a term -> derived!
        sup, drv, rsn = check_value_supported_by_quote(
            "expiry_or_term", "date", "7/20/2014", "commence January 20, 2014 for six (6) months"
        )
        self.assertFalse(sup)
        self.assertTrue(drv)
        self.assertEqual(rsn, "derived_calculated_date")

        # Indirect date reference ("the date and year first above written") -> derived / needs_review
        sup_ind, drv_ind, rsn_ind = check_value_supported_by_quote(
            "effective_date",
            "date",
            "the date and year first above written",
            "Effective as of the date and year first above written.",
        )
        self.assertFalse(sup_ind)
        self.assertTrue(drv_ind)
        self.assertEqual(rsn_ind, "indirect_date_reference")

        # Party supported vs unsupported
        self.assertEqual(
            check_value_supported_by_quote("parties", "entity_list", "Acme Corp", "Acme Corp., a Delaware corp"),
            (True, False, None),
        )
        self.assertEqual(
            check_value_supported_by_quote("parties", "entity_list", "Phantom LLC", "Acme Corp., a Delaware corp"),
            (False, False, "value_not_supported_by_quote"),
        )

        # Governing law supported vs unsupported
        self.assertEqual(
            check_value_supported_by_quote("governing_law", "jurisdiction", "Delaware", "laws of the State of Delaware"),
            (True, False, None),
        )
        self.assertEqual(
            check_value_supported_by_quote("governing_law", "jurisdiction", "New York", "laws of the State of Delaware"),
            (False, False, "value_not_supported_by_quote"),
        )

        # Clause numeric value mismatch rejected
        self.assertEqual(
            check_value_supported_by_quote("cap_on_liability", "clause_spans", "Cap of $500,000", "liability capped at $100,000"),
            (False, False, "value_not_supported_by_quote"),
        )

    def test_auto_accept_gate_and_confidence_bands(self) -> None:
        # All pass -> auto_accepted / high
        self.assertEqual(
            evaluate_field_review(
                status="found",
                quote_match_method="exact",
                value_supported=True,
                is_derived_value=False,
                full_coverage=True,
            ),
            ("auto_accepted", "high", []),
        )
        # Fuzzy quote -> needs_review / medium
        st, band, rsn = evaluate_field_review(
            status="found",
            quote_match_method="fuzzy",
            value_supported=True,
            is_derived_value=False,
            full_coverage=True,
        )
        self.assertEqual((st, band), ("needs_review", "medium"))
        self.assertIn("fuzzy_quote_match", rsn)

        # Derived date -> needs_review / medium
        st2, band2, rsn2 = evaluate_field_review(
            status="found",
            quote_match_method="exact",
            value_supported=False,
            is_derived_value=True,
            full_coverage=True,
            support_reason="derived_calculated_date",
        )
        self.assertEqual((st2, band2), ("needs_review", "medium"))
        self.assertIn("derived_calculated_date", rsn2)

        # Conflict -> needs_review / low
        st3, band3, rsn3 = evaluate_field_review(
            status="conflict",
            quote_match_method="exact",
            value_supported=True,
            is_derived_value=False,
            full_coverage=True,
        )
        self.assertEqual((st3, band3), ("needs_review", "low"))
        self.assertIn("conflict_across_chunks", rsn3)

        # not_found -> needs_review / low
        st4, band4, rsn4 = evaluate_field_review(
            status="not_found",
            quote_match_method=None,
            value_supported=None,
            is_derived_value=False,
            full_coverage=True,
        )
        self.assertEqual((st4, band4), ("needs_review", "low"))
        self.assertIn("field_not_found", rsn4)

        # Incomplete coverage blocks auto-accept even with exact quote
        st5, band5, rsn5 = evaluate_field_review(
            status="found",
            quote_match_method="exact",
            value_supported=True,
            is_derived_value=False,
            full_coverage=False,
        )
        self.assertEqual((st5, band5), ("needs_review", "medium"))
        self.assertIn("incomplete_coverage", rsn5)

        # v2.0.0 policy: parties ALWAYS needs review even when all checks pass
        st6, band6, rsn6 = evaluate_field_review(
            status="found",
            quote_match_method="exact",
            value_supported=True,
            is_derived_value=False,
            full_coverage=True,
            field_id="parties",
            field_group="core",
        )
        self.assertEqual((st6, band6), ("needs_review", "medium"))
        self.assertIn("parties_always_review", rsn6)

        # v2.0.0 policy: clause fields ALWAYS need review even when all checks pass
        st7, band7, rsn7 = evaluate_field_review(
            status="found",
            quote_match_method="exact",
            value_supported=True,
            is_derived_value=False,
            full_coverage=True,
            field_id="anti_assignment",
            field_group="clause",
        )
        self.assertEqual((st7, band7), ("needs_review", "medium"))
        self.assertIn("clause_always_review", rsn7)

        # Single-value core field still auto-accepts when all checks pass
        st8, band8, rsn8 = evaluate_field_review(
            status="found",
            quote_match_method="exact",
            value_supported=True,
            is_derived_value=False,
            full_coverage=True,
            field_id="governing_law",
            field_group="core",
        )
        self.assertEqual((st8, band8, rsn8), ("auto_accepted", "high", []))


class TestPhase3GuardrailsTokensAndVersions(unittest.TestCase):
    def test_pdf_guardrails_reject_oversized_corrupt_encrypted_and_toomanypages(self) -> None:
        # Empty
        with self.assertRaisesRegex(ValueError, "empty"):
            profile_pdf(b"")

        # Oversized (> 25 MB)
        with patch.object(config, "MAX_PDF_BYTES", 100):
            with self.assertRaisesRegex(ValueError, "too large"):
                profile_pdf(b"%PDF-1.4" + b"0" * 200)

        # Corrupt bytes
        with self.assertRaisesRegex(ValueError, "corrupt"):
            profile_pdf(b"not a pdf at all")

        # Too many pages (> 200)
        doc = pymupdf.open()
        for _ in range(3):
            doc.new_page()
        three_page_pdf = doc.tobytes()
        doc.close()
        with patch.object(config, "MAX_PDF_PAGES", 2):
            with self.assertRaisesRegex(ValueError, "exceeding the 2-page limit"):
                profile_pdf(three_page_pdf)

        # Encrypted PDF
        enc_doc = pymupdf.open()
        enc_doc.new_page().insert_text((50, 50), "Secret")
        enc_bytes = enc_doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner123",
            user_pw="user123",
        )
        enc_doc.close()
        with self.assertRaisesRegex(ValueError, "encrypted"):
            profile_pdf(enc_bytes)

    def test_fully_scanned_pdf_rejected_with_readable_reason(self) -> None:
        pdf = _make_scanned_pdf(num_pages=2)
        with tempfile.TemporaryDirectory() as td:
            res = run_analysis_pipeline(
                pdf, api_key="dummy", provider="gemini", cache=PipelineCache(td)
            )
        self.assertEqual(res.status, "FAILED")
        self.assertIn("fully scanned", (res.error_summary or "").lower())
        self.assertEqual(res.unread_pages, [1, 2])
        self.assertEqual(res.prompt_version, config.PROMPT_VERSION)
        self.assertEqual(res.schema_version, config.SCHEMA_VERSION)
        self.assertEqual(res.parser_version, config.PARSER_VERSION)
        self.assertEqual(res.chunker_version, config.CHUNKER_VERSION)

    def test_actual_token_usage_and_daily_limit_classification(self) -> None:
        # Gemini actual usage metadata
        fake_gem_resp = SimpleNamespace(
            model_version="gemini-3.5-flash-lite",
            usage_metadata=SimpleNamespace(
                prompt_token_count=123,
                candidates_token_count=45,
                total_token_count=168,
            ),
            candidates=[SimpleNamespace(finish_reason="FinishReason.STOP")],
            text='{"fields": []}',
        )
        fake_client = SimpleNamespace(
            models=SimpleNamespace(generate_content=lambda **kw: fake_gem_resp)
        )
        with patch("src.llm.client.get_gemini_client", return_value=fake_client):
            parsed, ver, usage = _call_gemini("p", ChunkFieldExtraction, "k", config.GEMINI_MODEL, "sys")
        self.assertEqual(ver, "gemini-3.5-flash-lite")
        self.assertEqual(usage, {"input_tokens": 123, "output_tokens": 45, "total_tokens": 168})

        # Groq daily limit classified as non-retryable DailyLimitError
        fake_groq_429 = SimpleNamespace(
            ok=False,
            status_code=429,
            reason="Too Many Requests",
            text='{"error":{"message":"Rate limit reached: tokens per day (TPD) exceeded"}}',
            headers={},
        )
        with patch("src.llm.client.requests.post", return_value=fake_groq_429):
            with self.assertRaises(DailyLimitError):
                _call_groq("p", ChunkFieldExtraction, "k", config.GROQ_MODEL, "sys")

        # Gemini daily quota classified as DailyLimitError
        err = _classify_exception(RuntimeError("429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel"))
        self.assertIsInstance(err, DailyLimitError)
        self.assertFalse(err.retryable)

    def test_partly_scanned_pdf_marked_partial_with_unread_pages(self) -> None:
        doc = pymupdf.open()
        doc.new_page().insert_textbox(
            pymupdf.Rect(50, 50, 560, 760),
            "Section 1.1\nGoverning Law: State of Delaware. " * 3,
            fontsize=10,
        )
        arr = np.full((350, 260), 255, dtype=np.uint8)
        arr[60:66, 25:235] = 0
        arr[120:126, 25:200] = 0
        buf = io.BytesIO()
        Image.fromarray(arr, mode="L").save(buf, format="PNG")
        doc.new_page().insert_image(pymupdf.Rect(10, 10, 585, 830), stream=buf.getvalue())
        pdf = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as td:
            with patch("src.pipeline.analysis.generate_structured") as mock_gen:
                mock_gen.return_value = LLMResult(
                    data=ChunkFieldExtraction(
                        fields=[
                            FieldRecord(
                                field_id="governing_law",
                                status="found",
                                value="Delaware",
                                quote="Governing Law: State of Delaware.",
                                page=1,
                            )
                        ]
                    ),
                    provider="gemini",
                    requested_model=config.GEMINI_MODEL,
                    model_version="gemini-3.5-flash-lite",
                    actual_input_tokens=50,
                    actual_output_tokens=20,
                    actual_total_tokens=70,
                )
                res = run_analysis_pipeline(pdf, api_key="k", provider="gemini", cache=PipelineCache(td))
        self.assertEqual(res.status, "PARTIALLY_COMPLETED")
        self.assertFalse(res.is_complete)
        self.assertEqual(res.unread_pages, [2])
        self.assertEqual(res.coverage.unread_pages, [2])
        self.assertEqual(res.field_results["governing_law"].review_status, "needs_review")
        self.assertIn("incomplete_coverage", res.field_results["governing_law"].review_reasons)
        self.assertEqual(res.field_results["insurance"].status, "failed")

    def test_versions_present_in_results_and_export_bundle(self) -> None:
        doc = pymupdf.open()
        doc.new_page().insert_textbox(
            pymupdf.Rect(50, 50, 560, 760),
            "Governing Law: State of Delaware. " * 3,
            fontsize=10,
        )
        pdf = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as td:
            with patch("src.pipeline.analysis.generate_structured") as mock_gen:
                mock_gen.return_value = LLMResult(
                    data=ChunkFieldExtraction(
                        fields=[
                            FieldRecord(
                                field_id="governing_law",
                                status="found",
                                value="Delaware",
                                quote="Governing Law: State of Delaware.",
                                page=1,
                            )
                        ]
                    ),
                    provider="gemini",
                    requested_model=config.GEMINI_MODEL,
                    model_version="gemini-3.5-flash-lite-001",
                    actual_input_tokens=40,
                    actual_output_tokens=15,
                    actual_total_tokens=55,
                )
                res = run_analysis_pipeline(pdf, api_key="k", provider="gemini", cache=PipelineCache(td))

        self.assertEqual(res.requested_model, config.GEMINI_MODEL)
        self.assertEqual(res.reported_models, ["gemini-3.5-flash-lite-001"])
        self.assertEqual(res.prompt_version, config.PROMPT_VERSION)
        self.assertEqual(res.schema_version, config.SCHEMA_VERSION)
        self.assertEqual(res.parser_version, config.PARSER_VERSION)
        self.assertEqual(res.chunker_version, config.CHUNKER_VERSION)
        self.assertEqual(res.actual_total_tokens, 55)
        self.assertEqual(res.field_results["governing_law"].review_status, "auto_accepted")

        # Verify app.py export bundle includes all 5 version fields
        app_src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
        for key in ('"reported_models"', '"prompt_version"', '"schema_version"', '"parser_version"', '"chunker_version"'):
            self.assertIn(key, app_src)

    def test_not_found_vs_failed_explicit(self) -> None:
        doc = pymupdf.open()
        doc.new_page().insert_textbox(
            pymupdf.Rect(50, 50, 560, 760),
            "Governing Law: State of Delaware. " * 3,
            fontsize=10,
        )
        pdf = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as td:
            with patch("src.pipeline.analysis.generate_structured") as mock_gen:
                mock_gen.return_value = LLMResult(
                    data=ChunkFieldExtraction(fields=[]),
                    provider="gemini",
                    requested_model=config.GEMINI_MODEL,
                    model_version="gemini-3.5-flash-lite",
                )
                ok_res = run_analysis_pipeline(pdf, api_key="k", provider="gemini", cache=PipelineCache(td))
            self.assertEqual(ok_res.status, "COMPLETED")
            self.assertEqual(ok_res.field_results["insurance"].status, "not_found")
            self.assertEqual(ok_res.field_results["insurance"].review_status, "needs_review")

        with tempfile.TemporaryDirectory() as td2:
            with patch("src.pipeline.analysis.generate_structured", side_effect=RuntimeError("boom")):
                fail_res = run_analysis_pipeline(pdf, api_key="k", provider="gemini", cache=PipelineCache(td2))
            self.assertEqual(fail_res.status, "FAILED")
            self.assertEqual(fail_res.field_results["insurance"].status, "failed")
            self.assertEqual(fail_res.field_results["insurance"].review_status, "failed")

    def test_every_document_ends_in_defined_status_with_readable_reason(self) -> None:
        defined = {"COMPLETED", "PARTIALLY_COMPLETED", "FAILED"}
        # Blank PDF
        blank_doc = pymupdf.open()
        blank_doc.new_page()
        blank_pdf = blank_doc.tobytes()
        blank_doc.close()
        with tempfile.TemporaryDirectory() as td:
            r_blank = run_analysis_pipeline(blank_pdf, api_key="k", provider="gemini", cache=PipelineCache(td))
        self.assertIn(r_blank.status, defined)
        self.assertEqual(r_blank.status, "FAILED")
        self.assertTrue(r_blank.error_summary and len(r_blank.error_summary) > 10)

        # Fully scanned PDF
        with tempfile.TemporaryDirectory() as td:
            r_scan = run_analysis_pipeline(_make_scanned_pdf(1), api_key="k", provider="gemini", cache=PipelineCache(td))
        self.assertIn(r_scan.status, defined)
        self.assertEqual(r_scan.status, "FAILED")
        self.assertTrue(r_scan.error_summary and "scanned" in r_scan.error_summary.lower())

        # Valid digital PDF with chunk error
        good_doc = pymupdf.open()
        good_doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 560, 760), "Agreement text. " * 10, fontsize=10)
        good_pdf = good_doc.tobytes()
        good_doc.close()
        with tempfile.TemporaryDirectory() as td:
            with patch("src.pipeline.analysis.generate_structured", side_effect=RuntimeError("provider outage")):
                r_err = run_analysis_pipeline(good_pdf, api_key="k", provider="gemini", cache=PipelineCache(td))
        self.assertIn(r_err.status, defined)
        self.assertEqual(r_err.status, "FAILED")
        self.assertTrue(r_err.failed_chunk_errors)

    def test_no_api_key_in_logs_cache_or_exports(self) -> None:
        sentinel_key = "TEST_SECRET_KEY_NEVER_LEAK_9876543210"
        doc = pymupdf.open()
        doc.new_page().insert_textbox(
            pymupdf.Rect(50, 50, 560, 760),
            "Governing Law: State of Delaware. " * 3,
            fontsize=10,
        )
        pdf = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as td:
            cache = PipelineCache(td)
            with self.assertLogs("src", level="INFO") as log_cm:
                with patch("src.pipeline.analysis.generate_structured") as mock_gen:
                    mock_gen.return_value = LLMResult(
                        data=ChunkFieldExtraction(
                            fields=[
                                FieldRecord(
                                    field_id="governing_law",
                                    status="found",
                                    value="Delaware",
                                    quote="Governing Law: State of Delaware.",
                                    page=1,
                                )
                            ]
                        ),
                        provider="gemini",
                        requested_model=config.GEMINI_MODEL,
                        model_version="gemini-3.5-flash-lite",
                    )
                    res = run_analysis_pipeline(pdf, api_key=sentinel_key, provider="gemini", cache=cache)

            # 1. Check logs
            joined_logs = "\n".join(log_cm.output)
            self.assertNotIn(sentinel_key, joined_logs)

            # 2. Check serialized result / export payload
            res_json = res.model_dump_json()
            self.assertNotIn(sentinel_key, res_json)

            # 3. Check raw SQLite cache file contents
            db_bytes = (Path(td) / "pipeline_cache.sqlite3").read_bytes()
            self.assertNotIn(sentinel_key.encode("utf-8"), db_bytes)

    def test_review_store_isolated_from_pipeline_cache(self) -> None:
        from src.review_store import ReviewStore

        with tempfile.TemporaryDirectory() as td:
            cache = PipelineCache(td)
            store = ReviewStore(td)
            self.assertNotEqual(cache.db_path, store.db_path)

            cache.set("k1", level="chunk", file_sha256="abc123", payload={"ok": True})
            store.save_decision(
                doc_sha256="abc123",
                field_id="governing_law",
                decision="corrected",
                corrected_value="New York",
                reviewer_note="Verified from Amendment 1",
                original_value="Delaware",
                original_review_status="needs_review",
            )
            # Clearing pipeline cache MUST NOT remove human review decisions
            cache.delete_for_file("abc123")
            self.assertIsNone(cache.get("k1"))
            saved = store.get_for_document("abc123")
            self.assertEqual(saved["governing_law"]["decision"], "corrected")
            self.assertEqual(saved["governing_law"]["corrected_value"], "New York")

    def test_page_number_only_page_marked_blank_after_normalization(self) -> None:
        from src.ingestion.normalizer import normalize_document

        pages = [
            PageText(page_number=1, text="Body clause text here.", raw_text="Body clause text here.", extraction_method="pymupdf_text"),
            PageText(page_number=2, text="11", raw_text="11", extraction_method="pymupdf_text", is_blank=False),
        ]
        norm = normalize_document(pages)
        self.assertFalse(norm.pages[0].is_blank)
        self.assertEqual(norm.pages[1].text, "")
        self.assertTrue(norm.pages[1].is_blank)

    def test_pdf_highlighter_handles_smart_quotes_and_short_queries(self) -> None:
        from src.ui.pdf_viewer import render_pdf_page_with_highlights

        doc = pymupdf.open()
        doc.new_page().insert_textbox(
            pymupdf.Rect(50, 50, 560, 760),
            'The term "Initial Term" - 30 days. State of NY.',
            fontsize=11,
        )
        pdf = doc.tobytes()
        doc.close()

        # Curly quotes & en-dash should match straight quotes / dash on PDF
        _png, total, count = render_pdf_page_with_highlights(
            pdf, 1, highlight_query="The term \u201cInitial Term\u201d \u2013 30 days", dpi=36
        )
        self.assertEqual(total, 1)
        self.assertGreater(count, 0)

        # Short 2-char query ("NY") should also highlight
        _png2, _tot2, count2 = render_pdf_page_with_highlights(pdf, 1, highlight_query="NY", dpi=36)
        self.assertGreater(count2, 0)

        # Full / partial / none highlight mode reporting
        from src.ui.pdf_viewer import render_pdf_page_with_highlight_status

        _p_full, _t_f, c_full, m_full = render_pdf_page_with_highlight_status(
            pdf, 1, highlight_query='The term "Initial Term" - 30 days.', dpi=36
        )
        self.assertEqual(m_full, "full")
        self.assertGreater(c_full, 0)

        long_prefix = 'The term "Initial Term" - 30 days. State of NY. '
        _p_part, _t_p, c_part, m_part = render_pdf_page_with_highlight_status(
            pdf, 1, highlight_query=long_prefix + "EXTRA NONEXISTENT TAIL WORDS FOR PARTIAL CHECK", dpi=36
        )
        self.assertEqual(m_part, "partial")
        self.assertGreater(c_part, 0)

        _p_none, _t_n, c_none, m_none = render_pdf_page_with_highlight_status(
            pdf, 1, highlight_query="completely absent string xyz", dpi=36
        )
        self.assertEqual((c_none, m_none), (0, "none"))

    def test_validator_matched_page_propagates_to_individual_spans(self) -> None:
        doc = pymupdf.open()
        for pno in range(1, 5):
            page = doc.new_page()
            body = f"Page {pno} filler text. " * 20
            if pno == 4:
                body += " Governing Law: State of Delaware."
            page.insert_textbox(pymupdf.Rect(50, 50, 560, 760), body, fontsize=10)
        pdf = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as td:
            with patch("src.pipeline.analysis.generate_structured") as mock_gen:
                mock_gen.return_value = LLMResult(
                    data=ChunkFieldExtraction(
                        fields=[
                            FieldRecord(
                                field_id="governing_law",
                                status="found",
                                value="Delaware",
                                quote="Governing Law: State of Delaware.",
                                page=1,  # Deliberately wrong LLM page guess!
                            )
                        ]
                    ),
                    provider="gemini",
                    requested_model=config.GEMINI_MODEL,
                    model_version="gemini-3.5-flash-lite",
                )
                res = run_analysis_pipeline(pdf, api_key="k", provider="gemini", cache=PipelineCache(td))
        fr = res.field_results["governing_law"]
        self.assertEqual(fr.page, 4)
        self.assertEqual(fr.spans[0].page, 4)

    def test_daily_limit_stops_saves_progress_and_allows_resume(self) -> None:
        doc = pymupdf.open()
        for i in range(1, 5):
            page = doc.new_page()
            page.insert_textbox(
                pymupdf.Rect(50, 50, 560, 760),
                f"ARTICLE {i}\nGoverning Law: State of Delaware.\n" + (f"Party A agrees to perform clause {i} within 30 days. " * 60),
                fontsize=9,
            )
        pdf = doc.tobytes()
        doc.close()

        with tempfile.TemporaryDirectory() as td:
            cache = PipelineCache(td)
            calls = {"n": 0}

            def _hit_daily_limit(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise DailyLimitError("tokens per day exceeded")
                return LLMResult(
                    data=ChunkFieldExtraction(
                        fields=[
                            FieldRecord(
                                field_id="governing_law",
                                status="found",
                                value="Delaware",
                                quote="Governing Law: State of Delaware.",
                                page=1,
                            )
                        ]
                    ),
                    provider="groq",
                    requested_model=config.GROQ_MODEL,
                    model_version="openai/gpt-oss-120b",
                    actual_input_tokens=100,
                    actual_output_tokens=20,
                    actual_total_tokens=120,
                )

            with patch("src.pipeline.analysis.generate_structured", side_effect=_hit_daily_limit):
                r1 = run_analysis_pipeline(pdf, api_key="k", provider="groq", max_concurrency=1, cache=cache)

            self.assertEqual(r1.status, "PARTIALLY_COMPLETED")
            self.assertEqual(r1.stopped_reason, "daily_limit")
            self.assertEqual(r1.successful_chunks, 1)
            self.assertEqual(r1.actual_total_tokens, 120)
            self.assertEqual(calls["n"], 2)  # Stopped immediately on chunk 2!
            self.assertEqual(r1.field_results["effective_date"].status, "failed")
            self.assertEqual(r1.field_results["governing_law"].review_status, "needs_review")
            self.assertIn("incomplete_coverage", r1.field_results["governing_law"].review_reasons)

            # Resume: chunk 1 comes from cache; only remaining chunks run!
            resume_calls = {"n": 0}

            def _finish(*args, **kwargs):
                resume_calls["n"] += 1
                return LLMResult(
                    data=ChunkFieldExtraction(fields=[]),
                    provider="groq",
                    requested_model=config.GROQ_MODEL,
                    model_version="openai/gpt-oss-120b",
                    actual_input_tokens=80,
                    actual_output_tokens=10,
                    actual_total_tokens=90,
                )

            with patch("src.pipeline.analysis.generate_structured", side_effect=_finish):
                r2 = run_analysis_pipeline(pdf, api_key="k", provider="groq", max_concurrency=1, cache=cache)

            self.assertEqual(r2.status, "COMPLETED")
            self.assertIsNone(r2.stopped_reason)
            self.assertEqual(r2.cache_hits, 2)  # doc cache + chunk 1 cache
            self.assertEqual(resume_calls["n"], r2.total_chunks - 1)
            self.assertEqual(r2.field_results["governing_law"].review_status, "auto_accepted")
            self.assertEqual(r2.field_results["governing_law"].confidence_band, "high")
            self.assertEqual(r2.prompt_version, config.PROMPT_VERSION)


if __name__ == "__main__":
    unittest.main()

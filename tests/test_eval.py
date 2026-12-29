"""Unit tests for src/fields.py and the eval/ harness (split, scorer, baseline, runner)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from src.fields import (
    ALL_FIELD_IDS,
    CLAUSE_FIELDS,
    CORE_FIELDS,
    FIELDS,
    FIELDS_BY_ID,
    MIN_TRAIN_PREVALENCE_THRESHOLD,
    get_field,
)
from src.llm import client as llm_client
from eval.baseline import (
    BASELINE_SCHEMA,
    compute_single_call_char_limit,
    run_baseline_on_text,
    split_plain_chunks,
)
from eval.runner import load_jsonl_checkpoint, select_titles
from eval.scorer import (
    extract_durations,
    match_span_pair,
    normalize_text,
    parse_date_value,
    quote_is_grounded,
    score_core_value,
    score_field_instance,
    score_run,
    split_party_names,
    token_f1,
)
from eval.split import create_split


class TestFieldsRegistry(unittest.TestCase):
    def test_expected_field_counts_and_uniqueness(self) -> None:
        self.assertEqual(len(CORE_FIELDS), 5)
        self.assertEqual(len(CLAUSE_FIELDS), 10)
        self.assertEqual(len(FIELDS), 15)
        self.assertEqual(len(set(ALL_FIELD_IDS)), 15)
        cuad_labels = [f.cuad_label for f in FIELDS]
        self.assertEqual(len(set(cuad_labels)), 15)

    def test_all_fields_meet_train_prevalence_threshold(self) -> None:
        for spec in FIELDS:
            self.assertGreaterEqual(
                spec.train_prevalence,
                MIN_TRAIN_PREVALENCE_THRESHOLD,
                msg=f"{spec.id} below threshold: {spec.train_prevalence:.3f}",
            )
            self.assertTrue(spec.definition.strip())
            self.assertEqual(get_field(spec.id), spec)


class TestSplitAndCheckpoint(unittest.TestCase):
    def test_create_split_is_deterministic_and_disjoint(self) -> None:
        fake_cuad = {
            "version": "1",
            "data": [{"title": f"Doc_{i:03d}", "paragraphs": []} for i in range(20)],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cuad_path = tmp / "cuad.json"
            s1_path = tmp / "s1.json"
            s2_path = tmp / "s2.json"
            cuad_path.write_text(json.dumps(fake_cuad), encoding="utf-8")

            s1 = create_split(cuad_path, s1_path, seed=42, official_test_titles_path=None)
            s2 = create_split(cuad_path, s2_path, seed=42, official_test_titles_path=None)
            self.assertEqual(s1["train"], s2["train"])
            self.assertEqual(s1["val"], s2["val"])
            self.assertEqual(s1["test"], s2["test"])

            tr, va, te = set(s1["train"]), set(s1["val"]), set(s1["test"])
            self.assertEqual(len(tr) + len(va) + len(te), 20)
            self.assertFalse(tr & va)
            self.assertFalse(tr & te)
            self.assertFalse(va & te)

            sample = select_titles("train", limit=5, sample_seed=7, splits_path=s1_path)
            self.assertEqual(len(sample), 5)
            self.assertTrue(set(sample).issubset(tr))

            # Official test titles override
            off_path = tmp / "official.json"
            off_titles = [f"Doc_{i:03d}" for i in range(4)]
            off_path.write_text(json.dumps({"titles": off_titles}), encoding="utf-8")
            s3 = create_split(cuad_path, tmp / "s3.json", seed=42, official_test_titles_path=off_path)
            self.assertEqual(s3["test"], sorted(off_titles))
            self.assertFalse(set(s3["train"]) & set(off_titles))
            self.assertFalse(set(s3["val"]) & set(off_titles))

    def test_checkpoint_loads_only_ok_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "run.jsonl"
            ckpt.write_text(
                "\n".join([
                    json.dumps({"title": "A", "status": "ok", "pipeline_status": "COMPLETED", "predictions": {}}),
                    json.dumps({"title": "B", "status": "error", "pipeline_status": "FAILED", "error": "boom"}),
                    json.dumps({"title": "C", "status": "ok", "pipeline_status": "PARTIALLY_COMPLETED", "predictions": {}}),
                ]) + "\n",
                encoding="utf-8",
            )
            loaded_base = load_jsonl_checkpoint(ckpt, mode="baseline")
            self.assertEqual(sorted(loaded_base.keys()), ["A", "C"])
            loaded_pipe = load_jsonl_checkpoint(ckpt, mode="pipeline")
            self.assertEqual(list(loaded_pipe.keys()), ["A"])


class TestScorerMatchingRules(unittest.TestCase):
    def test_normalization_and_exact_match(self) -> None:
        self.assertEqual(
            normalize_text("  “Acme\n  Corp.”; "),
            "acme corp",
        )
        res = match_span_pair("“Delaware”", "Delaware.", FIELDS_BY_ID["governing_law"])
        self.assertEqual(res.tier, "exact")
        self.assertEqual(res.f1, 1.0)

    def test_clause_numeric_change_blocked(self) -> None:
        pred = "Either party may terminate upon 60 days prior written notice to the other party."
        gold = "Either party may terminate upon 30 days prior written notice to the other party."
        res = match_span_pair(pred, gold, FIELDS_BY_ID["termination_for_convenience"])
        self.assertEqual(res.tier, "no_match")
        self.assertTrue(res.numeric_conflict)
        self.assertEqual(res.reason, "numeric_mismatch")

    def test_date_mismatch_blocked(self) -> None:
        res = match_span_pair(
            "January 15, 2021",
            "January 15, 2020",
            FIELDS_BY_ID["effective_date"],
        )
        self.assertEqual(res.tier, "no_match")
        self.assertTrue(res.numeric_conflict)

    def test_jurisdiction_mismatch_blocked_despite_boilerplate(self) -> None:
        pred = "This Agreement shall be governed by and construed in accordance with the laws of the State of New York."
        gold = "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware."
        res = match_span_pair(pred, gold, FIELDS_BY_ID["governing_law"])
        self.assertEqual(res.tier, "no_match")
        self.assertEqual(res.reason, "jurisdiction_mismatch")

    def test_jurisdiction_exact_token_passes_strict(self) -> None:
        pred = "Delaware"
        gold = "laws of the State of Delaware"
        res = match_span_pair(pred, gold, FIELDS_BY_ID["governing_law"])
        self.assertEqual(res.tier, "strict")

    def test_quote_grounding(self) -> None:
        src = "Payment is due within   thirty (30) days of receipt."
        self.assertTrue(quote_is_grounded("within thirty (30) days", src))
        self.assertFalse(quote_is_grounded("within sixty (60) days", src))

    def test_token_f1_and_score_run_aggregation(self) -> None:
        f1, p, r = token_f1("Acme Inc", "Acme Inc. and Beta LLC")
        self.assertAlmostEqual(r, 0.4, places=3)
        self.assertAlmostEqual(p, 1.0, places=3)
        self.assertGreater(f1, 0.5)

        gold = {
            "Doc1": {fid: [] for fid in ALL_FIELD_IDS},
            "Doc2": {fid: [] for fid in ALL_FIELD_IDS},
        }
        gold["Doc1"]["governing_law"] = ["Delaware"]
        gold["Doc1"]["parties"] = ["Acme Corp"]
        records = [
            {
                "title": "Doc1",
                "status": "ok",
                "predictions": {
                    **{fid: [] for fid in ALL_FIELD_IDS},
                    "governing_law": ["State of Delaware"],
                    "parties": ["Acme Corp"],
                },
            },
            {
                "title": "Doc2",
                "status": "error",
                "predictions": {},
            },
        ]
        summary = score_run(records, gold, {"Doc1": "The State of Delaware. Acme Corp."})
        agg = summary["aggregate"]
        self.assertEqual(agg["scored_docs"], 1)
        self.assertEqual(agg["error_docs_count"], 1)
        self.assertEqual(agg["error_docs"], ["Doc2"])
        self.assertEqual(agg["micro_presence_f1"], 1.0)
        self.assertEqual(agg["doc_strict_recall"], 1.0)
        self.assertEqual(agg["grounded_quote_rate"], 1.0)

        inst = score_field_instance(
            ["60 days notice to terminate"],
            ["30 days notice to terminate"],
            FIELDS_BY_ID["termination_for_convenience"],
        )
        self.assertEqual(inst["numeric_conflicts"], 1)
        self.assertFalse(inst["doc_partial_hit"])


    def test_core_value_scoring_master_clauses(self) -> None:
        self.assertEqual(parse_date_value("5/8/14"), (2014, 5, 8))
        self.assertEqual(parse_date_value("May 8, 2014"), (2014, 5, 8))
        self.assertEqual(parse_date_value("8th day of May, 2014"), (2014, 5, 8))
        self.assertEqual(parse_date_value("2014-05-08"), (2014, 5, 8))

        d_ok = score_core_value(FIELDS_BY_ID["agreement_date"], "May 8, 2014", "5/8/14")
        self.assertTrue(d_ok["applicable"])
        self.assertTrue(d_ok["exact"])
        self.assertEqual(d_ok["f1"], 1.0)

        d_bad = score_core_value(FIELDS_BY_ID["agreement_date"], "May 9, 2014", "5/8/14")
        self.assertTrue(d_bad["applicable"])
        self.assertFalse(d_bad["exact"])
        self.assertEqual(d_bad["f1"], 0.0)

        g_ok = score_core_value(FIELDS_BY_ID["governing_law"], "laws of the State of Nevada", "Nevada")
        self.assertTrue(g_ok["exact"])
        g_bad = score_core_value(FIELDS_BY_ID["governing_law"], "Delaware", "Nevada")
        self.assertFalse(g_bad["exact"])
        self.assertEqual(g_bad["f1"], 0.0)

        p_names = split_party_names('Acme Corp. ("Company"); Beta LLC ("Vendor")')
        self.assertEqual(p_names, ["acme corp", "beta llc"])
        p_ok = score_core_value(
            FIELDS_BY_ID["parties"],
            "Acme Corp; Beta LLC",
            'Acme Corp. ("Company"); Beta LLC ("Vendor")',
        )
        self.assertTrue(p_ok["exact"])
        self.assertEqual(p_ok["f1"], 1.0)

        p_na = score_core_value(FIELDS_BY_ID["effective_date"], "May 8, 2014", "")
        self.assertFalse(p_na["applicable"])

    def test_core_value_unparseable_gold_independent_of_pred(self) -> None:
        # Regression: unparseable gold must be inapplicable whether prediction is empty or present
        r_empty = score_core_value(FIELDS_BY_ID["agreement_date"], "", "2012")
        r_present = score_core_value(FIELDS_BY_ID["agreement_date"], "May 8, 2012", "2012")
        self.assertFalse(r_empty["applicable"])
        self.assertFalse(r_present["applicable"])
        self.assertEqual(r_empty["reason"], "unparseable_gold_date")
        self.assertEqual(r_present["reason"], "unparseable_gold_date")

    def test_expiry_duration_scoring_requires_number_and_unit(self) -> None:
        self.assertEqual(extract_durations("two (2) year(s)"), [(2, "year")])
        self.assertEqual(extract_durations("six (6) months"), [(6, "month")])
        self.assertEqual(extract_durations("fourth (4th) anniversary"), [(4, "year")])

        spec = FIELDS_BY_ID["expiry_or_term"]
        # Exact number & unit match against labelled term wording
        ok = score_core_value(spec, "2 years", "6/1/06", gold_spans=["two (2) year(s) commencing on the Effective Date"])
        self.assertTrue(ok["applicable"])
        self.assertTrue(ok["exact"])
        self.assertEqual(ok["reason"], "term_duration_exact")

        # Wrong number blocked
        bad_num = score_core_value(spec, "5 years", "6/1/06", gold_spans=["two (2) year(s) commencing on the Effective Date"])
        self.assertFalse(bad_num["exact"])
        self.assertEqual(bad_num["reason"], "term_duration_mismatch")

        # Wrong unit blocked
        bad_unit = score_core_value(spec, "2 months", "6/1/06", gold_spans=["two (2) year(s) commencing on the Effective Date"])
        self.assertFalse(bad_unit["exact"])
        self.assertEqual(bad_unit["reason"], "term_duration_mismatch")

        # Explicit calendar date in gold span still uses exact (Y, M, D)
        cal = score_core_value(spec, "December 31, 2025", "12/31/25", gold_spans=["until December 31, 2025"])
        self.assertTrue(cal["exact"])
        self.assertEqual(cal["reason"], "date_exact")


class TestBaselineExtractor(unittest.TestCase):
    def test_split_plain_chunks_only_when_exceeding_limit(self) -> None:
        self.assertEqual(split_plain_chunks("short text", 100), ["short text"])
        chunks = split_plain_chunks("a" * 250, 100)
        self.assertEqual([len(c) for c in chunks], [100, 100, 50])
        self.assertEqual("".join(chunks), "a" * 250)

    def test_single_call_and_split_invocation(self) -> None:
        empty_payload = {fid: [] for fid in ALL_FIELD_IDS}
        empty_payload["governing_law"] = ["Delaware"]
        mock_data = BASELINE_SCHEMA.model_validate(empty_payload)
        caller = MagicMock(return_value=llm_client.LLMResult(
            data=mock_data,
            provider="gemini",
            requested_model="test-model",
            model_version="test-model-v1",
            estimated_input_tokens=100,
        ))

        res_single = run_baseline_on_text(
            title="Short",
            contract_text="Governed by Delaware law.",
            provider="gemini",
            api_key="dummy",
            llm_caller=caller,
            max_single_call_chars=500,
        )
        self.assertEqual(res_single.status, "ok")
        self.assertEqual(res_single.split_count, 1)
        self.assertEqual(res_single.calls_made, 1)
        self.assertEqual(res_single.predictions["governing_law"], ["Delaware"])

        caller.reset_mock()
        res_split = run_baseline_on_text(
            title="Long",
            contract_text="X" * 1200,
            provider="gemini",
            api_key="dummy",
            llm_caller=caller,
            max_single_call_chars=500,
        )
        self.assertEqual(res_split.status, "ok")
        self.assertEqual(res_split.split_count, 3)
        self.assertEqual(res_split.calls_made, 3)

        self.assertGreater(compute_single_call_char_limit("gemini"), compute_single_call_char_limit("groq"))


if __name__ == "__main__":
    unittest.main()

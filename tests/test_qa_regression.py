"""Phase 7 QA regression tests (extractive QA correctness + default bm25_only mode).

Run with:
    venv\\Scripts\\python.exe tests\\test_qa_regression.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import api
from preprocessing.pipeline import build_search_index_from_csv
from src.question_answering import answer_question, normalize_token
from src.reranking import (
    DEFAULT_MODEL_PATHS,
    MODE_BASELINE_ML,
    MODE_BM25,
    MODE_TUNED_ML,
    build_doc_feature_lookup,
    load_reranker_model,
    search_and_rerank,
)

SAMPLE_CSV = PROJECT_ROOT / "data" / "sample_dataset.csv"


class TestQARegressionAndDefaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs_df, _, cls.doc_store, cls.pipeline = build_search_index_from_csv(str(SAMPLE_CSV), top_k=20)
        cls.lookup = build_doc_feature_lookup(cls.docs_df)
        cls.tuned_model = load_reranker_model(DEFAULT_MODEL_PATHS[MODE_TUNED_ML])
        cls.base_model = load_reranker_model(DEFAULT_MODEL_PATHS[MODE_BASELINE_ML])
        cls.client = TestClient(api.app)

    def test_token_normalization(self):
        self.assertEqual(normalize_token("documents"), "document")
        self.assertEqual(normalize_token("ranking"), "rank")
        self.assertEqual(normalize_token("ranks"), "rank")
        self.assertEqual(normalize_token("BM25"), "bm25")
        self.assertEqual(normalize_token("NDCG@k"), "ndcg@k")

    def test_bm25_question_fixed_regression(self):
        out = answer_question(
            "How does BM25 rank documents?",
            self.doc_store,
            self.pipeline,
            self.docs_df,
            doc_feature_lookup=self.lookup,
        )
        self.assertTrue(out["answered"])
        self.assertEqual(out["retrieval_mode"], MODE_BM25)
        self.assertNotEqual(out["source_document_id"], "DOC_095")
        self.assertIn("bm25", out["source_title"].lower())
        self.assertIn("bm25", out["answer"].lower())
        self.assertIn(out["answer"], out["supporting_text"])

    def test_additional_answerable_questions(self):
        cases = [
            ("Why does accuracy fail on imbalanced classification?", "imbalanced"),
            ("What is the difference between StandardScaler and MinMaxScaler?", "scaler"),
            ("What is Retrieval-Augmented Generation?", "retrieval-augmented generation"),
            ("How does FastAPI validate request payloads?", "fastapi"),
        ]
        for question, expected_term in cases:
            out = answer_question(
                question,
                self.doc_store,
                self.pipeline,
                self.docs_df,
                doc_feature_lookup=self.lookup,
            )
            self.assertTrue(out["answered"], f"Expected answer for {question!r}, got {out}")
            combined_source = f"{out['source_title']} {out['answer']}".lower()
            self.assertIn(expected_term, combined_source)
            self.assertIn(out["answer"], out["supporting_text"])

    def test_unanswerable_questions_abstain(self):
        questions = [
            "What is the current stock price of Apple today?",
            "Who won the 2026 FIFA World Cup final?",
            "What is the weather in Tokyo tomorrow?",
        ]
        for q in questions:
            out = answer_question(
                q,
                self.doc_store,
                self.pipeline,
                self.docs_df,
                doc_feature_lookup=self.lookup,
            )
            self.assertFalse(out["answered"], f"Expected abstention for {q!r}, got {out}")
            self.assertIsNone(out["source_document_id"])

    def test_default_search_mode_bm25_only_and_ml_modes_available(self):
        # Module default
        res_default = search_and_rerank(
            "BM25 keyword retrieval", self.doc_store, self.pipeline, self.docs_df,
            doc_feature_lookup=self.lookup,
        )
        self.assertEqual(res_default[0]["retrieval_mode"], MODE_BM25)

        # FastAPI default /search and /answer
        s_def = self.client.post("/search", json={"query": "BM25 keyword retrieval"})
        self.assertEqual(s_def.status_code, 200)
        self.assertEqual(s_def.json()["mode"], MODE_BM25)

        a_def = self.client.post("/answer", json={"question": "How does BM25 rank documents?"})
        self.assertEqual(a_def.status_code, 200)
        self.assertEqual(a_def.json()["retrieval_mode"], MODE_BM25)
        self.assertNotEqual(a_def.json()["source_document_id"], "DOC_095")

        # Both ML modes remain selectable.
        for ml_mode in (MODE_BASELINE_ML, MODE_TUNED_ML):
            s_ml = self.client.post(
                "/search", json={"query": "BM25 keyword retrieval", "mode": ml_mode, "top_k": 3}
            )
            self.assertEqual(s_ml.status_code, 200)
            self.assertEqual(s_ml.json()["mode"], ml_mode)
            self.assertIsNotNone(s_ml.json()["results"][0]["ml_relevance_score"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Phase 6 (Week 4 Days 4-5) comprehensive verification suite.

Tests reranking, ranking metric math, QA grounding/abstention, FastAPI endpoints
via TestClient, Streamlit AppTest rendering, and error handling.

Run with:
    venv\\Scripts\\python.exe tests\\test_phase6.py
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import api
from preprocessing.pipeline import build_search_index_from_csv
from src.evaluate_ranking import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.modeling import MODEL_FEATURES
from src.question_answering import answer_question
from src.reranking import (
    DEFAULT_MODEL_PATHS,
    MODE_BASELINE_ML,
    MODE_BM25,
    MODE_TUNED_ML,
    build_doc_feature_lookup,
    extract_pair_feature_row,
    load_reranker_model,
    search_and_rerank,
)

DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_CSV = DATA_DIR / "sample_dataset.csv"


class TestRankingMetricsMath(unittest.TestCase):
    def test_known_small_examples(self):
        rels = [1, 0, 1, 0, 0]
        total_rel = 2
        self.assertAlmostEqual(precision_at_k(rels, 1), 1.0)
        self.assertAlmostEqual(precision_at_k(rels, 3), 2 / 3)
        self.assertAlmostEqual(precision_at_k(rels, 5), 2 / 5)
        self.assertAlmostEqual(recall_at_k(rels, total_rel, 3), 1.0)
        self.assertAlmostEqual(recall_at_k(rels, total_rel, 1), 0.5)
        self.assertAlmostEqual(reciprocal_rank(rels), 1.0)
        self.assertAlmostEqual(reciprocal_rank([0, 0, 1]), 1 / 3)
        self.assertAlmostEqual(reciprocal_rank([0, 0, 0]), 0.0)
        expected_dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
        expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(rels, total_rel, 3), expected_dcg / expected_idcg, places=6)


class TestRerankingAndQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs_df, _, cls.doc_store, cls.pipeline = build_search_index_from_csv(str(SAMPLE_CSV), top_k=20)
        cls.lookup = build_doc_feature_lookup(cls.docs_df)
        cls.base_model = load_reranker_model(DEFAULT_MODEL_PATHS[MODE_BASELINE_ML])
        cls.tuned_model = load_reranker_model(DEFAULT_MODEL_PATHS[MODE_TUNED_ML])

    def test_feature_contract_exact(self):
        sample_doc = next(iter(self.lookup.values()))
        row = extract_pair_feature_row(
            "BM25 keyword retrieval", sample_doc["title"], sample_doc["content"], 5.5, sample_doc
        )
        self.assertEqual(list(row.keys()), MODEL_FEATURES)
        self.assertNotIn("category", row)
        self.assertNotIn("relevance_label", row)
        self.assertNotIn("query_id", row)

    def test_three_modes_and_six_diverse_queries(self):
        queries = [
            "BM25 keyword retrieval in Haystack pipeline",
            "StandardScaler and MinMaxScaler normalization",
            "FastAPI Pydantic validation and Uvicorn ASGI server",
            "Streamlit cache_resource sidebar layout",
            "confusion matrix precision recall and f1 score",
            "RAG chunk size overlap and source citations",
        ]
        for mode, mdl in [
            (MODE_BM25, None),
            (MODE_BASELINE_ML, self.base_model),
            (MODE_TUNED_ML, self.tuned_model),
        ]:
            for q in queries:
                res = search_and_rerank(
                    q, self.doc_store, self.pipeline, self.docs_df,
                    mode=mode, top_k=5, model=mdl, doc_feature_lookup=self.lookup,
                )
                self.assertEqual(len(res), 5)
                self.assertEqual([r["rank"] for r in res], [1, 2, 3, 4, 5])
                if mode == MODE_BM25:
                    self.assertIsNone(res[0]["ml_relevance_score"])
                else:
                    probs = [r["ml_relevance_score"] for r in res]
                    self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
                    self.assertEqual(probs, sorted(probs, reverse=True))

    def test_deterministic_ranking(self):
        r1 = search_and_rerank(
            "BM25 keyword retrieval", self.doc_store, self.pipeline, self.docs_df,
            mode=MODE_TUNED_ML, top_k=5, model=self.tuned_model, doc_feature_lookup=self.lookup,
        )
        r2 = search_and_rerank(
            "BM25 keyword retrieval", self.doc_store, self.pipeline, self.docs_df,
            mode=MODE_TUNED_ML, top_k=5, model=self.tuned_model, doc_feature_lookup=self.lookup,
        )
        self.assertEqual([x["document_id"] for x in r1], [x["document_id"] for x in r2])

    def test_edge_cases_empty_invalid_missing_model(self):
        self.assertEqual(
            search_and_rerank("   ", self.doc_store, self.pipeline, self.docs_df, mode=MODE_BM25, doc_feature_lookup=self.lookup),
            [],
        )
        with self.assertRaises(ValueError):
            search_and_rerank("python", self.doc_store, self.pipeline, self.docs_df, mode=MODE_BM25, top_k=0, doc_feature_lookup=self.lookup)
        with self.assertRaises(ValueError):
            search_and_rerank("python", self.doc_store, self.pipeline, self.docs_df, mode=MODE_BM25, top_k=100, doc_feature_lookup=self.lookup)
        with self.assertRaises(FileNotFoundError):
            search_and_rerank(
                "python", self.doc_store, self.pipeline, self.docs_df,
                mode=MODE_TUNED_ML, model_path=PROJECT_ROOT / "models" / "does_not_exist.pkl",
                doc_feature_lookup=self.lookup,
            )

    def test_extractive_qa_answerable_and_unanswerable(self):
        answerable = [
            "How does BM25 rank documents?",
            "Why does accuracy fail on imbalanced classification?",
            "What is Retrieval-Augmented Generation?",
        ]
        for q in answerable:
            out = answer_question(
                q, self.doc_store, self.pipeline, self.docs_df,
                mode=MODE_TUNED_ML, model=self.tuned_model, doc_feature_lookup=self.lookup,
            )
            self.assertTrue(out["answered"], f"Expected answer for {q!r}, got {out}")
            self.assertIsNotNone(out["source_document_id"])
            self.assertIn(out["answer"], out["supporting_text"])

        unanswerable = [
            "What is the current stock price of Apple today?",
            "Who won the 2026 FIFA World Cup final?",
        ]
        for q in unanswerable:
            out = answer_question(
                q, self.doc_store, self.pipeline, self.docs_df,
                mode=MODE_TUNED_ML, model=self.tuned_model, doc_feature_lookup=self.lookup,
            )
            self.assertFalse(out["answered"], f"Expected abstention for {q!r}, got {out}")
            self.assertIsNone(out["source_document_id"])


class TestFastAPIEndpointsAndStreamlit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(api.app)

    def test_root_health_model_info_docs(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        hj = h.json()
        self.assertEqual(hj["status"], "ok")
        self.assertTrue(hj["model_available"])
        self.assertEqual(hj["indexed_documents"], 180)

        mi = self.client.get("/model-info")
        self.assertEqual(mi.status_code, 200)
        self.assertEqual(mi.json()["feature_names"], MODEL_FEATURES)

        docs_page = self.client.get("/docs")
        self.assertEqual(docs_page.status_code, 200)

    def test_predict_five_actual_records(self):
        ml_df = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
        rows = ml_df.loc[ml_df["split"] == "test", MODEL_FEATURES].head(5).to_dict(orient="records")
        for r in rows:
            resp = self.client.post("/predict", json=r)
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertIn(body["predicted_label"], (0, 1))
            self.assertTrue(0.0 <= body["relevance_score"] <= 1.0)

    def test_search_and_answer_endpoints(self):
        s_resp = self.client.post(
            "/search",
            json={"query": "BM25 keyword retrieval in Haystack pipeline", "top_k": 3, "mode": "bm25_tuned_ml"},
        )
        self.assertEqual(s_resp.status_code, 200)
        s_body = s_resp.json()
        self.assertEqual(s_body["result_count"], 3)
        self.assertIsNotNone(s_body["results"][0]["ml_relevance_score"])

        a_ok = self.client.post("/answer", json={"question": "How does BM25 rank documents?", "mode": "bm25_tuned_ml"})
        self.assertEqual(a_ok.status_code, 200)
        self.assertTrue(a_ok.json()["answered"])

        a_no = self.client.post("/answer", json={"question": "What is the stock price of Apple today?"})
        self.assertEqual(a_no.status_code, 200)
        self.assertFalse(a_no.json()["answered"])

    def test_invalid_api_requests_return_422(self):
        self.assertEqual(self.client.post("/search", json={"query": "   ", "top_k": 5}).status_code, 422)
        self.assertEqual(self.client.post("/search", json={"query": "python", "top_k": 0}).status_code, 422)
        self.assertEqual(self.client.post("/search", json={"query": "python", "mode": "invalid_mode"}).status_code, 422)
        self.assertEqual(self.client.post("/predict", json={"bm25_score": 1.0}).status_code, 422)
        self.assertEqual(self.client.post("/answer", json={"question": ""}).status_code, 422)

    def test_upgraded_streamlit_apptest_clean(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, f"Streamlit exceptions: {at.exception}")
        self.assertGreaterEqual(len(at.tabs), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)

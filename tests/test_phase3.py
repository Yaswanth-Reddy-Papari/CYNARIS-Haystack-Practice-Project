"""Phase 3 verification test suite using Python's built-in unittest module.

Verifies datasets, cleaning/deduplication rules, chunking, feature engineering,
scaling outputs, preprocessing pipeline, train-only sklearn preprocessor,
Haystack BM25 retrieval across 6 diverse queries, and generated figures.

Run with:
    venv\\Scripts\\python.exe tests\\test_phase3.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.pipeline import (
    build_ml_preprocessor,
    build_search_index_from_csv,
    preprocess_pipeline,
)
from src.features import (
    ALL_PAIR_NUMERIC_FEATURES,
    DOCUMENT_NUMERIC_FEATURES,
    ID_AND_AUDIT_COLUMNS,
    TARGET_COLUMN,
    TEXT_COLUMNS,
    apply_median_imputation,
    compute_document_features,
    compute_query_document_features,
)
from src.ingestion import (
    REQUIRED_COLUMNS,
    chunk_documents,
    chunk_text,
    clean_documents_dataframe,
    load_csv_documents,
    normalize_text,
    retrieve_documents,
    validate_required_columns,
)

DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
SAMPLE_CSV = DATA_DIR / "sample_dataset.csv"
PAIRS_CSV = DATA_DIR / "relevance_pairs.csv"
CLEANED_CSV = DATA_DIR / "cleaned_dataset.csv"
PROCESSED_CSV = DATA_DIR / "processed_dataset.csv"
SCALED_CSV = DATA_DIR / "scaled_dataset.csv"


class TestDatasetsAndSchema(unittest.TestCase):
    def test_sample_dataset_integrity(self):
        self.assertTrue(SAMPLE_CSV.exists(), f"Missing {SAMPLE_CSV}")
        df = load_csv_documents(SAMPLE_CSV)
        self.assertGreaterEqual(len(df), 150)
        validate_required_columns(df, REQUIRED_COLUMNS)
        self.assertEqual(df["document_id"].nunique(), len(df))
        self.assertEqual(df["title"].nunique(), len(df))
        self.assertEqual(df["content"].nunique(), len(df))
        for col in REQUIRED_COLUMNS:
            self.assertEqual(int((df[col].fillna("").astype(str).str.strip() == "").sum()), 0)

    def test_relevance_pairs_integrity(self):
        self.assertTrue(PAIRS_CSV.exists(), f"Missing {PAIRS_CSV}")
        docs = load_csv_documents(SAMPLE_CSV)
        pairs = load_csv_documents(PAIRS_CSV)
        self.assertGreaterEqual(len(pairs), 300)
        self.assertEqual(set(pairs[TARGET_COLUMN].unique()), {0, 1})
        self.assertEqual(int(pairs[TARGET_COLUMN].isna().sum()), 0)
        self.assertEqual(int(pairs.duplicated(subset=["query_id", "document_id"]).sum()), 0)
        self.assertTrue(set(pairs["document_id"]).issubset(set(docs["document_id"])))

    def test_cleaned_and_processed_datasets(self):
        self.assertTrue(CLEANED_CSV.exists(), f"Missing {CLEANED_CSV}")
        self.assertTrue(PROCESSED_CSV.exists(), f"Missing {PROCESSED_CSV}")
        cleaned = load_csv_documents(CLEANED_CSV)
        processed = load_csv_documents(PROCESSED_CSV)
        self.assertEqual(len(cleaned), 180)
        self.assertEqual(len(processed), 180)
        for col in REQUIRED_COLUMNS:
            self.assertEqual(int((cleaned[col].fillna("").astype(str).str.strip() == "").sum()), 0)
            self.assertEqual(int((processed[col].fillna("").astype(str).str.strip() == "").sum()), 0)
        self.assertEqual(int((cleaned["source"].fillna("").astype(str).str.strip() == "").sum()), 0)
        for col in DOCUMENT_NUMERIC_FEATURES:
            self.assertIn(col, processed.columns)
            self.assertEqual(int(processed[col].isna().sum()), 0)

    def test_scaled_dataset_properties(self):
        self.assertTrue(SCALED_CSV.exists(), f"Missing {SCALED_CSV}")
        scaled = load_csv_documents(SCALED_CSV)
        self.assertEqual(len(scaled), 180)
        # Non-numeric columns must remain unscaled.
        self.assertIn("document_id", scaled.columns)
        self.assertIn("category", scaled.columns)
        self.assertTrue(all(str(x).startswith("DOC_") for x in scaled["document_id"]))
        for col in DOCUMENT_NUMERIC_FEATURES:
            std_col = f"{col}_standard"
            mm_col = f"{col}_minmax"
            self.assertAlmostEqual(float(scaled[std_col].mean()), 0.0, places=5)
            self.assertAlmostEqual(float(scaled[std_col].std(ddof=0)), 1.0, places=5)
            self.assertGreaterEqual(float(scaled[mm_col].min()), -1e-6)
            self.assertLessEqual(float(scaled[mm_col].max()), 1.0 + 1e-6)


class TestIngestionAndCleaning(unittest.TestCase):
    def test_validate_required_columns_raises(self):
        bad_df = pd.DataFrame({"document_id": ["D1"], "title": ["T1"]})
        with self.assertRaises(ValueError):
            validate_required_columns(bad_df)

    def test_normalize_text(self):
        raw = "  Hello\x07   world\t\tPython\n3.10  "
        self.assertEqual(normalize_text(raw), "Hello world Python 3.10")

    def test_clean_documents_edge_cases(self):
        edge_df = pd.DataFrame(
            [
                {"document_id": "D1", "title": "Valid", "content": "Alpha beta gamma", "category": "Tech", "source": None, "keywords": "a; b; a"},
                {"document_id": "D2", "title": "Missing Content", "content": "   ", "category": "Tech", "source": "S", "keywords": ""},
                {"document_id": "D1", "title": "Dup ID", "content": "Unique text", "category": "Tech", "source": "S", "keywords": ""},
                {"document_id": "D3", "title": "Dup Content", "content": "alpha  beta   gamma", "category": "Tech", "source": "S", "keywords": ""},
            ]
        )
        cleaned, audit = clean_documents_dataframe(edge_df)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned.loc[0, "document_id"], "D1")
        self.assertEqual(cleaned.loc[0, "source"], "Unknown")
        self.assertEqual(cleaned.loc[0, "keywords"], "a; b")
        self.assertEqual(audit["dropped_missing_essential"], 1)
        self.assertEqual(audit["dropped_duplicate_id"], 1)
        self.assertEqual(audit["dropped_duplicate_content"], 1)

    def test_chunking_long_documents(self):
        words = [f"tok{i}" for i in range(250)]
        long_text = " ".join(words)
        chunks = chunk_text(long_text, chunk_size_words=100, overlap_words=20)
        self.assertEqual(len(chunks), 3)
        df = pd.DataFrame(
            [{"document_id": "LONG_1", "title": "Long Doc", "content": long_text, "category": "NLP", "source": "Test", "keywords": "nlp"}]
        )
        chunked = chunk_documents(df, chunk_size_words=100, overlap_words=20)
        self.assertEqual(len(chunked), 3)
        self.assertTrue((chunked["parent_document_id"] == "LONG_1").all())
        self.assertEqual(list(chunked["chunk_index"]), [0, 1, 2])


class TestFeaturesAndPipeline(unittest.TestCase):
    def test_feature_calculations_exact(self):
        df = pd.DataFrame(
            [{"document_id": "D1", "title": "BM25 Guide", "content": "bm25 ranks bm25 docs", "category": "IR", "source": "S", "keywords": "bm25; ranking; search"}]
        )
        feat = compute_document_features(df)
        self.assertEqual(int(feat.loc[0, "word_count"]), 4)
        self.assertEqual(int(feat.loc[0, "char_count"]), len("bm25 ranks bm25 docs"))
        self.assertAlmostEqual(float(feat.loc[0, "unique_word_ratio"]), 0.75, places=4)
        self.assertEqual(int(feat.loc[0, "keyword_count"]), 3)

    def test_median_imputation(self):
        df = pd.DataFrame({"x": [1.0, 3.0, np.nan, 100.0]})
        imputed = apply_median_imputation(df, ["x"])
        self.assertEqual(float(imputed.loc[2, "x"]), 3.0)

    def test_no_leakage_column_separation(self):
        forbidden = set(ID_AND_AUDIT_COLUMNS + TEXT_COLUMNS + [TARGET_COLUMN])
        self.assertTrue(set(ALL_PAIR_NUMERIC_FEATURES).isdisjoint(forbidden))

    def test_query_document_features_and_bm25_consistency(self):
        cleaned = load_csv_documents(CLEANED_CSV)
        pairs = load_csv_documents(PAIRS_CSV)
        pair_feats = compute_query_document_features(pairs, cleaned)
        self.assertEqual(len(pair_feats), len(pairs))
        for col in ALL_PAIR_NUMERIC_FEATURES:
            self.assertIn(col, pair_feats.columns)
            self.assertEqual(int(pair_feats[col].isna().sum()), 0)
        rel_bm25 = float(pair_feats.loc[pair_feats[TARGET_COLUMN] == 1, "bm25_score"].mean())
        irr_bm25 = float(pair_feats.loc[pair_feats[TARGET_COLUMN] == 0, "bm25_score"].mean())
        self.assertGreater(rel_bm25, irr_bm25)

    def test_preprocess_pipeline_and_sklearn_preprocessor(self):
        df = preprocess_pipeline(str(SAMPLE_CSV))
        self.assertEqual(len(df), 180)
        for col in DOCUMENT_NUMERIC_FEATURES:
            self.assertIn(col, df.columns)
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["category"])
        for scaler in ("standard", "minmax"):
            pre = build_ml_preprocessor(scaler=scaler)
            Xt = pre.fit_transform(train_df)
            Xv = pre.transform(test_df)
            self.assertEqual(Xt.shape[1], Xv.shape[1])
            self.assertFalse(np.isnan(Xt).any())
            self.assertFalse(np.isnan(Xv).any())


class TestHaystackRetrieval(unittest.TestCase):
    def test_retrieval_six_diverse_queries(self):
        _, _, store, pipeline = build_search_index_from_csv(str(SAMPLE_CSV), top_k=5)
        self.assertGreaterEqual(store.count_documents(), 180)

        queries_and_expected_categories = [
            ("BM25 keyword retrieval in Haystack pipeline", "Haystack"),
            ("StandardScaler and MinMaxScaler normalization", "Data preprocessing"),
            ("FastAPI Pydantic validation and Uvicorn ASGI server", "FastAPI"),
            ("Streamlit cache_resource sidebar layout", "Streamlit"),
            ("confusion matrix precision recall and f1 score", "Model evaluation"),
            ("RAG chunk size overlap and source citations", "Retrieval-Augmented Generation"),
        ]

        print("\n=== Haystack Multi-Query Retrieval Verification ===")
        for query, expected_cat in queries_and_expected_categories:
            docs = retrieve_documents(pipeline, query, top_k=3)
            self.assertGreater(len(docs), 0, f"No docs returned for {query!r}")
            top_cats = [d.meta.get("category") for d in docs]
            print(
                f"  Query: {query!r} -> top1=[{docs[0].meta.get('document_id')}] "
                f"cat={top_cats[0]!r} score={docs[0].score:.4f}"
            )
            self.assertIn(
                expected_cat,
                top_cats,
                f"Expected category {expected_cat!r} in top-3 for {query!r}, got {top_cats}",
            )


class TestDeliverableFigures(unittest.TestCase):
    def test_figures_exist(self):
        expected = [
            "eda_category_distribution.png",
            "eda_document_length.png",
            "eda_numeric_distributions.png",
            "eda_correlation_matrix.png",
            "fe_query_doc_distributions.png",
            "scaling_comparison.png",
        ]
        for filename in expected:
            fig_path = FIGURES_DIR / filename
            self.assertTrue(fig_path.exists(), f"Missing figure: {fig_path}")
            self.assertGreater(fig_path.stat().st_size, 5000, f"Figure too small: {fig_path}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

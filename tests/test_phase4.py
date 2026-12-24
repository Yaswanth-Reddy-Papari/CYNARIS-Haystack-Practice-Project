"""Phase 4 (Week 3) comprehensive verification suite using built-in unittest.

Verifies datasets, non-null cleaned CSV, zero query overlap, zero leakage,
preprocessing isolation, model artifacts & reload consistency (pickle + joblib),
valid probability ranges, reproducibility, results.csv, Haystack retrieval,
and Streamlit AppTest startup.

Run with:
    venv\\Scripts\\python.exe tests\\test_phase4.py
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import TARGET_COLUMN
from src.ingestion import load_csv_documents, retrieve_documents
from src.modeling import (
    GROUP_COLUMN,
    MODEL_FEATURES,
    assert_no_leakage,
    build_logistic_regression_pipeline,
    load_pickle,
)
from preprocessing.pipeline import build_search_index_from_csv

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


class TestPhase4DataAndSplits(unittest.TestCase):
    def test_cleaned_dataset_zero_nulls_normal_read(self):
        cleaned = pd.read_csv(DATA_DIR / "cleaned_dataset.csv")
        self.assertEqual(len(cleaned), 180)
        self.assertEqual(int(cleaned.isna().sum().sum()), 0)
        self.assertEqual(int((cleaned["keywords"] == "Not specified").sum()), 5)
        processed = pd.read_csv(DATA_DIR / "processed_dataset.csv")
        self.assertEqual(int(processed.isna().sum().sum()), 0)
        self.assertEqual(int((processed["keyword_count"] == 0).sum()), 5)

    def test_ml_training_dataset_integrity_and_no_query_overlap(self):
        ml_df = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
        splits_df = pd.read_csv(DATA_DIR / "query_splits.csv")
        self.assertEqual(len(ml_df), 360)
        self.assertEqual(len(splits_df), 36)
        self.assertEqual(int(ml_df[TARGET_COLUMN].isna().sum()), 0)
        for feat in MODEL_FEATURES:
            self.assertIn(feat, ml_df.columns)
            self.assertEqual(int(ml_df[feat].isna().sum()), 0)

        assert_no_leakage(MODEL_FEATURES)

        train_q = set(ml_df.loc[ml_df["split"] == "train", GROUP_COLUMN])
        test_q = set(ml_df.loc[ml_df["split"] == "test", GROUP_COLUMN])
        self.assertEqual(len(train_q), 27)
        self.assertEqual(len(test_q), 9)
        self.assertTrue(train_q.isdisjoint(test_q))

        # Check saved query_splits.csv matches ml_training_dataset.csv exactly.
        saved_train_q = set(splits_df.loc[splits_df["split"] == "train", GROUP_COLUMN])
        saved_test_q = set(splits_df.loc[splits_df["split"] == "test", GROUP_COLUMN])
        self.assertEqual(train_q, saved_train_q)
        self.assertEqual(test_q, saved_test_q)


class TestPhase4ModelsAndArtifacts(unittest.TestCase):
    def test_model_files_exist_and_reload_consistently(self):
        ml_df = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
        X_test = ml_df.loc[ml_df["split"] == "test", MODEL_FEATURES]

        for filename in (
            "logistic_regression.pkl",
            "decision_tree.pkl",
            "random_forest.pkl",
            "best_model.pkl",
        ):
            path = MODELS_DIR / filename
            self.assertTrue(path.exists(), f"Missing {path}")
            m_pickle = load_pickle(path)
            m_joblib = joblib.load(path)
            p1 = m_pickle.predict_proba(X_test)[:, 1]
            p2 = m_joblib.predict_proba(X_test)[:, 1]
            np.testing.assert_allclose(p1, p2, atol=1e-12)
            self.assertTrue(((p1 >= 0.0) & (p1 <= 1.0)).all())
            self.assertFalse(np.isnan(p1).any())

    def test_reproducibility_logistic_regression(self):
        ml_df = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
        tr = ml_df["split"] == "train"
        te = ml_df["split"] == "test"
        m1 = build_logistic_regression_pipeline(random_state=42)
        m2 = build_logistic_regression_pipeline(random_state=42)
        m1.fit(ml_df.loc[tr, MODEL_FEATURES], ml_df.loc[tr, TARGET_COLUMN])
        m2.fit(ml_df.loc[tr, MODEL_FEATURES], ml_df.loc[tr, TARGET_COLUMN])
        np.testing.assert_allclose(
            m1.predict_proba(ml_df.loc[te, MODEL_FEATURES]),
            m2.predict_proba(ml_df.loc[te, MODEL_FEATURES]),
            atol=1e-12,
        )

    def test_results_csv_and_prediction_files(self):
        results = pd.read_csv(MODELS_DIR / "results.csv")
        self.assertGreaterEqual(len(results), 4)
        self.assertTrue(
            {"linear_regression", "logistic_regression", "decision_tree", "random_forest"}.issubset(
                set(results["model_name"])
            )
        )
        self.assertEqual(set(results["task_type"].unique()), {"regression", "classification"})
        self.assertEqual(int(results["is_best_classifier"].sum()), 1)

        lin = pd.read_csv(MODELS_DIR / "linear_predictions.csv")
        self.assertEqual(len(lin), 360)
        self.assertEqual(set(lin["evaluation_scope"].unique()), {"in_sample_train", "held_out_test"})

        scored = pd.read_csv(DATA_DIR / "scored_records.csv")
        self.assertEqual(len(scored), 360)
        self.assertEqual(set(scored["evaluation_scope"].unique()), {"in_sample_train", "held_out_test"})
        self.assertTrue(((scored["relevance_probability"] >= 0.0) & (scored["relevance_probability"] <= 1.0)).all())

        # Verify scored_records probabilities match best_model.pkl on held-out test set.
        best_model = load_pickle(MODELS_DIR / "best_model.pkl")
        ml_df = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
        test_mask = ml_df["split"] == "test"
        expected_probs = best_model.predict_proba(ml_df.loc[test_mask, MODEL_FEATURES])[:, 1]
        actual_probs = scored.loc[scored["split"] == "test", "relevance_probability"].to_numpy()
        np.testing.assert_allclose(expected_probs, actual_probs, atol=1e-5)

    def test_text_and_figure_deliverables_exist(self):
        required_paths = [
            MODELS_DIR / "decision_tree_rules.txt",
            MODELS_DIR / "feature_importances.png",
            MODELS_DIR / "model_card.md",
            MODELS_DIR / "split_metadata.json",
            FIGURES_DIR / "week3_linear_regression.png",
            FIGURES_DIR / "week3_classification_comparison.png",
            FIGURES_DIR / "week3_confusion_matrices.png",
            FIGURES_DIR / "week3_roc_curves.png",
            FIGURES_DIR / "week3_decision_tree_importance.png",
            FIGURES_DIR / "week3_random_forest_importance.png",
            PROJECT_ROOT / "docs" / "enhancement_plan.md",
            PROJECT_ROOT / "docs" / "week3_report.md",
        ]
        for p in required_paths:
            self.assertTrue(p.exists(), f"Missing deliverable: {p}")
            self.assertGreater(p.stat().st_size, 100, f"Deliverable too small: {p}")

        # Quick check on rules content.
        rules = (MODELS_DIR / "decision_tree_rules.txt").read_text(encoding="utf-8")
        self.assertIn("class:", rules)

        meta = json.loads((MODELS_DIR / "split_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["query_overlap_count"], 0)


class TestPhase4IntegrationChecks(unittest.TestCase):
    def test_haystack_retrieval_still_works(self):
        _, _, store, pipeline = build_search_index_from_csv(str(DATA_DIR / "sample_dataset.csv"), top_k=3)
        self.assertEqual(store.count_documents(), 180)
        docs = retrieve_documents(pipeline, "BM25 keyword retrieval in Haystack pipeline", top_k=3)
        self.assertGreater(len(docs), 0)
        self.assertEqual(docs[0].meta.get("category"), "Haystack")

    def test_streamlit_apptest_clean(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(len(at.exception), 0, f"Streamlit exceptions: {at.exception}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

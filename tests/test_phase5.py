"""Phase 5 (Week 4 Days 1-3) verification suite using built-in unittest.

Does NOT re-run RandomizedSearchCV unnecessarily — verifies all persisted
Phase 5 artifacts, split invariants, CV zero-overlap, valid solver/penalty
combinations, joblib/pickle reload parity, probability bounds, figures, docs,
and existing Haystack + Streamlit functionality.

Run with:
    venv\\Scripts\\python.exe tests\\test_phase5.py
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

from preprocessing.pipeline import build_search_index_from_csv
from src.ingestion import retrieve_documents
from src.modeling import GROUP_COLUMN, MODEL_FEATURES, assert_no_leakage, load_pickle
from src.tune_model import get_param_distributions

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"


class TestPhase5SplitsAndCV(unittest.TestCase):
    def test_original_query_assignments_unchanged_and_no_overlap(self):
        ml_df = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
        splits_df = pd.read_csv(DATA_DIR / "query_splits.csv")
        meta = json.loads((MODELS_DIR / "split_metadata.json").read_text(encoding="utf-8"))

        train_q = sorted(ml_df.loc[ml_df["split"] == "train", GROUP_COLUMN].unique().tolist())
        test_q = sorted(ml_df.loc[ml_df["split"] == "test", GROUP_COLUMN].unique().tolist())
        self.assertEqual(train_q, sorted(meta["train_query_ids"]))
        self.assertEqual(test_q, sorted(meta["test_query_ids"]))
        self.assertEqual(len(train_q), 27)
        self.assertEqual(len(test_q), 9)
        self.assertTrue(set(train_q).isdisjoint(set(test_q)))
        self.assertEqual(set(train_q), set(splits_df.loc[splits_df["split"] == "train", GROUP_COLUMN]))
        self.assertEqual(set(test_q), set(splits_df.loc[splits_df["split"] == "test", GROUP_COLUMN]))
        assert_no_leakage(MODEL_FEATURES)

    def test_cross_validation_results_and_zero_fold_overlap(self):
        cv_df = pd.read_csv(MODELS_DIR / "cross_validation_results.csv")
        self.assertEqual(list(cv_df["fold"]), ["fold_1", "fold_2", "fold_3", "fold_4", "fold_5", "mean", "std"])
        self.assertTrue((cv_df["query_overlap"] == 0).all())
        for col in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            self.assertEqual(int(cv_df[col].isna().sum()), 0)
            self.assertTrue(((cv_df[col] >= 0.0) & (cv_df[col] <= 1.0)).all())

    def test_learning_curve_results(self):
        lc_df = pd.read_csv(MODELS_DIR / "learning_curve_results.csv")
        self.assertGreaterEqual(len(lc_df), 4)
        self.assertTrue(lc_df["n_train_queries"].is_monotonic_increasing)
        self.assertEqual(int(lc_df.isna().sum().sum()), 0)


class TestPhase5TuningAndModels(unittest.TestCase):
    def test_valid_hyperparameter_combinations(self):
        dists = get_param_distributions()
        valid_pairs = {
            ("lbfgs", "l2"),
            ("liblinear", "l1"),
            ("liblinear", "l2"),
            ("saga", "l1"),
            ("saga", "l2"),
        }
        for grid in dists:
            for solver in grid["model__solver"]:
                for penalty in grid["model__penalty"]:
                    self.assertIn((solver, penalty), valid_pairs)

    def test_tuning_outputs_and_model_reload(self):
        search_df = pd.read_csv(MODELS_DIR / "hyperparameter_search_results.csv")
        self.assertEqual(len(search_df), 20)
        self.assertEqual(int(search_df["mean_test_f1"].isna().sum()), 0)

        summary = json.loads((MODELS_DIR / "tuning_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["n_candidates_evaluated"], 20)
        self.assertGreater(summary["training_duration_seconds"], 0.0)

        # Confirm baseline best_model.pkl was preserved AND tuned_model.pkl loads cleanly.
        base_model = load_pickle(MODELS_DIR / "best_model.pkl")
        tuned_model = joblib.load(MODELS_DIR / "tuned_model.pkl")
        tuned_model_2 = joblib.load(MODELS_DIR / "tuned_model.pkl")

        self.assertIn("imputer", tuned_model.named_steps)
        self.assertIn("scaler", tuned_model.named_steps)
        self.assertIn("model", tuned_model.named_steps)

        # Confirm baseline was NOT overwritten (C=1.0, penalty='l2', solver='lbfgs').
        self.assertEqual(base_model.named_steps["model"].solver, "lbfgs")
        self.assertEqual(base_model.named_steps["model"].penalty, "l2")
        self.assertEqual(base_model.named_steps["model"].C, 1.0)

        ml_df = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
        X_test = ml_df.loc[ml_df["split"] == "test", MODEL_FEATURES]
        p1 = tuned_model.predict_proba(X_test)[:, 1]
        p2 = tuned_model_2.predict_proba(X_test)[:, 1]
        np.testing.assert_allclose(p1, p2, atol=1e-12)
        self.assertTrue(((p1 >= 0.0) & (p1 <= 1.0)).all())
        self.assertFalse(np.isnan(p1).any())

    def test_results_and_comparison_csv_integrity(self):
        results = pd.read_csv(MODELS_DIR / "results.csv")
        self.assertEqual(len(results), 5)
        self.assertIn("logistic_regression_tuned", set(results["model_name"]))
        self.assertIn("logistic_regression", set(results["model_name"]))

        comp = pd.read_csv(MODELS_DIR / "baseline_vs_tuned.csv")
        self.assertEqual(len(comp), 10)
        self.assertEqual(int(comp["delta_pp"].isna().sum()), 0)


class TestPhase5DocsFiguresAndIntegrations(unittest.TestCase):
    def test_required_figures_and_docs_exist(self):
        paths = [
            MODELS_DIR / "learning_curve.png",
            FIGURES_DIR / "week4_learning_curve.png",
            FIGURES_DIR / "week4_baseline_vs_tuned.png",
            FIGURES_DIR / "week4_tuned_confusion_matrix.png",
            FIGURES_DIR / "week4_baseline_vs_tuned_roc.png",
            DOCS_DIR / "model_performance.md",
            DOCS_DIR / "week4_report.md",
            MODELS_DIR / "model_card.md",
            PROJECT_ROOT / "notebooks" / "week4_model_evaluation.ipynb",
        ]
        for p in paths:
            self.assertTrue(p.exists(), f"Missing {p}")
            self.assertGreater(p.stat().st_size, 500, f"Too small: {p}")

    def test_haystack_and_streamlit_still_work(self):
        _, _, store, pipeline = build_search_index_from_csv(str(DATA_DIR / "sample_dataset.csv"), top_k=3)
        self.assertEqual(store.count_documents(), 180)
        docs = retrieve_documents(pipeline, "BM25 keyword retrieval in Haystack pipeline", top_k=3)
        self.assertEqual(docs[0].meta.get("category"), "Haystack")

        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(len(at.exception), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

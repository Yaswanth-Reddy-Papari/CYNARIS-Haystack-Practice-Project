"""Production pipeline verification tests (Week 4 Day 5).

Run with:
    venv\\Scripts\\python.exe tests\\test_production_pipeline.py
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

from src.modeling import MODEL_FEATURES

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"


class TestProductionPipeline(unittest.TestCase):
    def test_artifacts_exist_and_originals_preserved(self):
        self.assertTrue((MODELS_DIR / "production_pipeline.pkl").exists())
        self.assertTrue((MODELS_DIR / "production_metadata.json").exists())
        self.assertTrue((MODELS_DIR / "best_model.pkl").exists())
        self.assertTrue((MODELS_DIR / "tuned_model.pkl").exists())

    def test_no_double_scaling_and_exact_parity(self):
        prod = joblib.load(MODELS_DIR / "production_pipeline.pkl")
        tuned = joblib.load(MODELS_DIR / "tuned_model.pkl")

        steps = list(prod.named_steps.keys())
        self.assertEqual(steps, ["imputer", "scaler", "model"])

        ml_df = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
        test_df = ml_df.loc[ml_df["split"] == "test"].reset_index(drop=True)
        X_test = test_df[MODEL_FEATURES]
        self.assertGreaterEqual(len(X_test), 5)

        p_prod = prod.predict_proba(X_test)[:, 1]
        p_tuned = tuned.predict_proba(X_test)[:, 1]
        np.testing.assert_allclose(p_prod, p_tuned, atol=1e-12)
        np.testing.assert_array_equal(prod.predict(X_test), tuned.predict(X_test))

    def test_five_actual_records_and_metadata(self):
        prod = joblib.load(MODELS_DIR / "production_pipeline.pkl")
        meta = json.loads((MODELS_DIR / "production_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["feature_names"], MODEL_FEATURES)
        self.assertEqual(meta["model_version"], "1.0.0")
        self.assertTrue(meta["parity_check"]["predictions_exact_match"])
        self.assertIn("scikit-learn", meta["package_versions"])
        self.assertIn("haystack-ai", meta["package_versions"])

        ml_df = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
        sample5 = ml_df.loc[ml_df["split"] == "test", MODEL_FEATURES].head(5)
        probs = prod.predict_proba(sample5)[:, 1]
        preds = prod.predict(sample5)
        self.assertEqual(len(probs), 5)
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())
        self.assertTrue(set(preds.tolist()).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main(verbosity=2)

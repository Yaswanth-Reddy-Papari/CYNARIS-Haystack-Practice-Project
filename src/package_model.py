"""Package the selected Phase 5 fitted pipeline as models/production_pipeline.pkl.

Week 4 Day 5 deliverable:
- Loads the already-fitted ``models/tuned_model.pkl`` (does NOT retrain on
  held-out data and does NOT wrap it inside another scaler).
- Preserves ``models/best_model.pkl`` and ``models/tuned_model.pkl`` untouched.
- Verifies exact prediction parity against ``models/tuned_model.pkl``.
- Writes ``models/production_metadata.json``.

Run with:
    venv\\Scripts\\python.exe src\\package_model.py
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import haystack
import joblib
import numpy as np
import pandas as pd
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling import MODEL_FEATURES

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

SOURCE_MODEL_PATH = MODELS_DIR / "tuned_model.pkl"
PRODUCTION_MODEL_PATH = MODELS_DIR / "production_pipeline.pkl"
PRODUCTION_META_PATH = MODELS_DIR / "production_metadata.json"


def package_production_model() -> dict:
    """Serialize selected fitted pipeline and verify exact reload parity."""
    if not SOURCE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Selected source model not found: {SOURCE_MODEL_PATH}")

    selected_pipeline = joblib.load(SOURCE_MODEL_PATH)
    joblib.dump(selected_pipeline, PRODUCTION_MODEL_PATH)

    reloaded_pipeline = joblib.load(PRODUCTION_MODEL_PATH)

    ml_df = pd.read_csv(DATA_DIR / "ml_training_dataset.csv")
    test_df = ml_df.loc[ml_df["split"] == "test"].reset_index(drop=True)
    X_test = test_df[MODEL_FEATURES]

    orig_probs = selected_pipeline.predict_proba(X_test)[:, 1]
    prod_probs = reloaded_pipeline.predict_proba(X_test)[:, 1]
    orig_preds = selected_pipeline.predict(X_test)
    prod_preds = reloaded_pipeline.predict(X_test)

    np.testing.assert_allclose(orig_probs, prod_probs, atol=1e-12)
    np.testing.assert_array_equal(orig_preds, prod_preds)

    tuning_summary = json.loads((MODELS_DIR / "tuning_summary.json").read_text(encoding="utf-8"))
    ranking_eval_path = MODELS_DIR / "ranking_evaluation.json"
    ranking_summary = (
        json.loads(ranking_eval_path.read_text(encoding="utf-8"))
        if ranking_eval_path.exists()
        else None
    )

    metadata = {
        "model_name": "Haystack L1 Logistic Regression Relevance Scorer",
        "model_version": "1.0.0",
        "packaged_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_artifact": "models/tuned_model.pkl",
        "production_artifact": "models/production_pipeline.pkl",
        "pipeline_steps": list(reloaded_pipeline.named_steps.keys()),
        "feature_names": list(MODEL_FEATURES),
        "n_features": len(MODEL_FEATURES),
        "active_nonzero_features": [
            feat
            for feat, coef in zip(
                MODEL_FEATURES, reloaded_pipeline.named_steps["model"].coef_[0]
            )
            if abs(float(coef)) > 1e-12
        ],
        "best_hyperparameters": tuning_summary["best_params"],
        "selection_rationale": tuning_summary["recommendation_rationale"],
        "dataset_provenance": {
            "name": "CYNARIS Synthetic Educational KB v1.0",
            "corpus_documents": 180,
            "categories": 12,
            "relevance_pairs": 360,
            "train_queries": 27,
            "heldout_test_queries": 9,
            "note": "Synthetic educational dataset; no external citations fabricated.",
        },
        "classification_metrics": {
            "cv_f1_mean": tuning_summary["tuned_cv"]["f1_mean"],
            "cv_f1_std": tuning_summary["tuned_cv"]["f1_std"],
            "cv_roc_auc_mean": tuning_summary["tuned_cv"]["roc_auc_mean"],
            "cv_roc_auc_std": tuning_summary["tuned_cv"]["roc_auc_std"],
            "test_accuracy": tuning_summary["tuned_holdout"]["accuracy"],
            "test_precision": tuning_summary["tuned_holdout"]["precision"],
            "test_recall": tuning_summary["tuned_holdout"]["recall"],
            "test_f1": tuning_summary["tuned_holdout"]["f1"],
            "test_roc_auc": tuning_summary["tuned_holdout"]["roc_auc"],
        },
        "ranking_metrics_snapshot": (
            ranking_summary["aggregate_results"] if ranking_summary else None
        ),
        "package_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "haystack-ai": haystack.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "parity_check": {
            "verified_rows": int(len(X_test)),
            "max_abs_prob_diff": float(np.max(np.abs(orig_probs - prod_probs))),
            "predictions_exact_match": True,
        },
        "limitations": [
            "Trained on synthetic educational documents and curated relevance labels.",
            "Estimated relevance probabilities are NOT calibrated real-world confidence percentages.",
            "Strong L1 regularization retains only bm25_score and query_doc_jaccard as active weights.",
            "Held-out query set (n=9) has been evaluated across prior phases (not a blind final test).",
        ],
    }

    PRODUCTION_META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Packaged: {PRODUCTION_MODEL_PATH}")
    print(f"Metadata: {PRODUCTION_META_PATH}")
    print(f"Verified exact parity across {len(X_test)} held-out rows (max diff = {metadata['parity_check']['max_abs_prob_diff']}).")
    return metadata


if __name__ == "__main__":
    package_production_model()

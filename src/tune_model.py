"""Week 4 Day 2 — Hyperparameter tuning & baseline-vs-tuned comparison.

Tunes the Phase 4 best classifier (Logistic Regression pipeline) using
``RandomizedSearchCV`` (``n_iter=20``, 5-fold ``StratifiedGroupKFold``,
``random_state=42``, primary scoring = F1) strictly on the training queries.

Saves ``models/tuned_model.pkl`` using ``joblib`` without overwriting
``models/best_model.pkl``.

Run with:
    venv\\Scripts\\python.exe src\\tune_model.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate_models import load_verified_splits
from src.modeling import (
    CV_SPLITS,
    GROUP_COLUMN,
    MODEL_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    load_pickle,
)

MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
BEST_MODEL_PKL = MODELS_DIR / "best_model.pkl"
TUNED_MODEL_PKL = MODELS_DIR / "tuned_model.pkl"


def build_tunable_lr_pipeline() -> Pipeline:
    """Create unfitted Logistic Regression pipeline matching Phase 4 step names."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )


def get_param_distributions() -> List[Dict[str, Any]]:
    """Valid solver/penalty/C/class_weight combinations for scikit-learn 1.7.2."""
    c_values = [0.005, 0.01, 0.03, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0]
    cw_values = [None, "balanced", {0: 1.0, 1: 1.25}, {0: 1.0, 1: 1.5}, {0: 1.0, 1: 2.0}]

    return [
        {
            "model__solver": ["lbfgs"],
            "model__penalty": ["l2"],
            "model__C": c_values,
            "model__class_weight": cw_values,
        },
        {
            "model__solver": ["liblinear"],
            "model__penalty": ["l1", "l2"],
            "model__C": c_values,
            "model__class_weight": cw_values,
        },
        {
            "model__solver": ["saga"],
            "model__penalty": ["l1", "l2"],
            "model__C": c_values,
            "model__class_weight": cw_values,
        },
    ]


def evaluate_on_holdout(model: Pipeline, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict[str, Any]:
    """Compute full classification metrics on the held-out query groups."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["irrelevant (0)", "relevant (1)"], zero_division=0
        ),
        "y_proba": y_proba,
    }


def _json_safe_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Convert dict class_weight integer keys to strings for clean JSON serialization."""
    clean: Dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, dict):
            clean[k] = {str(dk): float(dv) for dk, dv in v.items()}
        elif isinstance(v, (np.floating, np.integer)):
            clean[k] = v.item()
        else:
            clean[k] = v
    return clean


def plot_baseline_vs_tuned(comp_df: pd.DataFrame, output_path: Path) -> None:
    """Plot baseline vs tuned CV and held-out metrics side by side."""
    metrics = ["CV F1", "CV ROC-AUC", "Test Acc", "Test Prec", "Test Rec", "Test F1", "Test ROC-AUC"]
    base_vals = [
        float(comp_df.loc[comp_df["metric"] == m, "baseline"].iloc[0]) for m in metrics
    ]
    tuned_vals = [
        float(comp_df.loc[comp_df["metric"] == m, "tuned"].iloc[0]) for m in metrics
    ]

    x = np.arange(len(metrics))
    width = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    b1 = ax.bar(x - width / 2, base_vals, width, label="Baseline Logistic Regression", color="#2E6F95")
    b2 = ax.bar(x + width / 2, tuned_vals, width, label="Tuned Logistic Regression", color="#DD8452")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_title("Baseline vs. Tuned Logistic Regression Performance")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def plot_single_confusion_matrix(cm: np.ndarray, title: str, output_path: Path) -> None:
    """Plot a crisp confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
    ax.set_title(title)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0 (Irr)", "Pred 1 (Rel)"])
    ax.set_yticklabels(["True 0 (Irr)", "True 1 (Rel)"])
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14,
                fontweight="bold",
            )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def plot_baseline_vs_tuned_roc(
    y_test: np.ndarray,
    base_proba: np.ndarray,
    base_auc: float,
    tuned_proba: np.ndarray,
    tuned_auc: float,
    output_path: Path,
) -> None:
    """Plot overlaid held-out ROC curves for baseline and tuned models."""
    fpr_b, tpr_b, _ = roc_curve(y_test, base_proba)
    fpr_t, tpr_t, _ = roc_curve(y_test, tuned_proba)

    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.plot(fpr_b, tpr_b, linewidth=2.2, color="#2E6F95", label=f"Baseline LR (AUC = {base_auc:.4f})")
    ax.plot(fpr_t, tpr_t, linewidth=2.0, linestyle="--", color="#DD8452", label=f"Tuned LR (AUC = {tuned_auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray", label="Random baseline (AUC = 0.5000)")
    ax.set_title("Held-Out ROC Curve: Baseline vs. Tuned Logistic Regression")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def run_tuning() -> Dict[str, Any]:
    """Execute RandomizedSearchCV strictly on train queries and compare vs baseline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    _, train_df, test_df = load_verified_splits()
    X_train = train_df[MODEL_FEATURES]
    y_train = train_df[TARGET_COLUMN].astype(int)
    groups_train = train_df[GROUP_COLUMN]

    X_test = test_df[MODEL_FEATURES]
    y_test = test_df[TARGET_COLUMN].astype(int).to_numpy()

    cv = StratifiedGroupKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "f1": "f1",
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
    }

    search = RandomizedSearchCV(
        estimator=build_tunable_lr_pipeline(),
        param_distributions=get_param_distributions(),
        n_iter=20,
        scoring=scoring,
        refit="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,  # Windows-safe deterministic execution; 100 tiny fits run in < 1s
        return_train_score=True,
        error_score="raise",
    )

    t0 = time.perf_counter()
    search.fit(X_train, y_train, groups=groups_train)
    duration_sec = time.perf_counter() - t0

    # Save full search results sorted by rank_test_f1.
    cv_res_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_f1").reset_index(drop=True)
    keep_cols = [
        "rank_test_f1",
        "param_model__solver",
        "param_model__penalty",
        "param_model__C",
        "param_model__class_weight",
        "mean_test_f1",
        "std_test_f1",
        "mean_train_f1",
        "mean_test_roc_auc",
        "std_test_roc_auc",
        "mean_test_accuracy",
        "std_test_accuracy",
        "mean_test_precision",
        "mean_test_recall",
        "mean_fit_time",
    ]
    cv_res_df = cv_res_df[[c for c in keep_cols if c in cv_res_df.columns]].copy()
    search_csv = MODELS_DIR / "hyperparameter_search_results.csv"
    cv_res_df.to_csv(search_csv, index=False, encoding="utf-8")

    # Save tuned full pipeline using joblib (do NOT overwrite models/best_model.pkl).
    tuned_model: Pipeline = search.best_estimator_
    joblib.dump(tuned_model, TUNED_MODEL_PKL)

    # Compare baseline vs tuned on exact same held-out test split and CV stats.
    baseline_model = load_pickle(BEST_MODEL_PKL)
    base_holdout = evaluate_on_holdout(baseline_model, X_test, y_test)
    tuned_holdout = evaluate_on_holdout(tuned_model, X_test, y_test)

    # Retrieve baseline CV metrics computed on exact same folds from Day 1 CSV.
    cv_day1_df = pd.read_csv(MODELS_DIR / "cross_validation_results.csv")
    base_cv_mean = cv_day1_df.loc[cv_day1_df["fold"] == "mean"].iloc[0]
    base_cv_std = cv_day1_df.loc[cv_day1_df["fold"] == "std"].iloc[0]

    best_idx = int(search.best_index_)
    tuned_cv = {
        "f1_mean": float(search.cv_results_["mean_test_f1"][best_idx]),
        "f1_std": float(search.cv_results_["std_test_f1"][best_idx]),
        "roc_auc_mean": float(search.cv_results_["mean_test_roc_auc"][best_idx]),
        "roc_auc_std": float(search.cv_results_["std_test_roc_auc"][best_idx]),
        "accuracy_mean": float(search.cv_results_["mean_test_accuracy"][best_idx]),
        "accuracy_std": float(search.cv_results_["std_test_accuracy"][best_idx]),
        "precision_mean": float(search.cv_results_["mean_test_precision"][best_idx]),
        "precision_std": float(search.cv_results_["std_test_precision"][best_idx]),
        "recall_mean": float(search.cv_results_["mean_test_recall"][best_idx]),
        "recall_std": float(search.cv_results_["std_test_recall"][best_idx]),
    }

    comp_rows = [
        ("CV F1", float(base_cv_mean["f1"]), tuned_cv["f1_mean"], float(base_cv_std["f1"]), tuned_cv["f1_std"]),
        ("CV ROC-AUC", float(base_cv_mean["roc_auc"]), tuned_cv["roc_auc_mean"], float(base_cv_std["roc_auc"]), tuned_cv["roc_auc_std"]),
        ("CV Accuracy", float(base_cv_mean["accuracy"]), tuned_cv["accuracy_mean"], float(base_cv_std["accuracy"]), tuned_cv["accuracy_std"]),
        ("CV Precision", float(base_cv_mean["precision"]), tuned_cv["precision_mean"], float(base_cv_std["precision"]), tuned_cv["precision_std"]),
        ("CV Recall", float(base_cv_mean["recall"]), tuned_cv["recall_mean"], float(base_cv_std["recall"]), tuned_cv["recall_std"]),
        ("Test Acc", base_holdout["accuracy"], tuned_holdout["accuracy"], np.nan, np.nan),
        ("Test Prec", base_holdout["precision"], tuned_holdout["precision"], np.nan, np.nan),
        ("Test Rec", base_holdout["recall"], tuned_holdout["recall"], np.nan, np.nan),
        ("Test F1", base_holdout["f1"], tuned_holdout["f1"], np.nan, np.nan),
        ("Test ROC-AUC", base_holdout["roc_auc"], tuned_holdout["roc_auc"], np.nan, np.nan),
    ]
    comp_df = pd.DataFrame(
        [
            {
                "metric": m,
                "baseline": round(b, 6),
                "baseline_std": round(bs, 6) if not np.isnan(bs) else np.nan,
                "tuned": round(t, 6),
                "tuned_std": round(ts, 6) if not np.isnan(ts) else np.nan,
                "delta_abs": round(t - b, 6),
                "delta_pp": round((t - b) * 100.0, 2),
            }
            for m, b, t, bs, ts in comp_rows
        ]
    )
    comp_csv = MODELS_DIR / "baseline_vs_tuned.csv"
    comp_df.to_csv(comp_csv, index=False, encoding="utf-8")

    # Figures
    plot_baseline_vs_tuned(comp_df, FIGURES_DIR / "week4_baseline_vs_tuned.png")
    plot_single_confusion_matrix(
        np.array(tuned_holdout["confusion_matrix"]),
        "Tuned Logistic Regression — Held-Out CM",
        FIGURES_DIR / "week4_tuned_confusion_matrix.png",
    )
    plot_baseline_vs_tuned_roc(
        y_test,
        base_holdout["y_proba"],
        base_holdout["roc_auc"],
        tuned_holdout["y_proba"],
        tuned_holdout["roc_auc"],
        FIGURES_DIR / "week4_baseline_vs_tuned_roc.png",
    )

    # Recommendation logic: prefer tuned ONLY if CV F1 improves meaningfully (> 0.01)
    # without hurting CV ROC-AUC substantially; otherwise note tradeoff clearly.
    cv_f1_gain = tuned_cv["f1_mean"] - float(base_cv_mean["f1"])
    cv_auc_gain = tuned_cv["roc_auc_mean"] - float(base_cv_mean["roc_auc"])
    if cv_f1_gain >= 0.01 and cv_auc_gain >= -0.01:
        recommended = "tuned_model.pkl"
        rec_reason = (
            f"Tuned Logistic Regression improved train-only grouped CV F1 by {cv_f1_gain*100:+.2f} pp "
            f"with CV ROC-AUC delta {cv_auc_gain*100:+.2f} pp."
        )
    elif cv_f1_gain > 0:
        recommended = "best_model.pkl (baseline retained — marginal CV difference)"
        rec_reason = (
            f"Tuned model CV F1 changed by only {cv_f1_gain*100:+.2f} pp (well within fold std "
            f"±{float(base_cv_std['f1'])*100:.2f} pp); retaining simpler default baseline is reasonable."
        )
    else:
        recommended = "best_model.pkl (baseline retained)"
        rec_reason = (
            f"Tuned model did not beat baseline on train-only CV F1 ({cv_f1_gain*100:+.2f} pp); "
            f"retaining baseline."
        )

    summary = {
        "search_method": "RandomizedSearchCV",
        "n_iter": 20,
        "cv_strategy": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
        "primary_scoring": "f1",
        "random_state": RANDOM_STATE,
        "training_duration_seconds": round(duration_sec, 3),
        "n_candidates_evaluated": int(len(cv_res_df)),
        "best_params": _json_safe_params(search.best_params_),
        "best_cv_f1": round(float(search.best_score_), 6),
        "baseline_cv": {
            "f1_mean": float(base_cv_mean["f1"]),
            "f1_std": float(base_cv_std["f1"]),
            "roc_auc_mean": float(base_cv_mean["roc_auc"]),
            "roc_auc_std": float(base_cv_std["roc_auc"]),
            "accuracy_mean": float(base_cv_mean["accuracy"]),
            "accuracy_std": float(base_cv_std["accuracy"]),
        },
        "tuned_cv": {k: round(v, 6) for k, v in tuned_cv.items()},
        "baseline_holdout": {k: v for k, v in base_holdout.items() if k != "y_proba"},
        "tuned_holdout": {k: v for k, v in tuned_holdout.items() if k != "y_proba"},
        "cv_f1_delta_pp": round(cv_f1_gain * 100.0, 2),
        "cv_roc_auc_delta_pp": round(cv_auc_gain * 100.0, 2),
        "recommended_for_phase6": recommended,
        "recommendation_rationale": rec_reason,
    }
    summary_json = MODELS_DIR / "tuning_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Week 4 Day 2: RandomizedSearchCV Summary ===")
    print(f"  Candidates evaluated: {len(cv_res_df)} | Duration: {duration_sec:.3f}s")
    print(f"  Best params: {summary['best_params']}")
    print(f"  Best CV F1:  {summary['best_cv_f1']:.4f} ± {tuned_cv['f1_std']:.4f}")
    print("\n=== Baseline vs Tuned Comparison ===")
    print(comp_df.to_string(index=False))
    print(f"\nRecommendation for Phase 6: {recommended}")
    print(f"  {rec_reason}")
    return summary


if __name__ == "__main__":
    run_tuning()

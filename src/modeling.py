"""Modular ML relevance scoring utilities for Phase 4 (Week 3).

Uses the existing project corpus (``data/cleaned_dataset.csv``) and curated
query-document relevance pairs (``data/relevance_pairs.csv``) with strict
query-grouped train/test splitting and pipeline-scoped preprocessing.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from src.features import (
    ID_AND_AUDIT_COLUMNS,
    TARGET_COLUMN,
    TEXT_COLUMNS,
    compute_query_document_features,
)
from src.ingestion import (
    dataframe_to_haystack_documents,
    index_documents,
    load_csv_documents,
)

RANDOM_STATE = 42
TEST_SIZE = 0.25  # 27 train queries (270 pairs) / 9 held-out test queries (90 pairs)
CV_SPLITS = 5
GROUP_COLUMN = "query_id"

# Explicit numerical ML input features (zero IDs, text, labels, or audit cols).
MODEL_FEATURES: List[str] = [
    "bm25_score",
    "query_doc_token_overlap",
    "query_doc_jaccard",
    "query_length",
    "word_count",
    "char_count",
    "avg_word_length",
    "unique_word_ratio",
    "keyword_count",
]

# Higher value = simpler / more interpretable model (tie-breaker only).
SIMPLICITY_RANK: Dict[str, int] = {
    "logistic_regression": 3,
    "decision_tree": 2,
    "random_forest": 1,
}


def assert_no_leakage(feature_columns: List[str]) -> None:
    """Verify ML input features exclude IDs, raw text, target, and audit fields."""
    forbidden = set(ID_AND_AUDIT_COLUMNS + TEXT_COLUMNS + [TARGET_COLUMN, "split", "category"])
    overlap = set(feature_columns) & forbidden
    if overlap:
        raise ValueError(f"Potential data leakage in feature columns: {sorted(overlap)}")


def prepare_ml_training_dataset(
    cleaned_csv: str | Path,
    pairs_csv: str | Path,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build the 360-row query-document feature dataset with query-grouped splits.

    Returns:
        Tuple of ``(ml_df, query_splits_df)``.
    """
    assert_no_leakage(MODEL_FEATURES)

    cleaned_df = load_csv_documents(cleaned_csv)
    pairs_df = load_csv_documents(pairs_csv)

    # Single consistent Haystack InMemoryDocumentStore for BM25 feature generation.
    haystack_docs = dataframe_to_haystack_documents(cleaned_df)
    document_store = index_documents(haystack_docs)

    ml_df = compute_query_document_features(
        pairs_df=pairs_df,
        docs_df=cleaned_df,
        document_store=document_store,
    )

    if ml_df[TARGET_COLUMN].isna().any():
        raise ValueError("Missing values detected in relevance_label target column.")

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(
        splitter.split(ml_df[MODEL_FEATURES], ml_df[TARGET_COLUMN], groups=ml_df[GROUP_COLUMN])
    )

    ml_df = ml_df.copy()
    ml_df["split"] = "train"
    ml_df.loc[ml_df.index[test_idx], "split"] = "test"

    # Hard assertion: zero query overlap between train and test.
    train_queries = set(ml_df.loc[ml_df["split"] == "train", GROUP_COLUMN])
    test_queries = set(ml_df.loc[ml_df["split"] == "test", GROUP_COLUMN])
    assert train_queries.isdisjoint(test_queries), (
        f"Query leakage detected between splits: {train_queries & test_queries}"
    )

    # Compact ordered columns for ml_training_dataset.csv
    ordered_cols = [
        "pair_id",
        "query_id",
        "document_id",
        "category",
        "split",
        *MODEL_FEATURES,
        TARGET_COLUMN,
    ]
    ml_df = ml_df[ordered_cols].sort_values(["query_id", "pair_id"]).reset_index(drop=True)

    # Reusable query split assignment table for Phase 5.
    query_text_map = pairs_df.groupby(GROUP_COLUMN)["query"].first().to_dict()
    query_splits_df = (
        ml_df.groupby([GROUP_COLUMN, "split"], as_index=False)
        .agg(
            n_pairs=(TARGET_COLUMN, "size"),
            n_relevant=(TARGET_COLUMN, "sum"),
        )
        .sort_values(GROUP_COLUMN)
        .reset_index(drop=True)
    )
    query_splits_df["n_irrelevant"] = query_splits_df["n_pairs"] - query_splits_df["n_relevant"]
    query_splits_df["query"] = query_splits_df[GROUP_COLUMN].map(query_text_map)
    query_splits_df = query_splits_df[
        [GROUP_COLUMN, "query", "split", "n_pairs", "n_relevant", "n_irrelevant"]
    ]

    return ml_df, query_splits_df


def build_linear_regression_pipeline() -> Pipeline:
    """Educational continuous regression baseline pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )


def build_logistic_regression_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Balanced Logistic Regression pipeline with train-only scaling."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_decision_tree_pipeline(
    max_depth: int = 4, random_state: int = RANDOM_STATE
) -> Pipeline:
    """Interpretable balanced Decision Tree pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                DecisionTreeClassifier(
                    max_depth=max_depth,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(
    n_estimators: int = 100, random_state: int = RANDOM_STATE
) -> Pipeline:
    """Balanced Random Forest pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression metrics (MAE, MSE, RMSE, R^2)."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(1.0 - mse / np.var(y_true)) if np.var(y_true) > 0 else 0.0,
    }


def evaluate_classification(
    y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
) -> Dict[str, Any]:
    """Compute binary classification metrics on a given split."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["irrelevant (0)", "relevant (1)"], zero_division=0
        ),
    }


def run_grouped_cv(
    pipeline_builder,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    n_splits: int = CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> Dict[str, float]:
    """Evaluate a fresh pipeline per fold via StratifiedGroupKFold on train only."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores: Dict[str, List[float]] = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "roc_auc": [],
    }

    for fold_train_idx, fold_val_idx in cv.split(X_train, y_train, groups_train):
        # Confirm strict query isolation inside every CV fold.
        tr_q = set(groups_train.iloc[fold_train_idx])
        va_q = set(groups_train.iloc[fold_val_idx])
        assert tr_q.isdisjoint(va_q), "Query overlap inside CV fold!"

        model = pipeline_builder()
        model.fit(X_train.iloc[fold_train_idx], y_train.iloc[fold_train_idx])
        preds = model.predict(X_train.iloc[fold_val_idx])
        probas = model.predict_proba(X_train.iloc[fold_val_idx])[:, 1]
        y_val = y_train.iloc[fold_val_idx]

        scores["accuracy"].append(float(accuracy_score(y_val, preds)))
        scores["precision"].append(float(precision_score(y_val, preds, zero_division=0)))
        scores["recall"].append(float(recall_score(y_val, preds, zero_division=0)))
        scores["f1"].append(float(f1_score(y_val, preds, zero_division=0)))
        scores["roc_auc"].append(float(roc_auc_score(y_val, probas)))

    summary: Dict[str, float] = {}
    for metric_name, vals in scores.items():
        summary[f"cv_{metric_name}_mean"] = float(np.mean(vals))
        summary[f"cv_{metric_name}_std"] = float(np.std(vals))
    return summary


def select_best_classifier(classification_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Select best classifier by train-only CV F1, then CV ROC-AUC, then simplicity."""
    return max(
        classification_rows,
        key=lambda row: (
            round(row["cv_f1_mean"], 6),
            round(row["cv_roc_auc_mean"], 6),
            SIMPLICITY_RANK.get(row["model_name"], 0),
        ),
    )


def save_pickle(obj: Any, path: str | Path) -> None:
    """Persist object with standard pickle protocol (compatible with pickle and joblib)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: str | Path) -> Any:
    """Load a pickled sklearn pipeline."""
    with open(Path(path), "rb") as f:
        return pickle.load(f)


def export_tree_rules(tree_pipeline: Pipeline, feature_names: List[str]) -> str:
    """Export human-readable Decision Tree rules using sklearn.tree.export_text."""
    clf: DecisionTreeClassifier = tree_pipeline.named_steps["model"]
    return export_text(clf, feature_names=feature_names, decimals=4)


def plot_linear_regression_diagnostics(
    y_test: np.ndarray, y_pred_test: np.ndarray, output_path: Path
) -> None:
    """Plot held-out actual vs predicted scores and residuals for Linear Regression."""
    residuals = y_test - y_pred_test
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    jitter = np.random.default_rng(RANDOM_STATE).uniform(-0.04, 0.04, size=len(y_test))
    axes[0].scatter(y_test + jitter, y_pred_test, alpha=0.65, color="#2E6F95", edgecolors="white")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="crimson", label="Ideal y = ŷ")
    axes[0].set_title("Linear Regression: Actual vs Predicted (Held-Out)")
    axes[0].set_xlabel("Actual Relevance Label (0 or 1, slight jitter)")
    axes[0].set_ylabel("Predicted Continuous Score")
    axes[0].set_xticks([0, 1])
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(residuals, bins=16, color="#DD8452", edgecolor="white")
    axes[1].axvline(0.0, color="black", linestyle="--")
    axes[1].set_title("Residual Distribution (Actual − Predicted)")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def plot_classification_comparison(
    rows: List[Dict[str, Any]], output_path: Path
) -> None:
    """Plot CV F1/ROC-AUC (with std error bars) and held-out test metrics."""
    labels = [r["display_name"] for r in rows]
    x = np.arange(len(labels))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    cv_f1 = [r["cv_f1_mean"] for r in rows]
    cv_f1_std = [r["cv_f1_std"] for r in rows]
    cv_auc = [r["cv_roc_auc_mean"] for r in rows]
    cv_auc_std = [r["cv_roc_auc_std"] for r in rows]

    axes[0].bar(x - width / 2, cv_f1, width, yerr=cv_f1_std, capsize=4, label="CV F1", color="#2E6F95")
    axes[0].bar(x + width / 2, cv_auc, width, yerr=cv_auc_std, capsize=4, label="CV ROC-AUC", color="#55A868")
    axes[0].set_title("Training-Only StratifiedGroupKFold (5-fold)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=10)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("Score (mean ± std)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    test_acc = [r["test_accuracy"] for r in rows]
    test_f1 = [r["test_f1"] for r in rows]
    test_auc = [r["test_roc_auc"] for r in rows]
    axes[1].bar(x - width, test_acc, width, label="Test Acc", color="#4C72B0")
    axes[1].bar(x, test_f1, width, label="Test F1", color="#DD8452")
    axes[1].bar(x + width, test_auc, width, label="Test ROC-AUC", color="#55A868")
    axes[1].set_title("Held-Out Query-Grouped Test Set")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=10)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def plot_confusion_matrices(
    cms: Dict[str, np.ndarray], output_path: Path
) -> None:
    """Plot side-by-side held-out confusion matrices for all classifiers."""
    fig, axes = plt.subplots(1, len(cms), figsize=(4.0 * len(cms), 3.6))
    if len(cms) == 1:
        axes = [axes]

    for ax, (name, cm) in zip(axes, cms.items()):
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
        ax.set_title(name)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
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
                    fontsize=12,
                    fontweight="bold",
                )
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Held-Out Test Set Confusion Matrices", y=1.02)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray, float]], output_path: Path
) -> None:
    """Plot overlaid held-out ROC curves for all classifiers."""
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    colors = ["#2E6F95", "#DD8452", "#55A868"]
    for color, (name, (y_true, y_proba, auc_val)) in zip(colors, roc_data.items()):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        ax.plot(fpr, tpr, linewidth=2.0, color=color, label=f"{name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline (AUC = 0.5000)")
    ax.set_title("Held-Out ROC Curves (Query-Grouped Test Split)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def plot_feature_importances(
    importances: np.ndarray,
    feature_names: List[str],
    title: str,
    output_path: Path,
    color: str = "#2E6F95",
) -> None:
    """Plot sorted horizontal bar chart of model feature importances."""
    order = np.argsort(importances)
    sorted_names = [feature_names[i] for i in order]
    sorted_vals = importances[order]

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    bars = ax.barh(sorted_names, sorted_vals, color=color)
    ax.set_title(title)
    ax.set_xlabel("Feature Importance")
    ax.set_xlim(0, max(float(sorted_vals.max()) * 1.18, 0.05))
    for bar, val in zip(bars, sorted_vals):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=130)
    plt.close(fig)


def save_json(payload: Dict[str, Any], path: Path) -> None:
    """Write formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

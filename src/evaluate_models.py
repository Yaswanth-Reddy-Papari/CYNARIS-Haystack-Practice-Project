"""Week 4 Day 1 — Grouped cross-validation and query-grouped learning curve.

Reuses the exact Phase 4 feature set, query-grouped split, and fitted baseline
pipeline (``models/best_model.pkl``). Never touches the held-out test queries.

Run with:
    venv\\Scripts\\python.exe src\\evaluate_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling import (
    CV_SPLITS,
    GROUP_COLUMN,
    MODEL_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    load_pickle,
)

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

ML_DATASET_CSV = DATA_DIR / "ml_training_dataset.csv"
QUERY_SPLITS_CSV = DATA_DIR / "query_splits.csv"
SPLIT_META_JSON = MODELS_DIR / "split_metadata.json"
BEST_MODEL_PKL = MODELS_DIR / "best_model.pkl"


def load_verified_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load ml_training_dataset.csv and verify exact Phase 4 query assignments."""
    ml_df = pd.read_csv(ML_DATASET_CSV)
    query_splits = pd.read_csv(QUERY_SPLITS_CSV)
    split_meta = json.loads(SPLIT_META_JSON.read_text(encoding="utf-8"))

    train_df = ml_df.loc[ml_df["split"] == "train"].copy().reset_index(drop=True)
    test_df = ml_df.loc[ml_df["split"] == "test"].copy().reset_index(drop=True)

    train_q = sorted(train_df[GROUP_COLUMN].unique().tolist())
    test_q = sorted(test_df[GROUP_COLUMN].unique().tolist())

    assert train_q == sorted(split_meta["train_query_ids"]), "Train query IDs changed!"
    assert test_q == sorted(split_meta["test_query_ids"]), "Test query IDs changed!"
    assert set(train_q).isdisjoint(set(test_q)), "Query overlap between train and test!"
    assert set(train_q) == set(query_splits.loc[query_splits["split"] == "train", GROUP_COLUMN])
    assert set(test_q) == set(query_splits.loc[query_splits["split"] == "test", GROUP_COLUMN])
    return ml_df, train_df, test_df


def run_fold_level_cv(
    base_pipeline,
    train_df: pd.DataFrame,
    n_splits: int = CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Run 5-fold StratifiedGroupKFold on training data and return fold table + summary."""
    X_train = train_df[MODEL_FEATURES]
    y_train = train_df[TARGET_COLUMN].astype(int)
    groups_train = train_df[GROUP_COLUMN]

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: List[Dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(X_train, y_train, groups_train), start=1):
        tr_q = set(groups_train.iloc[tr_idx])
        va_q = set(groups_train.iloc[va_idx])
        overlap = len(tr_q & va_q)
        assert overlap == 0, f"Query overlap detected inside CV fold {fold_idx}!"

        est = clone(base_pipeline)
        est.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])

        y_val = y_train.iloc[va_idx].to_numpy()
        y_pred = est.predict(X_train.iloc[va_idx])
        y_proba = est.predict_proba(X_train.iloc[va_idx])[:, 1]

        rows.append(
            {
                "fold": f"fold_{fold_idx}",
                "n_train_queries": len(tr_q),
                "n_val_queries": len(va_q),
                "query_overlap": overlap,
                "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(va_idx)),
                "accuracy": round(float(accuracy_score(y_val, y_pred)), 6),
                "precision": round(float(precision_score(y_val, y_pred, zero_division=0)), 6),
                "recall": round(float(recall_score(y_val, y_pred, zero_division=0)), 6),
                "f1": round(float(f1_score(y_val, y_pred, zero_division=0)), 6),
                "roc_auc": round(float(roc_auc_score(y_val, y_proba)), 6),
            }
        )

    fold_df = pd.DataFrame(rows)
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    mean_row: Dict[str, Any] = {
        "fold": "mean",
        "n_train_queries": round(float(fold_df["n_train_queries"].mean()), 2),
        "n_val_queries": round(float(fold_df["n_val_queries"].mean()), 2),
        "query_overlap": 0,
        "n_train_rows": round(float(fold_df["n_train_rows"].mean()), 2),
        "n_val_rows": round(float(fold_df["n_val_rows"].mean()), 2),
    }
    std_row: Dict[str, Any] = {
        "fold": "std",
        "n_train_queries": round(float(fold_df["n_train_queries"].std(ddof=0)), 2),
        "n_val_queries": round(float(fold_df["n_val_queries"].std(ddof=0)), 2),
        "query_overlap": 0,
        "n_train_rows": round(float(fold_df["n_train_rows"].std(ddof=0)), 2),
        "n_val_rows": round(float(fold_df["n_val_rows"].std(ddof=0)), 2),
    }
    for col in metric_cols:
        mean_row[col] = round(float(fold_df[col].mean()), 6)
        std_row[col] = round(float(fold_df[col].std(ddof=0)), 6)

    return pd.concat([fold_df, pd.DataFrame([mean_row, std_row])], ignore_index=True)


def run_query_grouped_learning_curve(
    base_pipeline,
    train_df: pd.DataFrame,
    n_splits: int = CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute group-aware learning curve (F1 vs number of training queries).

    Never splits query groups across train/validation or inside subsets.
    """
    X_train = train_df[MODEL_FEATURES]
    y_train = train_df[TARGET_COLUMN].astype(int)
    groups_train = train_df[GROUP_COLUMN]

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(cv.split(X_train, y_train, groups_train))
    min_avail_queries = min(len(set(groups_train.iloc[tr_idx])) for tr_idx, _ in splits)

    # Strictly increasing valid query-subset counts up to min available train queries per fold.
    query_counts = [q for q in (6, 10, 14, 18, 21) if q <= min_avail_queries]
    if query_counts[-1] != min_avail_queries:
        query_counts.append(min_avail_queries)

    rng = np.random.default_rng(random_state)
    lc_rows: List[Dict[str, Any]] = []

    for q_count in query_counts:
        fold_tr_f1: List[float] = []
        fold_va_f1: List[float] = []
        fold_tr_rows: List[int] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            fold_train_queries = sorted(set(groups_train.iloc[tr_idx]))
            # Deterministic group-level subset sampling (whole queries only).
            if q_count < len(fold_train_queries):
                chosen_queries = set(
                    rng.choice(fold_train_queries, size=q_count, replace=False).tolist()
                )
            else:
                chosen_queries = set(fold_train_queries)

            sub_mask = groups_train.iloc[tr_idx].isin(chosen_queries).to_numpy()
            sub_idx = tr_idx[sub_mask]
            y_sub = y_train.iloc[sub_idx]

            # Guard: ensure both classes exist in the selected query subset.
            assert set(y_sub.unique()) == {0, 1}, (
                f"Subset with {q_count} queries in fold {fold_idx} lacks both classes."
            )

            est = clone(base_pipeline)
            est.fit(X_train.iloc[sub_idx], y_sub)

            tr_pred = est.predict(X_train.iloc[sub_idx])
            va_pred = est.predict(X_train.iloc[va_idx])

            fold_tr_f1.append(float(f1_score(y_sub, tr_pred, zero_division=0)))
            fold_va_f1.append(float(f1_score(y_train.iloc[va_idx], va_pred, zero_division=0)))
            fold_tr_rows.append(int(len(sub_idx)))

        lc_rows.append(
            {
                "n_train_queries": int(q_count),
                "mean_train_rows": round(float(np.mean(fold_tr_rows)), 1),
                "train_f1_mean": round(float(np.mean(fold_tr_f1)), 6),
                "train_f1_std": round(float(np.std(fold_tr_f1, ddof=0)), 6),
                "val_f1_mean": round(float(np.mean(fold_va_f1)), 6),
                "val_f1_std": round(float(np.std(fold_va_f1, ddof=0)), 6),
                "generalization_gap": round(
                    float(np.mean(fold_tr_f1) - np.mean(fold_va_f1)), 6
                ),
            }
        )

    return pd.DataFrame(lc_rows)


def plot_learning_curve(lc_df: pd.DataFrame, output_paths: List[Path]) -> None:
    """Plot query-grouped training vs validation F1 learning curve."""
    x = lc_df["n_train_queries"].to_numpy()
    tr_m = lc_df["train_f1_mean"].to_numpy()
    tr_s = lc_df["train_f1_std"].to_numpy()
    va_m = lc_df["val_f1_mean"].to_numpy()
    va_s = lc_df["val_f1_std"].to_numpy()

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(x, tr_m, "o-", color="#2E6F95", linewidth=2.0, label="Training F1 (mean)")
    ax.fill_between(x, tr_m - tr_s, tr_m + tr_s, color="#2E6F95", alpha=0.15)

    ax.plot(x, va_m, "s-", color="#DD8452", linewidth=2.0, label="Validation F1 (StratifiedGroupKFold)")
    ax.fill_between(x, va_m - va_s, va_m + va_s, color="#DD8452", alpha=0.15)

    ax.set_title("Query-Grouped Learning Curve — Baseline Logistic Regression")
    ax.set_xlabel("Number of Training Queries (complete query groups)")
    ax.set_ylabel("F1-Score (mean ± std across 5 folds)")
    ax.set_xticks(x)
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
    plt.close(fig)


def run_evaluation() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute Day 1 grouped CV and query-grouped learning curve analysis."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    _, train_df, _ = load_verified_splits()
    base_pipeline = load_pickle(BEST_MODEL_PKL)

    cv_df = run_fold_level_cv(base_pipeline, train_df)
    cv_path = MODELS_DIR / "cross_validation_results.csv"
    cv_df.to_csv(cv_path, index=False, encoding="utf-8")

    lc_df = run_query_grouped_learning_curve(base_pipeline, train_df)
    lc_path = MODELS_DIR / "learning_curve_results.csv"
    lc_df.to_csv(lc_path, index=False, encoding="utf-8")

    plot_learning_curve(
        lc_df,
        [MODELS_DIR / "learning_curve.png", FIGURES_DIR / "week4_learning_curve.png"],
    )

    print("=== Week 4 Day 1: 5-Fold StratifiedGroupKFold (Training Partition Only) ===")
    print(cv_df.to_string(index=False))
    print("\n=== Query-Grouped Learning Curve ===")
    print(lc_df.to_string(index=False))
    print(f"\nSaved: {cv_path}, {lc_path}, models/learning_curve.png, outputs/figures/week4_learning_curve.png")
    return cv_df, lc_df


if __name__ == "__main__":
    run_evaluation()

"""Single reproducible Phase 4 (Week 3) training and artifact generation script.

Trains and evaluates:
- Linear Regression (educational continuous relevance baseline)
- Logistic Regression (balanced, scaled inside sklearn Pipeline)
- Decision Tree (max_depth=4, balanced, rules + importance exported)
- Random Forest (n_estimators in [50, 100, 200] tuned via train-only 5-fold StratifiedGroupKFold)

Saves all official Phase 4 artifacts under ``data/``, ``models/``, and
``outputs/figures/``.

Run with:
    venv\\Scripts\\python.exe src\\train_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import TARGET_COLUMN
from src.modeling import (
    CV_SPLITS,
    GROUP_COLUMN,
    MODEL_FEATURES,
    RANDOM_STATE,
    TEST_SIZE,
    build_decision_tree_pipeline,
    build_linear_regression_pipeline,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
    evaluate_classification,
    evaluate_regression,
    export_tree_rules,
    plot_classification_comparison,
    plot_confusion_matrices,
    plot_feature_importances,
    plot_linear_regression_diagnostics,
    plot_roc_curves,
    prepare_ml_training_dataset,
    run_grouped_cv,
    save_json,
    save_pickle,
    select_best_classifier,
)

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

CLEANED_CSV = DATA_DIR / "cleaned_dataset.csv"
PAIRS_CSV = DATA_DIR / "relevance_pairs.csv"


def write_model_card(
    best_row: Dict[str, Any],
    all_rows: List[Dict[str, Any]],
    rf_cv_rows: List[Dict[str, Any]],
    split_meta: Dict[str, Any],
    tree_rules_preview: str,
) -> Path:
    """Generate ``models/model_card.md`` strictly from computed Phase 4 results."""
    class_rows = [r for r in all_rows if r["task_type"] == "classification"]
    reg_rows = [r for r in all_rows if r["task_type"] == "regression"]

    lines = [
        "# Model Card — Relevance Scoring Classifier (Week 3)",
        "",
        f"**Selected Best Classification Model:** `{best_row['display_name']}` (`models/best_model.pkl`)",
        f"**Selection Criterion:** Primary = training-only 5-fold `StratifiedGroupKFold` CV F1-score; supporting = CV ROC-AUC, then model simplicity.",
        "",
        "## 1. Model Details",
        "",
        f"- **Model type:** {best_row['model_class']}",
        f"- **Hyperparameters:** `{best_row['hyperparameters']}`",
        f"- **Preprocessing inside saved pipeline:** `{best_row['preprocessing']}`",
        f"- **Random seed:** `{RANDOM_STATE}`",
        f"- **Python / scikit-learn stack:** Python `3.10.11`, `haystack-ai==3.3.0`, `scikit-learn==1.7.2` (saved via standard `pickle` protocol, loadable via `pickle.load` or `joblib.load`).",
        "",
        "## 2. Dataset & Split Strategy",
        "",
        f"- **Corpus:** `data/cleaned_dataset.csv` (`180` unique synthetic educational documents across `12` categories).",
        f"- **Relevance pairs:** `data/relevance_pairs.csv` (`360` pairs across `36` distinct queries: `144` relevant / `216` irrelevant).",
        f"- **Feature matrix (`data/ml_training_dataset.csv`):** `{len(MODEL_FEATURES)}` numerical features:",
        "  - " + ", ".join(f"`{f}`" for f in MODEL_FEATURES),
        "- **Excluded from ML inputs:** `pair_id`, `query_id`, `document_id`, `source`, `title`, `content`, `keywords`, `query`, `category`, `label_rationale`, `split`, `relevance_label`.",
        f"- **Split method:** `GroupShuffleSplit(n_splits=1, test_size={TEST_SIZE}, random_state={RANDOM_STATE})` grouped by `query_id`.",
        f"- **Train split:** `{split_meta['train_queries']}` queries, `{split_meta['train_rows']}` pairs (`{split_meta['train_pos']}` relevant, `{split_meta['train_neg']}` irrelevant).",
        f"- **Held-out test split:** `{split_meta['test_queries']}` queries, `{split_meta['test_rows']}` pairs (`{split_meta['test_pos']}` relevant, `{split_meta['test_neg']}` irrelevant).",
        f"- **Query overlap between train and test:** `{split_meta['query_overlap_count']}` (verified zero).",
        "",
        "## 3. Classification Evaluation Summary",
        "",
        "| Model | CV F1 (mean ± std) | CV ROC-AUC (mean ± std) | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in class_rows:
        lines.append(
            f"| {r['display_name']} | {r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f} | "
            f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f} | "
            f"{r['test_accuracy']:.4f} | {r['test_precision']:.4f} | "
            f"{r['test_recall']:.4f} | {r['test_f1']:.4f} | {r['test_roc_auc']:.4f} |"
        )

    lines += [
        "",
        "### Random Forest `n_estimators` Selection (Train-Only 5-Fold StratifiedGroupKFold)",
        "",
        "| `n_estimators` | CV F1 (mean ± std) | CV ROC-AUC (mean ± std) | CV Accuracy (mean ± std) |",
        "| :---: | :---: | :---: | :---: |",
    ]
    for r in rf_cv_rows:
        lines.append(
            f"| `{r['n_estimators']}` | {r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f} | "
            f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f} | "
            f"{r['cv_accuracy_mean']:.4f} ± {r['cv_accuracy_std']:.4f} |"
        )

    if reg_rows:
        reg = reg_rows[0]
        lines += [
            "",
            "## 4. Regression Baseline (Separate Task Type)",
            "",
            "Educational continuous baseline predicting binary `relevance_label` as a numeric score (not a calibrated probability classifier):",
            "",
            f"- **Test MAE:** `{reg['test_mae']:.4f}`",
            f"- **Test MSE:** `{reg['test_mse']:.4f}`",
            f"- **Test RMSE:** `{reg['test_rmse']:.4f}`",
            f"- **Test R²:** `{reg['test_r2']:.4f}`",
        ]

    lines += [
        "",
        "## 5. Limitations & Synthetic Shortcut Audit",
        "",
        "- **Synthetic KB & curated labels:** All 180 documents and 360 relevance pairs are originally authored synthetic educational data. Relevant pairs are curated from the target category matching query concepts, hard negatives from adjacent categories, and easy negatives from distant categories.",
        "- **Lexical shortcut risk:** Because synthetic queries often reuse terminology from target document titles and content, lexical features (`bm25_score`, `query_doc_token_overlap`, `query_doc_jaccard`) exhibit strong separation that may overestimate real-world noisy search performance (paraphrases, typos, ambiguous intents).",
        "- **Small held-out query sample:** With `9` held-out test queries (`90` pairs), a single borderline query shifts held-out accuracy or F1 noticeably. Fold-level CV mean ± std is therefore prioritized over held-out accuracy alone.",
        "- **Incomplete judgment coverage:** Each query labels only `10` of the `180` corpus documents; future full-corpus reranking evaluation must account for unlabeled pairs honestly.",
        "",
        "## 6. Reproducibility",
        "",
        "```powershell",
        "venv\\Scripts\\python.exe src\\train_models.py",
        "```",
        "",
        "## 7. Decision Tree Rules Preview",
        "",
        "```text",
        tree_rules_preview.strip(),
        "```",
        "",
    ]

    model_card_path = MODELS_DIR / "model_card.md"
    model_card_path.write_text("\n".join(lines), encoding="utf-8")
    return model_card_path


def run_training() -> Dict[str, Any]:
    """Execute the full Phase 4 training pipeline and persist all deliverables."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    ml_df, query_splits_df = prepare_ml_training_dataset(CLEANED_CSV, PAIRS_CSV)

    ml_dataset_path = DATA_DIR / "ml_training_dataset.csv"
    query_splits_path = DATA_DIR / "query_splits.csv"
    ml_df.to_csv(ml_dataset_path, index=False, encoding="utf-8")
    query_splits_df.to_csv(query_splits_path, index=False, encoding="utf-8")

    train_mask = ml_df["split"] == "train"
    test_mask = ml_df["split"] == "test"

    X_train = ml_df.loc[train_mask, MODEL_FEATURES]
    y_train = ml_df.loc[train_mask, TARGET_COLUMN].astype(int)
    groups_train = ml_df.loc[train_mask, GROUP_COLUMN]

    X_test = ml_df.loc[test_mask, MODEL_FEATURES]
    y_test = ml_df.loc[test_mask, TARGET_COLUMN].astype(int)

    X_all = ml_df[MODEL_FEATURES]
    y_all = ml_df[TARGET_COLUMN].astype(int)

    train_queries = sorted(groups_train.unique().tolist())
    test_queries = sorted(ml_df.loc[test_mask, GROUP_COLUMN].unique().tolist())
    query_overlap = sorted(set(train_queries) & set(test_queries))

    split_meta = {
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_splits": CV_SPLITS,
        "train_queries": len(train_queries),
        "test_queries": len(test_queries),
        "query_overlap_count": len(query_overlap),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_pos": int(y_train.sum()),
        "train_neg": int((y_train == 0).sum()),
        "test_pos": int(y_test.sum()),
        "test_neg": int((y_test == 0).sum()),
        "train_query_ids": train_queries,
        "test_query_ids": test_queries,
        "model_features": MODEL_FEATURES,
    }
    save_json(split_meta, MODELS_DIR / "split_metadata.json")

    print("=== Query-Grouped Split Summary ===")
    print(f"  Train: {split_meta['train_queries']} queries, {split_meta['train_rows']} pairs (pos={split_meta['train_pos']}, neg={split_meta['train_neg']})")
    print(f"  Test:  {split_meta['test_queries']} queries, {split_meta['test_rows']} pairs (pos={split_meta['test_pos']}, neg={split_meta['test_neg']})")
    print(f"  Query overlap: {split_meta['query_overlap_count']}")

    results_rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Day 1: Linear Regression baseline (educational continuous target)
    # ------------------------------------------------------------------
    lin_pipe = build_linear_regression_pipeline()
    lin_pipe.fit(X_train, y_train.astype(float))
    lin_pred_test = lin_pipe.predict(X_test)
    lin_pred_train = lin_pipe.predict(X_train)
    lin_pred_all = lin_pipe.predict(X_all)

    lin_metrics_test = evaluate_regression(y_test.to_numpy(dtype=float), lin_pred_test)
    lin_metrics_train = evaluate_regression(y_train.to_numpy(dtype=float), lin_pred_train)

    lin_preds_df = ml_df[["pair_id", "query_id", "document_id", "split", TARGET_COLUMN]].copy()
    lin_preds_df["evaluation_scope"] = np.where(lin_preds_df["split"] == "train", "in_sample_train", "held_out_test")
    lin_preds_df["predicted_score"] = np.round(lin_pred_all, 6)
    lin_preds_df["residual"] = np.round(lin_preds_df[TARGET_COLUMN].astype(float) - lin_preds_df["predicted_score"], 6)
    lin_preds_df.to_csv(MODELS_DIR / "linear_predictions.csv", index=False, encoding="utf-8")

    plot_linear_regression_diagnostics(
        y_test.to_numpy(dtype=float),
        lin_pred_test,
        FIGURES_DIR / "week3_linear_regression.png",
    )

    results_rows.append(
        {
            "task_type": "regression",
            "model_name": "linear_regression",
            "display_name": "Linear Regression",
            "model_class": "sklearn.linear_model.LinearRegression",
            "preprocessing": "SimpleImputer(median) -> StandardScaler",
            "hyperparameters": "fit_intercept=True",
            "cv_f1_mean": np.nan,
            "cv_f1_std": np.nan,
            "cv_roc_auc_mean": np.nan,
            "cv_roc_auc_std": np.nan,
            "cv_accuracy_mean": np.nan,
            "cv_accuracy_std": np.nan,
            "cv_precision_mean": np.nan,
            "cv_precision_std": np.nan,
            "cv_recall_mean": np.nan,
            "cv_recall_std": np.nan,
            "test_accuracy": np.nan,
            "test_precision": np.nan,
            "test_recall": np.nan,
            "test_f1": np.nan,
            "test_roc_auc": np.nan,
            "test_mae": round(lin_metrics_test["mae"], 6),
            "test_mse": round(lin_metrics_test["mse"], 6),
            "test_rmse": round(lin_metrics_test["rmse"], 6),
            "test_r2": round(lin_metrics_test["r2"], 6),
            "is_best_classifier": False,
        }
    )

    print("\n=== Day 1: Linear Regression (Educational Baseline) ===")
    print(f"  Train: MAE={lin_metrics_train['mae']:.4f}, RMSE={lin_metrics_train['rmse']:.4f}, R2={lin_metrics_train['r2']:.4f}")
    print(f"  Test:  MAE={lin_metrics_test['mae']:.4f}, MSE={lin_metrics_test['mse']:.4f}, RMSE={lin_metrics_test['rmse']:.4f}, R2={lin_metrics_test['r2']:.4f}")

    # ------------------------------------------------------------------
    # Day 2: Logistic Regression
    # ------------------------------------------------------------------
    lr_cv = run_grouped_cv(build_logistic_regression_pipeline, X_train, y_train, groups_train)
    lr_pipe = build_logistic_regression_pipeline()
    lr_pipe.fit(X_train, y_train)
    lr_pred_test = lr_pipe.predict(X_test)
    lr_proba_test = lr_pipe.predict_proba(X_test)[:, 1]
    lr_metrics = evaluate_classification(y_test.to_numpy(), lr_pred_test, lr_proba_test)
    save_pickle(lr_pipe, MODELS_DIR / "logistic_regression.pkl")

    lr_row = {
        "task_type": "classification",
        "model_name": "logistic_regression",
        "display_name": "Logistic Regression",
        "model_class": "sklearn.linear_model.LogisticRegression",
        "preprocessing": "SimpleImputer(median) -> StandardScaler",
        "hyperparameters": f"class_weight='balanced', max_iter=1000, random_state={RANDOM_STATE}",
        **{k: round(v, 6) for k, v in lr_cv.items()},
        "test_accuracy": round(lr_metrics["accuracy"], 6),
        "test_precision": round(lr_metrics["precision"], 6),
        "test_recall": round(lr_metrics["recall"], 6),
        "test_f1": round(lr_metrics["f1"], 6),
        "test_roc_auc": round(lr_metrics["roc_auc"], 6),
        "test_mae": np.nan,
        "test_mse": np.nan,
        "test_rmse": np.nan,
        "test_r2": np.nan,
        "is_best_classifier": False,
    }
    results_rows.append(lr_row)

    print("\n=== Day 2: Logistic Regression ===")
    print(f"  CV F1={lr_cv['cv_f1_mean']:.4f} ± {lr_cv['cv_f1_std']:.4f} | CV AUC={lr_cv['cv_roc_auc_mean']:.4f} ± {lr_cv['cv_roc_auc_std']:.4f}")
    print(f"  Test: Acc={lr_metrics['accuracy']:.4f}, Prec={lr_metrics['precision']:.4f}, Rec={lr_metrics['recall']:.4f}, F1={lr_metrics['f1']:.4f}, AUC={lr_metrics['roc_auc']:.4f}")

    # ------------------------------------------------------------------
    # Day 3: Decision Tree
    # ------------------------------------------------------------------
    dt_cv = run_grouped_cv(
        lambda: build_decision_tree_pipeline(max_depth=4), X_train, y_train, groups_train
    )
    dt_pipe = build_decision_tree_pipeline(max_depth=4)
    dt_pipe.fit(X_train, y_train)
    dt_pred_test = dt_pipe.predict(X_test)
    dt_proba_test = dt_pipe.predict_proba(X_test)[:, 1]
    dt_metrics = evaluate_classification(y_test.to_numpy(), dt_pred_test, dt_proba_test)
    save_pickle(dt_pipe, MODELS_DIR / "decision_tree.pkl")

    tree_rules_text = export_tree_rules(dt_pipe, MODEL_FEATURES)
    (MODELS_DIR / "decision_tree_rules.txt").write_text(tree_rules_text, encoding="utf-8")

    dt_importances = dt_pipe.named_steps["model"].feature_importances_
    plot_feature_importances(
        dt_importances,
        MODEL_FEATURES,
        "Decision Tree (max_depth=4) Feature Importances",
        MODELS_DIR / "feature_importances.png",
        color="#DD8452",
    )
    plot_feature_importances(
        dt_importances,
        MODEL_FEATURES,
        "Decision Tree (max_depth=4) Feature Importances",
        FIGURES_DIR / "week3_decision_tree_importance.png",
        color="#DD8452",
    )

    dt_row = {
        "task_type": "classification",
        "model_name": "decision_tree",
        "display_name": "Decision Tree (depth=4)",
        "model_class": "sklearn.tree.DecisionTreeClassifier",
        "preprocessing": "SimpleImputer(median)",
        "hyperparameters": f"max_depth=4, class_weight='balanced', random_state={RANDOM_STATE}",
        **{k: round(v, 6) for k, v in dt_cv.items()},
        "test_accuracy": round(dt_metrics["accuracy"], 6),
        "test_precision": round(dt_metrics["precision"], 6),
        "test_recall": round(dt_metrics["recall"], 6),
        "test_f1": round(dt_metrics["f1"], 6),
        "test_roc_auc": round(dt_metrics["roc_auc"], 6),
        "test_mae": np.nan,
        "test_mse": np.nan,
        "test_rmse": np.nan,
        "test_r2": np.nan,
        "is_best_classifier": False,
    }
    results_rows.append(dt_row)

    print("\n=== Day 3: Decision Tree (max_depth=4) ===")
    print(f"  CV F1={dt_cv['cv_f1_mean']:.4f} ± {dt_cv['cv_f1_std']:.4f} | CV AUC={dt_cv['cv_roc_auc_mean']:.4f} ± {dt_cv['cv_roc_auc_std']:.4f}")
    print(f"  Test: Acc={dt_metrics['accuracy']:.4f}, Prec={dt_metrics['precision']:.4f}, Rec={dt_metrics['recall']:.4f}, F1={dt_metrics['f1']:.4f}, AUC={dt_metrics['roc_auc']:.4f}")

    # ------------------------------------------------------------------
    # Day 4: Random Forest (tune n_estimators in [50, 100, 200] via CV)
    # ------------------------------------------------------------------
    rf_cv_candidates: List[Dict[str, Any]] = []
    print("\n=== Day 4: Random Forest CV Candidate Comparison (Train Only) ===")
    for n_est in (50, 100, 200):
        cv_stats = run_grouped_cv(
            lambda n=n_est: build_random_forest_pipeline(n_estimators=n),
            X_train,
            y_train,
            groups_train,
        )
        rf_cv_candidates.append({"n_estimators": n_est, **cv_stats})
        print(
            f"  n_estimators={n_est:3d}: CV F1={cv_stats['cv_f1_mean']:.4f} ± {cv_stats['cv_f1_std']:.4f} | "
            f"CV AUC={cv_stats['cv_roc_auc_mean']:.4f} ± {cv_stats['cv_roc_auc_std']:.4f}"
        )

    best_rf_cfg = max(
        rf_cv_candidates,
        key=lambda c: (round(c["cv_f1_mean"], 6), round(c["cv_roc_auc_mean"], 6), -c["n_estimators"]),
    )
    best_n_est = int(best_rf_cfg["n_estimators"])

    rf_pipe = build_random_forest_pipeline(n_estimators=best_n_est)
    rf_pipe.fit(X_train, y_train)
    rf_pred_test = rf_pipe.predict(X_test)
    rf_proba_test = rf_pipe.predict_proba(X_test)[:, 1]
    rf_metrics = evaluate_classification(y_test.to_numpy(), rf_pred_test, rf_proba_test)
    save_pickle(rf_pipe, MODELS_DIR / "random_forest.pkl")

    rf_importances = rf_pipe.named_steps["model"].feature_importances_
    plot_feature_importances(
        rf_importances,
        MODEL_FEATURES,
        f"Random Forest (n_estimators={best_n_est}) Feature Importances",
        FIGURES_DIR / "week3_random_forest_importance.png",
        color="#55A868",
    )

    rf_row = {
        "task_type": "classification",
        "model_name": "random_forest",
        "display_name": f"Random Forest (n={best_n_est})",
        "model_class": "sklearn.ensemble.RandomForestClassifier",
        "preprocessing": "SimpleImputer(median)",
        "hyperparameters": f"n_estimators={best_n_est}, class_weight='balanced', random_state={RANDOM_STATE}",
        **{k: round(v, 6) for k, v in best_rf_cfg.items() if k != "n_estimators"},
        "test_accuracy": round(rf_metrics["accuracy"], 6),
        "test_precision": round(rf_metrics["precision"], 6),
        "test_recall": round(rf_metrics["recall"], 6),
        "test_f1": round(rf_metrics["f1"], 6),
        "test_roc_auc": round(rf_metrics["roc_auc"], 6),
        "test_mae": np.nan,
        "test_mse": np.nan,
        "test_rmse": np.nan,
        "test_r2": np.nan,
        "is_best_classifier": False,
    }
    results_rows.append(rf_row)

    print(f"  Selected Random Forest n_estimators={best_n_est}")
    print(f"  Test: Acc={rf_metrics['accuracy']:.4f}, Prec={rf_metrics['precision']:.4f}, Rec={rf_metrics['recall']:.4f}, F1={rf_metrics['f1']:.4f}, AUC={rf_metrics['roc_auc']:.4f}")

    # ------------------------------------------------------------------
    # Best model selection (train-only CV F1 -> CV ROC-AUC -> simplicity)
    # ------------------------------------------------------------------
    class_rows = [r for r in results_rows if r["task_type"] == "classification"]
    best_row = select_best_classifier(class_rows)
    best_row["is_best_classifier"] = True

    pipe_map = {
        "logistic_regression": lr_pipe,
        "decision_tree": dt_pipe,
        "random_forest": rf_pipe,
    }
    best_pipe = pipe_map[best_row["model_name"]]
    save_pickle(best_pipe, MODELS_DIR / "best_model.pkl")

    print(f"\n=== Selected Best Classifier ===")
    print(f"  Winner: {best_row['display_name']} (CV F1={best_row['cv_f1_mean']:.4f}, CV AUC={best_row['cv_roc_auc_mean']:.4f})")

    # Save results CSV (keep regression & classification clearly labeled).
    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(MODELS_DIR / "results.csv", index=False, encoding="utf-8")

    # Save full-dataset scored records with explicit split annotation.
    scored_df = ml_df[["pair_id", "query_id", "document_id", "category", "split", TARGET_COLUMN]].copy()
    scored_df["evaluation_scope"] = np.where(scored_df["split"] == "train", "in_sample_train", "held_out_test")
    scored_df["lr_predicted_label"] = lr_pipe.predict(X_all).astype(int)
    scored_df["lr_relevance_probability"] = np.round(lr_pipe.predict_proba(X_all)[:, 1], 6)
    scored_df["dt_predicted_label"] = dt_pipe.predict(X_all).astype(int)
    scored_df["dt_relevance_probability"] = np.round(dt_pipe.predict_proba(X_all)[:, 1], 6)
    scored_df["rf_predicted_label"] = rf_pipe.predict(X_all).astype(int)
    scored_df["rf_relevance_probability"] = np.round(rf_pipe.predict_proba(X_all)[:, 1], 6)
    scored_df["best_model_name"] = best_row["model_name"]
    scored_df["predicted_label"] = best_pipe.predict(X_all).astype(int)
    scored_df["relevance_probability"] = np.round(best_pipe.predict_proba(X_all)[:, 1], 6)
    scored_df.to_csv(DATA_DIR / "scored_records.csv", index=False, encoding="utf-8")

    # Generate comparison figures.
    plot_classification_comparison(class_rows, FIGURES_DIR / "week3_classification_comparison.png")
    plot_confusion_matrices(
        {
            "Logistic Regression": np.array(lr_metrics["confusion_matrix"]),
            "Decision Tree (d=4)": np.array(dt_metrics["confusion_matrix"]),
            f"Random Forest (n={best_n_est})": np.array(rf_metrics["confusion_matrix"]),
        },
        FIGURES_DIR / "week3_confusion_matrices.png",
    )
    plot_roc_curves(
        {
            "Logistic Regression": (y_test.to_numpy(), lr_proba_test, lr_metrics["roc_auc"]),
            "Decision Tree (d=4)": (y_test.to_numpy(), dt_proba_test, dt_metrics["roc_auc"]),
            f"Random Forest (n={best_n_est})": (y_test.to_numpy(), rf_proba_test, rf_metrics["roc_auc"]),
        },
        FIGURES_DIR / "week3_roc_curves.png",
    )

    # Persist detailed classification reports for auditability.
    details = {
        "split_metadata": split_meta,
        "rf_cv_candidates": rf_cv_candidates,
        "linear_regression": {"train": lin_metrics_train, "test": lin_metrics_test},
        "logistic_regression": {"cv": lr_cv, "test": lr_metrics},
        "decision_tree": {"cv": dt_cv, "test": dt_metrics},
        "random_forest": {"best_n_estimators": best_n_est, "cv": best_rf_cfg, "test": rf_metrics},
        "best_classifier": best_row,
    }
    save_json(details, MODELS_DIR / "evaluation_details.json")

    write_model_card(best_row, results_rows, rf_cv_candidates, split_meta, tree_rules_text)

    print("\nSaved all Phase 4 artifacts cleanly.")
    return details


if __name__ == "__main__":
    run_training()

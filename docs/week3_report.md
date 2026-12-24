# Week 3 Report (Draft) — ML Relevance Scoring, Model Comparison & Enhancement Plan

**Project:** Haystack — Intelligent Document Search and Question Answering System  
**Program:** CYNARIS AI/ML Internship Practice Project  
**Status:** Draft (all metrics copied verbatim from verified Phase 4 runs)

---

## 1. Adaptations to Generic Internship Instructions

1. **Day 1 — Linear Regression without temporal forecasting:** This project ranks document relevance rather than forecasting time-series values. Linear Regression is adapted as an educational continuous relevance baseline predicting numeric `relevance_label` (`0`/`1`), explicitly separated from classification models and **not** treated as a calibrated probability classifier. No synthetic time-series data was fabricated.
2. **Query-grouped splitting:** Instead of a random row-level split (which would leak identical queries across train and test), `GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)` grouped by `query_id` assigns `27` queries (`270` pairs) to train and `9` queries (`90` pairs) to held-out test with **0 query overlap**.
3. **Cross-validation:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` operates exclusively on the `27` training queries (`108` positives / `162` negatives; exact 40% positive rate per query), with preprocessing fitted strictly inside each fold's sklearn `Pipeline`.

---

## 2. Dataset & Feature Audit

- **Empty `keywords` resolution:** Updated `src/ingestion.py` to fill optional blank `keywords` with the explicit non-null sentinel `"Not specified"` (and `source` with `"Unknown"`). Reloading `data/cleaned_dataset.csv` and `data/processed_dataset.csv` via `pd.read_csv()` yields **0 nulls** across every column while `src/features.py` keeps `keyword_count = 0` for `"Not specified"` (zero keywords invented).
- **ML Training Dataset (`data/ml_training_dataset.csv`):** `360` rows × `15` columns (`9` numerical ML features: `bm25_score`, `query_doc_token_overlap`, `query_doc_jaccard`, `query_length`, `word_count`, `char_count`, `avg_word_length`, `unique_word_ratio`, `keyword_count`).
- **Query Split Assignments (`data/query_splits.csv` & `models/split_metadata.json`):** Saved for reuse in Phase 5.
- **Shortcut / Leakage Audit:** IDs, text, `category`, `source`, `label_rationale`, `split`, and `relevance_label` are verified disjoint from `MODEL_FEATURES`. However, because synthetic queries reuse vocabulary from curated target documents, lexical features carry an inherent optimistic shortcut compared to noisy real-world search queries (documented honestly in `models/model_card.md`).

---

## 3. Actual Model Results

### Day 1 — Linear Regression Baseline (Regression Task Type)

| Split | MAE | MSE | RMSE | R² |
| :--- | :---: | :---: | :---: | :---: |
| Train (in-sample, 270 pairs) | `0.3169` | — | `0.3835` | `0.3873` |
| **Held-out Test (90 pairs)** | **`0.3139`** | **`0.1398`** | **`0.3738`** | **`0.4177`** |

Predictions saved to `models/linear_predictions.csv` (360 rows with explicit `evaluation_scope`).

### Days 2–4 — Classification Comparison (Identical Protocol)

| Model | CV F1 (mean ± std) | CV ROC-AUC (mean ± std) | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** *(best)* | **`0.7261 ± 0.0893`** | **`0.8516 ± 0.0829`** | `0.8000` | `0.7250` | `0.8056` | `0.7632` | `0.8642` |
| Decision Tree (`max_depth=4`) | `0.6745 ± 0.0844` | `0.7386 ± 0.0496` | `0.7333` | `0.6154` | `0.8889` | `0.7273` | `0.8243` |
| Random Forest (`n_estimators=200`) | `0.7180 ± 0.0634` | `0.8364 ± 0.0587` | `0.7778` | `0.7222` | `0.7222` | `0.7222` | `0.8452` |

### Random Forest `n_estimators` Tuning (Train-Only 5-Fold StratifiedGroupKFold)

| `n_estimators` | CV F1 (mean ± std) | CV ROC-AUC (mean ± std) | CV Accuracy (mean ± std) |
| :---: | :---: | :---: | :---: |
| `50` | `0.6961 ± 0.1124` | `0.8310 ± 0.0726` | `0.7687 ± 0.0749` |
| `100` | `0.6997 ± 0.0755` | `0.8332 ± 0.0583` | `0.7693 ± 0.0500` |
| **`200`** *(selected RF)* | **`0.7180 ± 0.0634`** | **`0.8364 ± 0.0587`** | **`0.7840 ± 0.0383`** |

### Best Model Selection Rationale

**Logistic Regression** (`models/best_model.pkl`) was selected because it achieved the highest **training-only grouped CV F1-score (`0.7261`)**, the highest **CV ROC-AUC (`0.8516`)**, and is the **simplest, most interpretable** model among the three candidates. Random Forest did **not** outperform Logistic Regression on this dataset.

---

## 4. Held-Out Confusion Matrices

- **Logistic Regression:** `[[43, 11], [7, 29]]` (43 TN, 11 FP, 7 FN, 29 TP)
- **Decision Tree (`max_depth=4`):** `[[34, 20], [4, 32]]` (34 TN, 20 FP, 4 FN, 32 TP)
- **Random Forest (`n_estimators=200`):** `[[44, 10], [10, 26]]` (44 TN, 10 FP, 10 FN, 26 TP)

---

## 5. Plain-English Explanation of Decision Tree Rules

Exported to `models/decision_tree_rules.txt`:

1. **Strong combined lexical match → Relevant (`1`):** `query_doc_jaccard > 0.0320` AND `bm25_score > 6.3880` predicts `class: 1` across every downstream length split. High normalized token overlap paired with strong weighted BM25 score reliably flags relevant documents.
2. **Weak match on standard-length documents → Irrelevant (`0`):** `query_doc_jaccard <= 0.0320` AND `bm25_score <= 0.1056` AND `word_count > 48.5000` predicts `class: 0`. Passages lacking both lexical overlap and weighted BM25 signal are filtered out cleanly.
3. **Moderate short-query threshold → Relevant (`1`) vs Irrelevant (`0`):** When `query_doc_jaccard > 0.0320` AND `query_length <= 6.5000`, `bm25_score > 3.8389` predicts `1` while `<= 3.8389` predicts `0`. For short queries with decent overlap, BM25 breaks ties against weaker adjacent-topic distractors.

*Diagnostic insight:* One tiny leaf (`query_doc_jaccard <= 0.0198`, `bm25_score <= 0.1056`, `word_count <= 48.5`) predicts `class: 1`, illustrating small-sample overfitting inside a single depth-4 tree and explaining its lower CV ROC-AUC (`0.7386`).

---

## 6. Day 5 — Enhancement Plan & Deliverables

- Authored `docs/enhancement_plan.md` specifying two-stage BM25 + ML reranking, held-out ranking evaluation (`Precision@K`, `Recall@K`, `MRR`, `nDCG@K`), and incomplete corpus judgment caveats.
- Saved full-dataset predictions with explicit `evaluation_scope` tags (`in_sample_train` vs `held_out_test`) to `data/scored_records.csv` and `models/linear_predictions.csv`.
- Saved all plots under `outputs/figures/` (`week3_linear_regression.png`, `week3_classification_comparison.png`, `week3_confusion_matrices.png`, `week3_roc_curves.png`, `week3_decision_tree_importance.png`, `week3_random_forest_importance.png`) and `models/feature_importances.png`.

# Model Performance & Evaluation Report (Week 4 Days 1–3)

**Project:** Haystack — Intelligent Document Search and Question Answering System  
**Program:** CYNARIS AI/ML Internship Practice Project  
**Status:** Complete through Week 4 Day 3 (Phase 5)

---

## 1. Project Objective

This project trains binary document relevance classifiers to support **information retrieval reranking** on top of Haystack's `InMemoryBM25Retriever`. Rather than acting as a standalone black-box yes/no filter, the classifier outputs continuous relevance scores (`predict_proba[:, 1]`) intended to reorder top-k BM25 candidate passages during Phase 6 integration.

---

## 2. Dataset Description

- **Corpus (`data/cleaned_dataset.csv`):** `180` unique synthetic educational documents across `12` balanced technical categories (`15` docs each). Optional blank fields use explicit non-null sentinels (`source="Unknown"`, `keywords="Not specified"` with `keyword_count=0`).
- **Relevance evaluation set (`data/relevance_pairs.csv`):** `360` curated query-document pairs across `36` distinct queries (`144` relevant / `216` irrelevant — 40% positive rate per query; `108` hard negatives + `108` easy negatives).
- **Numerical ML features (`9` features, zero leakage):** `bm25_score`, `query_doc_token_overlap`, `query_doc_jaccard`, `query_length`, `word_count`, `char_count`, `avg_word_length`, `unique_word_ratio`, `keyword_count`.

---

## 3. Evaluation Methodology

- **Query-grouped holdout split (unchanged from Phase 4):** `GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)` grouped by `query_id`:
  - **Train:** `27` queries, `270` pairs (`108` relevant, `162` irrelevant)
  - **Held-out Test:** `9` queries, `90` pairs (`36` relevant, `54` irrelevant) — `Q_009`, `Q_013`, `Q_014`, `Q_017`, `Q_022`, `Q_027`, `Q_031`, `Q_032`, `Q_036`
  - **Query overlap:** `0`
- **Cross-validation:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` strictly on the `27` training queries with preprocessing (`SimpleImputer(strategy="median")` + `StandardScaler`) fitted inside each fold's sklearn `Pipeline`. Zero query overlap verified in every fold.
- **Why F1, Recall, and ROC-AUC are prioritized:**
  - **F1-score** balances false alarms and missed relevant documents on our 40/60 imbalanced task.
  - **Recall** measures whether genuinely relevant documents survive filtering (missing relevant evidence breaks retrieval/QA downstream).
  - **ROC-AUC** evaluates **threshold-independent ranking separation**, which aligns most closely with Phase 6 probability-based reranking.
  - **Precision** and **Accuracy** are tracked as supporting metrics.

---

## 4. Day 1 — Baseline Cross-Validation & Learning Curve

### Fold-Level Results (`models/best_model.pkl` — Default Balanced Logistic Regression)

| Fold | Train Queries | Val Queries | Overlap | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fold_1` | 21 | 6 | 0 | 0.8000 | 0.8333 | 0.6250 | 0.7143 | 0.8113 |
| `fold_2` | 22 | 5 | 0 | 0.8400 | 0.8750 | 0.7000 | 0.7778 | 0.9117 |
| `fold_3` | 22 | 5 | 0 | 0.8000 | 0.7083 | 0.8500 | 0.7727 | 0.9267 |
| `fold_4` | 21 | 6 | 0 | 0.8333 | 0.7500 | 0.8750 | 0.8077 | 0.9016 |
| `fold_5` | 22 | 5 | 0 | 0.6200 | 0.5217 | 0.6000 | 0.5581 | 0.7067 |
| **Mean** | **21.6** | **5.4** | **0** | **0.7787** | **0.7377** | **0.7300** | **0.7261** | **0.8516** |
| **Std** | 0.49 | 0.49 | 0 | 0.0810 | 0.1230 | 0.1134 | 0.0893 | 0.0829 |

*Fold observation:* `fold_5` (`F1 = 0.5581`, `ROC-AUC = 0.7067`) is notably harder than folds 2–4 (`ROC-AUC > 0.90`), demonstrating realistic query-to-query variability on small query counts (`5`–`6` validation queries per fold).

### Query-Grouped Learning Curve (`models/learning_curve_results.csv`)

| Training Queries | Mean Rows | Train F1 (mean ± std) | Val F1 (mean ± std) | Generalization Gap |
| :---: | :---: | :---: | :---: | :---: |
| 6 | 60.0 | `0.8125 ± 0.0596` | `0.6707 ± 0.0825` | `0.1418` |
| 10 | 100.0 | `0.7532 ± 0.0508` | `0.6950 ± 0.1041` | `0.0583` |
| 14 | 140.0 | `0.7620 ± 0.0253` | `0.7181 ± 0.0771` | `0.0439` |
| 18 | 180.0 | `0.7431 ± 0.0286` | `0.7228 ± 0.0713` | `0.0203` |
| 21 | 210.0 | `0.7401 ± 0.0202` | `0.7246 ± 0.0822` | `0.0156` |

**Interpretation:** At `6` training queries, the model exhibits mild overfitting (`gap = 0.1418`). As more complete query groups are added (`6 → 21`), training F1 decreases smoothly while validation F1 rises monotonically (`0.6707 → 0.7246`), closing the generalization gap to `0.0156`. The curve **does not** show severe underfitting or persistent overfitting at 21 queries; instead, **moderate fold-to-fold variance (`±0.0822`)** indicates that collecting more diverse real-world labeled queries would primarily reduce variance and stabilize estimates.

---

## 5. Day 2 — Hyperparameter Tuning (`RandomizedSearchCV`)

- **Search configuration:** `n_iter=20`, 5-fold `StratifiedGroupKFold(shuffle=True, random_state=42)`, primary scoring `f1`, `n_jobs=1` (Windows-safe), training partition only (`27` queries / `270` pairs), duration `2.826s`.
- **Compatible parameter space:** List of 3 solver-specific dicts covering `model__solver` (`lbfgs`, `liblinear`, `saga`), compatible `model__penalty` (`l2` for `lbfgs`; `l1`/`l2` for `liblinear`/`saga`), `model__C` (`12` values from `0.005` to `25.0`), and `model__class_weight` (`None`, `"balanced"`, `{0:1, 1:1.25}`, `{0:1, 1:1.5}`, `{0:1, 1:2.0}`).
- **Best hyperparameters:**
  - `model__solver = 'saga'`
  - `model__penalty = 'l1'`
  - `model__C = 0.05`
  - `model__class_weight = {0: 1.0, 1: 2.0}`
- **Model sparsity insight:** Strong L1 regularization zeroed out all 7 auxiliary document-length/keyword/ratio features, retaining only `bm25_score` (`+0.6252`) and `query_doc_jaccard` (`+0.7222`) with intercept `+0.2268` (baseline used all 9 non-zero weights with intercept `+0.0430`).

---

## 6. Baseline vs. Tuned Comparison

| Metric | Baseline LR | Tuned LR (L1) | Delta (`pp`) |
| :--- | :---: | :---: | :---: |
| **CV F1 (train-only)** | `0.7261 ± 0.0893` | **`0.7531 ± 0.0695`** | **`+2.70 pp`** |
| **CV ROC-AUC (train-only)** | `0.8516 ± 0.0829` | **`0.8718 ± 0.0674`** | **`+2.02 pp`** |
| CV Accuracy (train-only) | `0.7787 ± 0.0810` | `0.7820 ± 0.0658` | `+0.33 pp` |
| CV Precision (train-only) | `0.7377 ± 0.1230` | `0.7024 ± 0.1018` | `-3.53 pp` |
| CV Recall (train-only) | `0.7300 ± 0.1134` | **`0.8250 ± 0.0937`** | **`+9.50 pp`** |
| Test Accuracy *(90 pairs)* | `0.8000` | `0.7333` | `-6.67 pp` |
| Test Precision *(90 pairs)* | `0.7250` | `0.6200` | `-10.50 pp` |
| Test Recall *(90 pairs)* | `0.8056` | **`0.8611`** | **`+5.56 pp`** |
| Test F1 *(90 pairs)* | `0.7632` | `0.7209` | `-4.22 pp` |
| **Test ROC-AUC *(90 pairs)*** | `0.8642` | **`0.8807`** | **`+1.65 pp`** |

### Confusion Matrix Interpretation (Held-Out, 90 Pairs)

- **Baseline LR (`models/best_model.pkl`):** `[[43, 11], [7, 29]]` — 43 TN, 11 FP, 7 FN, 29 TP.
- **Tuned LR (`models/tuned_model.pkl`):** `[[35, 19], [5, 31]]` — 35 TN, 19 FP, 5 FN, 31 TP.
- **Why held-out Accuracy/Precision/F1 dropped while ROC-AUC improved:** Stronger positive class weighting (`{0: 1.0, 1: 2.0}` vs `"balanced"` ≈ `1.25`) shifted the default `0.50` binary decision boundary downward, recovering `2` additional relevant documents (FN `7 → 5`) at the cost of `8` extra false positives (FP `11 → 19`). Meanwhile, the threshold-independent ranking separation (**ROC-AUC**) improved on **both** CV (`+2.02 pp`) and held-out test (`+1.65 pp`).

---

## 7. Model Selection Recommendation for Phase 6

**Recommended Primary Reranker for Phase 6:** `models/tuned_model.pkl` (**L1 Logistic Regression**) — while preserving `models/best_model.pkl` untouched for direct A/B comparison.

**Rationale:**
1. Higher **train-only grouped CV F1** (`0.7531` vs `0.7261`, `+2.70 pp`) with **lower variance** (`±0.0695` vs `±0.0893`).
2. Higher **CV ROC-AUC** (`0.8718` vs `0.8516`, `+2.02 pp`, lower std `±0.0674` vs `±0.0829`) and **held-out ROC-AUC** (`0.8807` vs `0.8642`, `+1.65 pp`), directly aligned with probability-based reranking.
3. Extreme simplicity and zero overfitting to auxiliary document-length noise (only 2 active features: `bm25_score` and `query_doc_jaccard`).
4. Note for binary classification users: if hard `0.50` precision matters later, threshold tuning on validation folds (or retaining `models/best_model.pkl`) should be evaluated.

---

## 8. Why Classification Metrics Do Not Prove Ranking Improvement

Binary metrics (`F1`, `Precision`, `Recall`, `Accuracy`) treat every pair independently and ignore **rank ordering within each query**. A search engine succeeds when relevant documents appear in **positions 1–3** above irrelevant ones. Therefore, Phase 6 must evaluate actual Haystack pipelines using ranking metrics on the held-out query groups:

- **Precision@K** (`K = 3, 5, 10`)
- **Recall@K** (`K = 3, 5, 10`)
- **MRR** (Mean Reciprocal Rank)
- **nDCG@K** (Normalized Discounted Cumulative Gain)

*No full-corpus ranking improvement is claimed in Phase 5.*

---

## 9. Explicit Limitations

1. **Synthetic educational corpus:** All `180` documents and `360` relevance pairs are originally authored synthetic data (`CYNARIS Synthetic Educational KB v1.0`).
2. **Potential lexical shortcuts:** Curated queries often reuse target-category vocabulary, inflating the strength of `bm25_score` and `query_doc_jaccard` compared to noisy real-world queries.
3. **Small number of independent queries:** Only `36` queries total (`27` train, `9` held-out test); small sample size explains wide fold std (`±6.9`–`8.9 pp`).
4. **Incomplete relevance judgments:** Only `10` of `180` corpus documents are judged per query; Phase 6 must separate judged-pool metrics from unjudged corpus hits.
5. **Repeated evaluation on held-out partition:** Because Phase 4 previously reported metrics on these same `9` held-out queries, Phase 5's held-out table is **not** a completely fresh final blind test (all tuning decisions were made strictly on train-only CV).
6. **Uncalibrated relevance scores:** Predicted probabilities (`predict_proba`) serve as continuous relevance ranking scores—especially with `class_weight={0: 1.0, 1: 2.0}`—and are **not** calibrated real-world probability estimates.

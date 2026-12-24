# Model Card — Relevance Scoring Classifier (Updated Through Week 4 Days 1–3)

**Phase 4 Selected Baseline (`models/best_model.pkl`):** `Logistic Regression` (default balanced, preserved untouched)  
**Phase 5 Tuned Candidate (`models/tuned_model.pkl`):** `Logistic Regression (L1, C=0.05, saga, class_weight={0:1.0, 1:2.0})` — **Recommended for Phase 6 reranking**  
**Selection Criterion:** Primary = training-only 5-fold `StratifiedGroupKFold` CV F1-score; supporting = CV ROC-AUC, fold stability, and model simplicity.

## 1. Model Details

### Baseline (`models/best_model.pkl`)
- **Model type:** `sklearn.linear_model.LogisticRegression`
- **Hyperparameters:** `class_weight='balanced', max_iter=1000, random_state=42` (`C=1.0, penalty='l2', solver='lbfgs'`)
- **Preprocessing inside saved pipeline:** `SimpleImputer(median) -> StandardScaler`
- **Serialization:** Standard `pickle` protocol (loadable via `pickle.load` or `joblib.load`).

### Tuned (`models/tuned_model.pkl`)
- **Model type:** `sklearn.linear_model.LogisticRegression`
- **Hyperparameters:** `C=0.05, penalty='l1', solver='saga', class_weight={0: 1.0, 1: 2.0}, max_iter=2000, random_state=42`
- **Preprocessing inside saved pipeline:** `SimpleImputer(median) -> StandardScaler`
- **Active non-zero features:** `bm25_score` (`+0.6252`), `query_doc_jaccard` (`+0.7222`), intercept `+0.2268` (7 other features pruned to `0.0`).
- **Serialization:** `joblib.dump`.

## 2. Dataset & Split Strategy (Unchanged from Phase 4)

- **Corpus:** `data/cleaned_dataset.csv` (`180` unique synthetic educational documents, `12` categories, `0` nulls).
- **Relevance pairs:** `data/relevance_pairs.csv` (`360` pairs, `36` distinct queries: `144` relevant / `216` irrelevant).
- **Input features (`9` numeric columns):** `bm25_score`, `query_doc_token_overlap`, `query_doc_jaccard`, `query_length`, `word_count`, `char_count`, `avg_word_length`, `unique_word_ratio`, `keyword_count`.
- **Excluded:** `pair_id`, `query_id`, `document_id`, `source`, `title`, `content`, `keywords`, `query`, `category`, `label_rationale`, `split`, `relevance_label`.
- **Split:** `GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)` grouped by `query_id` — `27` train queries (`270` pairs) / `9` held-out test queries (`90` pairs), `0` query overlap.

## 3. Phase 4 Baseline Classification Summary (Preserved)

| Model | CV F1 (mean ± std) | CV ROC-AUC (mean ± std) | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression *(baseline)* | 0.7261 ± 0.0893 | 0.8516 ± 0.0829 | 0.8000 | 0.7250 | 0.8056 | 0.7632 | 0.8642 |
| Decision Tree (depth=4) | 0.6745 ± 0.0844 | 0.7386 ± 0.0496 | 0.7333 | 0.6154 | 0.8889 | 0.7273 | 0.8243 |
| Random Forest (n=200) | 0.7180 ± 0.0634 | 0.8364 ± 0.0587 | 0.7778 | 0.7222 | 0.7222 | 0.7222 | 0.8452 |

## 4. Phase 5 (Week 4 Days 1–2) CV & Tuning Results

### Baseline Fold-Level 5-Fold `StratifiedGroupKFold` (`models/cross_validation_results.csv`)

| Fold | Accuracy | Precision | Recall | F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fold_1` | 0.8000 | 0.8333 | 0.6250 | 0.7143 | 0.8113 |
| `fold_2` | 0.8400 | 0.8750 | 0.7000 | 0.7778 | 0.9117 |
| `fold_3` | 0.8000 | 0.7083 | 0.8500 | 0.7727 | 0.9267 |
| `fold_4` | 0.8333 | 0.7500 | 0.8750 | 0.8077 | 0.9016 |
| `fold_5` | 0.6200 | 0.5217 | 0.6000 | 0.5581 | 0.7067 |
| **Mean ± Std** | `0.7787 ± 0.0810` | `0.7377 ± 0.1230` | `0.7300 ± 0.1134` | `0.7261 ± 0.0893` | `0.8516 ± 0.0829` |

### Baseline vs. Tuned Logistic Regression (`RandomizedSearchCV`, `n_iter=20`, `2.826s`)

| Metric | Baseline LR | Tuned LR (L1) | Delta (`pp`) |
| :--- | :---: | :---: | :---: |
| **CV F1 (train-only)** | `0.7261 ± 0.0893` | **`0.7531 ± 0.0695`** | **`+2.70 pp`** |
| **CV ROC-AUC (train-only)** | `0.8516 ± 0.0829` | **`0.8718 ± 0.0674`** | **`+2.02 pp`** |
| CV Accuracy | `0.7787 ± 0.0810` | `0.7820 ± 0.0658` | `+0.33 pp` |
| CV Precision | `0.7377 ± 0.1230` | `0.7024 ± 0.1018` | `-3.53 pp` |
| CV Recall | `0.7300 ± 0.1134` | **`0.8250 ± 0.0937`** | **`+9.50 pp`** |
| Test Accuracy | `0.8000` | `0.7333` | `-6.67 pp` |
| Test Precision | `0.7250` | `0.6200` | `-10.50 pp` |
| Test Recall | `0.8056` | **`0.8611`** | **`+5.56 pp`** |
| Test F1 | `0.7632` | `0.7209` | `-4.22 pp` |
| **Test ROC-AUC** | `0.8642` | **`0.8807`** | **`+1.65 pp`** |

- **Query-grouped learning curve:** Validation F1 rose from `0.6707` (`6` queries, gap `0.1418`) to `0.7246` (`21` queries, gap `0.0156`).
- **Recommendation:** Use `models/tuned_model.pkl` as primary Phase 6 reranker (higher CV F1, higher CV & test ROC-AUC, lower variance, 2-feature L1 sparsity) and retain `models/best_model.pkl` for side-by-side comparison.

## 5. Regression Baseline (Separate Task Type — Preserved from Phase 4)

- **Held-out Test (`90` pairs):** `MAE = 0.3139`, `MSE = 0.1398`, `RMSE = 0.3738`, `R² = 0.4177` (not a calibrated probability classifier).

## 6. Limitations

- **Synthetic KB & curated labels:** Potential lexical shortcuts overestimate real-world noisy search performance.
- **Small query sample (`36` total, `9` held-out):** Single-split binary metrics shift easily with threshold changes.
- **Repeated holdout evaluation:** Same `9` held-out queries were reported in Phase 4, so Phase 5 held-out results are not a fresh blind final test (all tuning used train-only CV).
- **Incomplete judgments & uncalibrated scores:** `10` of `180` docs labeled per query; `predict_proba` outputs are relevance ranking scores rather than calibrated probabilities.

## 7. Reproducibility

```powershell
venv\Scripts\python.exe src\train_models.py
venv\Scripts\python.exe src\evaluate_models.py
venv\Scripts\python.exe src\tune_model.py
```

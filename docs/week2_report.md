# Week 2 Report (Draft) — Dataset Preparation, EDA, Feature Engineering & Preprocessing Pipeline

**Project:** Haystack — Intelligent Document Search and Question Answering System  
**Program:** CYNARIS AI/ML Internship Practice Project  
**Status:** Draft (based strictly on verified Phase 3 executions)

---

## 1. Completed Deliverables

| Deliverable | Path | Status |
| :--- | :--- | :---: |
| Raw Technical KB (180 docs, 12 categories) | `data/sample_dataset.csv` | Complete |
| Labeled Query-Document Pairs (360 pairs, 36 queries) | `data/relevance_pairs.csv` | Complete |
| Cleaned Dataset (zero blank required fields) | `data/cleaned_dataset.csv` | Complete |
| Processed Dataset (cleaned + 5 doc features) | `data/processed_dataset.csv` | Complete |
| Exploratory Scaled Dataset (Standard & MinMax) | `data/scaled_dataset.csv` | Complete |
| Day 1 EDA Notebook (executed) | `notebooks/week2_day1_eda.ipynb` | Complete |
| Feature Engineering Notebook (executed) | `notebooks/feature_engineering.ipynb` | Complete |
| Feature Scaling Notebook (executed) | `notebooks/scaling.ipynb` | Complete |
| Reusable Preprocessing Pipeline | `preprocessing/pipeline.py` | Complete |
| Phase 3 Automated Verification Suite | `tests/test_phase3.py` | Complete (15/15 OK) |

---

## 2. Dataset Provenance & Auditing

- **Source:** Synthetic / originally authored educational technical knowledge base (`CYNARIS Synthetic Educational KB v1.0`), reproducibly generated via `src/build_datasets.py`. No external citations or URLs were fabricated.
- **Shape & Integrity:** `180` unique documents (`DOC_001`–`DOC_180`), `12` balanced categories (`15` docs each), `0` duplicate `document_id`s, `0` duplicate titles, `0` duplicate contents.
- **Missing Value Handling Audit (`sample_dataset.csv` → `cleaned_dataset.csv`):**
  - `dropped_missing_essential`: `0` (defensive drop rule verified on synthetic edge cases in `tests/test_phase3.py`)
  - `dropped_duplicate_id`: `0` / `dropped_duplicate_content`: `0`
  - `filled_source_fallback`: `4` blank `source` values filled with `"Unknown"`
  - `empty_keywords_kept_as_blank`: `5` blank `keywords` values retained as `""` (never fabricated)
  - Required fields (`document_id`, `title`, `content`, `category`) verified to have `0` missing or blank values after cleaning.

---

## 3. Actual Exploratory Data Analysis Results

- **Document Lengths:**
  - `word_count`: min `42`, median `57.0`, mean `57.133`, std `6.163`, max `97`
  - `char_count`: min `330`, median `423.0`, mean `423.083`, std `40.826`, max `692`
  - `word_count` and `char_count` correlation: `r = 0.842`
- **Lexical Characteristics:**
  - `avg_word_length`: min `4.761`, median `6.248`, mean `6.309`, std `0.425`, max `7.431`
  - `unique_word_ratio`: min `0.716`, median `0.907`, mean `0.899`, std `0.050`, max `0.983` (`r = -0.377` vs `word_count`, `r = 0.436` vs `avg_word_length`)
  - `keyword_count`: min `0`, median `5.0`, mean `4.861`, std `0.824`, max `5`
- **Saved Figures (`outputs/figures/`):**
  - `eda_category_distribution.png`
  - `eda_document_length.png`
  - `eda_numeric_distributions.png`
  - `eda_correlation_matrix.png`

---

## 4. Feature Engineering & Relevance Pair Signals

Computed in `src/features.py` and `notebooks/feature_engineering.ipynb` against a single Haystack `InMemoryDocumentStore` (180 indexed docs) for consistent BM25 scoring:

- **Document features:** `word_count`, `char_count`, `avg_word_length`, `unique_word_ratio`, `keyword_count`.
- **Query-document features:** `query_length`, `query_doc_token_overlap`, `query_doc_jaccard`, `bm25_score`.
- **Column Role Separation:** IDs (`document_id`, `pair_id`, `query_id`), `source`, `label_rationale`, raw text, and `relevance_label` are explicitly excluded from numeric ML inputs (verified by unit tests).
- **Actual Pair Statistics (`360` pairs across `36` queries, query lengths `6`–`8`, mean `6.917`):**
  - Relevant (`1`, `n = 144`): BM25 mean `10.3053` (median `9.7689`), Jaccard mean `0.0504` (median `0.0504`), token overlap mean `2.896` (median `3.0`).
  - Irrelevant (`0`, `n = 216`): BM25 mean `2.0888` (median `0.1002`), Jaccard mean `0.0226` (median `0.0175`), token overlap mean `1.333` (median `1.0`).
- **Saved Figure:** `outputs/figures/fe_query_doc_distributions.png`.

---

## 5. Scaling & Reusable Preprocessing Pipeline

- `notebooks/scaling.ipynb` demonstrates `StandardScaler` (`mean ≈ 0`, `std ≈ 1`, `ddof=0`) and `MinMaxScaler` (`[0, 1]`) on `DOCUMENT_NUMERIC_FEATURES` without scaling IDs, text, category labels, or targets, saving `data/scaled_dataset.csv` and `outputs/figures/scaling_comparison.png`.
- **Leakage Prevention Policy:** `data/scaled_dataset.csv` is strictly exploratory. Future ML training and evaluation will use `preprocessing.pipeline.build_ml_preprocessor(...)` inside train-only / CV folds (`SimpleImputer(strategy="median")` + scaler + `OneHotEncoder(handle_unknown="ignore")`).
- `preprocess_pipeline(csv_path: str) -> pd.DataFrame` and `build_search_index_from_csv(...)` connect cleaning and feature engineering directly to Haystack ingestion and BM25 retrieval.

---

## 6. Verification Results

- All 3 notebooks executed cleanly via `venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace` (exit code `0`, zero cell errors).
- `tests/test_phase3.py`: **15/15 tests passed** in `2.496s` (including exact feature checks, median imputation, deduplication/missing-content edge cases, chunking, leakage checks, and 6-query Haystack retrieval).
- `pip check`: `No broken requirements found.`

---

## 7. Next Steps (Pending Review)

- Final ML model training and cross-validation (using `GroupKFold` by `query_id` to prevent query leakage).
- Evaluate baselines (BM25-only ranking, Dummy classifier, Logistic Regression, tree ensembles) with honest held-out metrics saved under `outputs/metrics/`.
- Integrate ML scoring stage into the Haystack pipeline and FastAPI backend.

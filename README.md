# Haystack — Intelligent Document Search and Question Answering System

**CYNARIS AI/ML Internship Practice Project**

> **Current Status:** Phases 1–6 (Weeks 1–4) complete and verified — isolated environment & Git repository, synthetic technical KB (`180` docs) & relevance pairs (`360`), preprocessing pipeline, EDA/feature/scaling notebooks, ML model training & comparison, 5-fold `StratifiedGroupKFold` CV, `RandomizedSearchCV` tuning, honest ranking evaluation, extractive QA, upgraded 5-tab Streamlit UI (`app.py`), packaged production pipeline (`models/production_pipeline.pkl`), and separate FastAPI REST API (`api.py`).

---

## Problem Statement & Project Overview

Keyword search engines like BM25 rank documents quickly but produce unbounded lexical scores and lack a modular pipeline for supervised relevance scoring and grounded question answering. This project builds an **end-to-end, local, CPU-only** document search, ML relevance reranking, and extractive question-answering system using **Haystack AI (`3.3.0`)**, **Scikit-learn (`1.7.2`)**, **Streamlit (`1.65.0`)**, and **FastAPI (`0.162.5`)** — with **no paid APIs, no external API keys, and no large pretrained model downloads**.

---

## Architecture & Data Flow

```mermaid
flowchart TB
    A["data/sample_dataset.csv<br/>(180 synthetic docs, 12 categories)"] --> B["preprocessing/pipeline.py<br/>validate + clean + dedup + features"]
    B --> C["data/cleaned_dataset.csv & processed_dataset.csv"]
    C --> D["Haystack InMemoryDocumentStore"]
    Q["User Query / Question"] --> E["InMemoryBM25Retriever<br/>(candidate pool)"]
    D --> E
    E --> F["src/reranking.py<br/>(9-feature contract)"]
    M["models/production_pipeline.pkl<br/>(L1 Logistic Regression)"] --> F
    F --> G["Ranked Documents"]
    G --> H["src/question_answering.py<br/>(extractive sentence selection)"]
    G --> I["app.py (Streamlit 5-Tab UI)"]
    H --> I
    G --> J["api.py (FastAPI REST API)"]
    H --> J
```

### Why Separate Entry Points (`app.py` vs. `api.py`)?
- **`app.py`** hosts the interactive Streamlit dashboard for end users and internship demos.
- **`api.py`** hosts the typed FastAPI REST service independently so API consumers and automated clients avoid loading Streamlit's widget runtime. Both share the exact same backend modules (`src/`, `preprocessing/`).

---

## Dataset Description & Provenance

- **Provenance:** Originally authored **synthetic educational knowledge base** (`CYNARIS Synthetic Educational KB v1.0`), generated reproducibly by `src/build_datasets.py`. No external URLs, papers, or real-world citations are fabricated.
- **Documents (`data/sample_dataset.csv` → `cleaned_dataset.csv`):** `180` unique documents across `12` balanced categories (`15` docs each). Optional missing values filled with non-null sentinels (`source="Unknown"`, `keywords="Not specified"`, `keyword_count=0`). `0` nulls when loaded normally.
- **Relevance Pairs (`data/relevance_pairs.csv`):** `360` curated pairs across `36` queries (`144` relevant, `108` hard negatives, `108` easy negatives).
- **Splits (`data/query_splits.csv`, `random_state=42`):** `27` train queries (`270` pairs) / `9` held-out test queries (`90` pairs), **`0` query overlap**.

---

## Feature Engineering, Training, Evaluation & Tuning

- **Exact 9-feature contract (`MODEL_FEATURES`):** `bm25_score`, `query_doc_token_overlap`, `query_doc_jaccard`, `query_length`, `word_count`, `char_count`, `avg_word_length`, `unique_word_ratio`, `keyword_count`. IDs, raw text, `category`, `source`, `label_rationale`, and targets are excluded.
- **Preprocessing inside sklearn `Pipeline`:** `SimpleImputer(strategy="median")` + `StandardScaler` fitted strictly on training folds (never double-scaled during inference).
- **Regression baseline (educational adaptation, separate task):** Linear Regression held-out `MAE=0.3139`, `MSE=0.1398`, `RMSE=0.3738`, `R²=0.4177`.

### Classification Results (5-Fold `StratifiedGroupKFold` Train-Only + Held-Out 9 Queries)

| Model | CV F1 (mean ± std) | CV ROC-AUC (mean ± std) | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression *(baseline)* | `0.7261 ± 0.0893` | `0.8516 ± 0.0829` | `0.8000` | `0.7250` | `0.8056` | `0.7632` | `0.8642` |
| Decision Tree (`max_depth=4`) | `0.6745 ± 0.0844` | `0.7386 ± 0.0496` | `0.7333` | `0.6154` | `0.8889` | `0.7273` | `0.8243` |
| Random Forest (`n_estimators=200`) | `0.7180 ± 0.0634` | `0.8364 ± 0.0587` | `0.7778` | `0.7222` | `0.7222` | `0.7222` | `0.8452` |
| **Logistic Regression *(tuned L1)*** | **`0.7531 ± 0.0695`** | **`0.8718 ± 0.0674`** | `0.7333` | `0.6200` | **`0.8611`** | `0.7209` | **`0.8807`** |

- **Tuned hyperparameters (`RandomizedSearchCV`, `n_iter=20`):** `C=0.05`, `penalty='l1'`, `solver='saga'`, `class_weight={0: 1.0, 1: 2.0}`. L1 sparsity kept `bm25_score` (`+0.6252`) and `query_doc_jaccard` (`+0.7222`), zeroing the other 7 features.
- **Packaged model:** `models/production_pipeline.pkl` (from `models/tuned_model.pkl`, exact parity `max diff = 0.0` across 90 held-out rows). Original `models/best_model.pkl` and `models/tuned_model.pkl` are preserved untouched.

---

## Ranking Evaluation Summary (9 Held-Out Queries, Identical Pools)

| Protocol | Mode | P@1 | P@3 | P@5 | R@3 | R@5 | MRR | nDCG@3 | nDCG@5 | Cov@5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Judged Pool (10 docs) | `bm25_only` | **1.0000** | **0.8148** | **0.6667** | **0.6111** | **0.8333** | **1.0000** | **0.8696** | **0.8691** | 100.0% |
| Judged Pool (10 docs) | `bm25_baseline_ml` | 1.0000 | 0.7778 | 0.6444 | 0.5833 | 0.8056 | 1.0000 | 0.8436 | 0.8474 | 100.0% |
| Judged Pool (10 docs) | `bm25_tuned_ml` | 1.0000 | 0.7778 | **0.6667** | 0.5833 | **0.8333** | 1.0000 | 0.8436 | 0.8642 | 100.0% |
| Full Corpus (Top-20 pool) | `bm25_only` | **1.0000** | **0.7778** | **0.5556** | **0.5833** | **0.6944** | **1.0000** | **0.8436** | **0.7746** | 64.4% |
| Full Corpus (Top-20 pool) | `bm25_baseline_ml` | 0.8889 | 0.6667 | 0.5111 | 0.5000 | 0.6389 | 0.9444 | 0.7325 | 0.6970 | 55.6% |
| Full Corpus (Top-20 pool) | `bm25_tuned_ml` | 0.8889 | 0.6667 | 0.5333 | 0.5000 | 0.6667 | 0.9259 | 0.7256 | 0.7081 | 60.0% |

- Full-corpus BM25 candidate recall@20 = **`86.1%` (`31/36`)**. Pure BM25 ranked highest on this small synthetic lexical corpus; between ML rerankers, tuned L1 LR outperformed baseline LR on `P@5`, `R@5`, and `nDCG@5` across both protocols. See [docs/ranking_evaluation.md](docs/ranking_evaluation.md).

---

## Streamlit App, Extractive QA & FastAPI Endpoints

- **Streamlit (`app.py`):** 5 tabs (*Intelligent Search*, *Question Answering*, *Model Performance*, *Dataset Overview*, *About the Project*). Default retrieval mode: **`bm25_only`** (best evaluated ranking in Phase 6).
- **Extractive QA (`src/question_answering.py`):** Sentence-level lexical selection with singular/plural/suffix normalization, in-pool IDF + technical-term weighting, title relevance, and abstention on unsupported questions (not generative LLM QA).
- **FastAPI (`api.py`):** `GET /`, `GET /health`, `GET /model-info`, `POST /predict` (uses `models/production_pipeline.pkl`), `POST /search` (default `bm25_only`; ML modes selectable), `POST /answer` (default `bm25_only`) with Pydantic validation and Swagger UI at `/docs`. See [docs/api_documentation.md](docs/api_documentation.md).

---

## Installation & Windows CMD Commands

Uses the existing `venv\` (Python `3.10.11`, CPU-only; all dependencies already declared in `requirements.txt`):

```cmd
:: Activate original venv
venv\Scripts\activate.bat

:: Launch Streamlit UI
venv\Scripts\python.exe -m streamlit run app.py

:: Launch FastAPI REST service (separate terminal, localhost only)
venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000

:: Reproduce evaluation & production model package
venv\Scripts\python.exe src\evaluate_ranking.py
venv\Scripts\python.exe src\package_model.py

:: Run all verification suites
venv\Scripts\python.exe tests\smoke_test_haystack.py
venv\Scripts\python.exe tests\test_phase3.py
venv\Scripts\python.exe tests\test_phase4.py
venv\Scripts\python.exe tests\test_phase5.py
venv\Scripts\python.exe tests\test_production_pipeline.py
venv\Scripts\python.exe tests\test_phase6.py
venv\Scripts\python.exe tests\test_qa_regression.py
venv\Scripts\python.exe -m pip check
```

---

## Documentation Index

- [docs/final_project_report.md](docs/final_project_report.md)
- [docs/deliverables_checklist.md](docs/deliverables_checklist.md)
- [docs/final_submission_checklist.md](docs/final_submission_checklist.md)
- [docs/viva_preparation.md](docs/viva_preparation.md)
- [docs/demo_script.md](docs/demo_script.md)
- [docs/ranking_evaluation.md](docs/ranking_evaluation.md)
- [docs/model_performance.md](docs/model_performance.md)
- [docs/api_documentation.md](docs/api_documentation.md)
- [docs/user_guide.md](docs/user_guide.md)
- [docs/week1_report.md](docs/week1_report.md) | [docs/week2_report.md](docs/week2_report.md) | [docs/week3_report.md](docs/week3_report.md) | [docs/week4_report.md](docs/week4_report.md)
- [models/model_card.md](models/model_card.md)

---

## Limitations, Future Improvements & Pending Manual Actions

- **Limitations:** Synthetic educational KB with lexical shortcuts; only `9` held-out queries (repeatedly evaluated across Phases 4–6); incomplete corpus judgments (`10/180` docs per query); uncalibrated relevance scores; extractive-only QA.
- **Upstream Haystack clone status:** Only the official `haystack-ai==3.3.0` PyPI package is installed; upstream `deepset-ai/haystack` has not been cloned.
- **Future improvements:** Real human-labeled query logs, compact local dense/hybrid embeddings (compatible with RTX 4050 6 GB), persistent vector store, probability calibration, and containerization.
- **Pending manual actions:** Genuine browser screenshots (`docs/week1_output.png`), upstream clone check with mentor, Git commit on `main`, GitHub push, and portal submission.

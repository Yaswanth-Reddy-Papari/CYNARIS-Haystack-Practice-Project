# Final Project Report — Haystack Intelligent Document Search & Question Answering

**Program:** CYNARIS AI/ML Internship Practice Project  
**Authoring Scope:** Phases 1–6 (Weeks 1–4 complete, local CPU-only deployment)  
**Environment:** Windows | Python `3.10.11` (`venv`) | `haystack-ai==3.3.0` | `scikit-learn==1.7.2` | `fastapi==0.162.5` | `streamlit==1.65.0`

---

## 1. Executive Summary

This project delivers a reproducible, offline, CPU-only **intelligent document search, ML relevance scoring, and extractive question-answering system** built with **Haystack AI**, **Scikit-learn**, **Streamlit**, and **FastAPI**. All code, datasets, notebooks, evaluation artifacts, model packages, and automated tests reside inside an isolated Git repository (`main`) with zero paid API dependencies or large model downloads.

---

## 2. Final System Architecture

```mermaid
flowchart TB
    A["data/sample_dataset.csv (180 synthetic docs)"] --> B["preprocessing/pipeline.py<br/>validate + clean + dedup + features"]
    B --> C["InMemoryDocumentStore<br/>(Haystack 3.3.0)"]
    Q["User Query / Question"] --> D["InMemoryBM25Retriever<br/>(candidate pool)"]
    C --> D
    D --> E["src/reranking.py<br/>(9-feature extraction)"]
    M["models/production_pipeline.pkl<br/>(L1 Logistic Regression)"] --> E
    E --> F["Ranked Documents"]
    F --> G["src/question_answering.py<br/>(extractive sentence selection)"]
    F --> H["app.py (Streamlit 5-Tab UI)"]
    G --> H
    F --> I["api.py (FastAPI REST Service)"]
    G --> I
```

---

## 3. Dataset & Provenance

- **Corpus (`data/sample_dataset.csv` → `cleaned_dataset.csv`):** `180` unique synthetic educational documents across `12` balanced categories (`15` docs each). Optional blank fields handled with explicit non-null sentinels (`source="Unknown"`, `keywords="Not specified"`, `keyword_count=0`). `0` nulls when loaded normally via `pd.read_csv`.
- **Relevance Pairs (`data/relevance_pairs.csv`):** `360` curated query-document pairs (`36` queries × `10` docs: `144` relevant, `108` hard negatives, `108` easy negatives).
- **Splits (`data/query_splits.csv`, `random_state=42`):** `27` train queries (`270` pairs) / `9` held-out test queries (`90` pairs), **`0` query overlap**.
- **Provenance:** Original synthetic educational data (`CYNARIS Synthetic Educational KB v1.0`). No external URLs or citations fabricated.

---

## 4. Machine Learning Results Summary

### Regression Baseline (Educational Adaptation — Not a Classifier)
- **Linear Regression (held-out, 90 pairs):** `MAE = 0.3139`, `MSE = 0.1398`, `RMSE = 0.3738`, `R² = 0.4177`.

### Classification Models (Query-Grouped Split & Train-Only 5-Fold `StratifiedGroupKFold`)

| Model | CV F1 (mean ± std) | CV ROC-AUC (mean ± std) | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression *(baseline)* | `0.7261 ± 0.0893` | `0.8516 ± 0.0829` | `0.8000` | `0.7250` | `0.8056` | `0.7632` | `0.8642` |
| Decision Tree (`max_depth=4`) | `0.6745 ± 0.0844` | `0.7386 ± 0.0496` | `0.7333` | `0.6154` | `0.8889` | `0.7273` | `0.8243` |
| Random Forest (`n_estimators=200`) | `0.7180 ± 0.0634` | `0.8364 ± 0.0587` | `0.7778` | `0.7222` | `0.7222` | `0.7222` | `0.8452` |
| **Logistic Regression *(tuned L1)*** | **`0.7531 ± 0.0695`** | **`0.8718 ± 0.0674`** | `0.7333` | `0.6200` | **`0.8611`** | `0.7209` | **`0.8807`** |

- **Selected packaged model:** `models/production_pipeline.pkl` (from `models/tuned_model.pkl`: `C=0.05`, `penalty='l1'`, `solver='saga'`, `class_weight={0:1.0, 1:2.0}`). Active non-zero features: `bm25_score` (`+0.6252`) and `query_doc_jaccard` (`+0.7222`). Exact reload parity verified (`max diff = 0.0` across 90 held-out rows).

---

## 5. Ranking Evaluation Summary (9 Held-Out Queries, Identical Pools)

| Protocol | Mode | P@1 | P@3 | P@5 | R@3 | R@5 | MRR | nDCG@3 | nDCG@5 | Cov@5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Judged Pool (10 docs) | `bm25_only` | **1.0000** | **0.8148** | **0.6667** | **0.6111** | **0.8333** | **1.0000** | **0.8696** | **0.8691** | 100.0% |
| Judged Pool (10 docs) | `bm25_baseline_ml` | 1.0000 | 0.7778 | 0.6444 | 0.5833 | 0.8056 | 1.0000 | 0.8436 | 0.8474 | 100.0% |
| Judged Pool (10 docs) | `bm25_tuned_ml` | 1.0000 | 0.7778 | **0.6667** | 0.5833 | **0.8333** | 1.0000 | 0.8436 | 0.8642 | 100.0% |
| Full Corpus (Top-20 pool) | `bm25_only` | **1.0000** | **0.7778** | **0.5556** | **0.5833** | **0.6944** | **1.0000** | **0.8436** | **0.7746** | 64.4% |
| Full Corpus (Top-20 pool) | `bm25_baseline_ml` | 0.8889 | 0.6667 | 0.5111 | 0.5000 | 0.6389 | 0.9444 | 0.7325 | 0.6970 | 55.6% |
| Full Corpus (Top-20 pool) | `bm25_tuned_ml` | 0.8889 | 0.6667 | 0.5333 | 0.5000 | 0.6667 | 0.9259 | 0.7256 | 0.7081 | 60.0% |

**Key takeaway:** Pure BM25 achieved the strongest ranking metrics on this synthetic lexical corpus (`P@1=1.0000`, `MRR=1.0000`, `nDCG@5=0.8691` judged pool / `0.7746` full corpus; known-relevant candidate recall@20 = `86.1%`, `31/36`). Tuned L1 LR outperformed baseline LR on `P@5`, `R@5`, and `nDCG@5` under both protocols. ML reranking is therefore demonstrated as a **verified, reproducible pipeline** without falsely claiming it surpassed BM25 on synthetic keyword data.

---

## 6. Deployment Interfaces

- **Streamlit UI (`app.py`):** 5-tab interactive dashboard (Intelligent Search, Extractive QA, Model Performance, Dataset Overview, About).
- **FastAPI Service (`api.py`):** Separate REST API entry point exposing `GET /`, `GET /health`, `GET /model-info`, `POST /predict`, `POST /search`, and `POST /answer` with Pydantic validation and Swagger UI at `/docs`.

---

## 7. Limitations & Future Improvements

- Synthetic educational corpus with potential lexical shortcuts and only `36` independent queries (`9` held-out repeatedly evaluated across Phases 4–6).
- Incomplete full-corpus relevance judgments (`10` of `180` docs judged per query).
- Relevance scores from `predict_proba` are uncalibrated ranking scores.
- Extractive QA selects existing sentences rather than synthesizing multi-sentence answers.
- **Future improvements:** Collect real human-judged queries, expand to dense/hybrid retrieval (e.g., compact local bi-encoder + cross-encoder compatible with an RTX 4050 6 GB laptop GPU), add persistent vector storage (e.g., Qdrant/OpenSearch), add probability calibration, and containerize `api.py`.

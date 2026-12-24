# Week 4 Report — Complete (Days 1–5)

**Project:** Haystack — Intelligent Document Search and Question Answering System  
**Program:** CYNARIS AI/ML Internship Practice Project  
**Status:** **All 5 days complete and verified** (upstream `deepset-ai/haystack` reference clone verified separately at commit `604d296`; latest frontend Git commit/push and portal submission remain pending user approval).

---

## Summary Table

| Day | Deliverable | Status |
| :--- | :--- | :---: |
| Day 1 | 5-fold `StratifiedGroupKFold` CV & query-grouped learning curve | **Complete** |
| Day 2 | `RandomizedSearchCV` (`n_iter=20`) tuning & baseline-vs-tuned comparison | **Complete** |
| Day 3 | Metrics selection & performance documentation (`docs/model_performance.md`) | **Complete** |
| Day 4 | ML reranking module, honest ranking evaluation, extractive QA & upgraded Streamlit UI | **Complete** |
| Day 5 | Production pipeline packaging (`models/production_pipeline.pkl`), FastAPI deployment (`api.py`) & final docs | **Complete** |

---

## Days 1–3 Summary (Phase 5)

- **Baseline 5-fold `StratifiedGroupKFold` (27 train queries, 0 overlap):** Acc `0.7787 ± 0.0810`, Prec `0.7377 ± 0.1230`, Rec `0.7300 ± 0.1134`, **F1 `0.7261 ± 0.0893`**, **ROC-AUC `0.8516 ± 0.0829`**.
- **Query-grouped learning curve:** Validation F1 rose from `0.6707` (`6` queries, gap `0.1418`) to `0.7246` (`21` queries, gap `0.0156`).
- **Tuned L1 Logistic Regression (`C=0.05`, `penalty='l1'`, `solver='saga'`, `class_weight={0: 1.0, 1: 2.0}`):**
  - Train-only CV F1: **`0.7531 ± 0.0695`** (`+2.70 pp`) | CV ROC-AUC: **`0.8718 ± 0.0674`** (`+2.02 pp`)
  - Repeated held-out test (`9` queries, `90` pairs): Acc `0.7333` (`-6.67 pp`), Prec `0.6200` (`-10.50 pp`), Rec **`0.8611`** (`+5.56 pp`), F1 `0.7209` (`-4.22 pp`), **ROC-AUC `0.8807`** (`+1.65 pp`).
  - L1 sparsity kept `bm25_score` (`+0.6252`) and `query_doc_jaccard` (`+0.7222`), zeroing the other 7 features.

---

## Day 4 — Reranking Integration, Honest Ranking Evaluation & Extractive QA

- Built **`src/reranking.py`** supporting `bm25_only`, `bm25_baseline_ml`, and `bm25_tuned_ml` with exact 9-feature contract, deterministic tie-breaking, and graceful validation/error handling.
- Built **`src/evaluate_ranking.py`** comparing all 3 modes on identical candidate pools across the 9 held-out queries:
  - **Judged Pool (10 labeled docs/query, 100% coverage):**
    - `bm25_only`: `P@1=1.0000`, `P@3=0.8148`, `P@5=0.6667`, `R@5=0.8333`, `MRR=1.0000`, `nDCG@5=0.8691`
    - `bm25_baseline_ml`: `P@1=1.0000`, `P@3=0.7778`, `P@5=0.6444`, `R@5=0.8056`, `MRR=1.0000`, `nDCG@5=0.8474`
    - `bm25_tuned_ml`: `P@1=1.0000`, `P@3=0.7778`, `P@5=0.6667`, `R@5=0.8333`, `MRR=1.0000`, `nDCG@5=0.8642`
  - **Full Corpus Top-20 BM25 Pool (known-relevant recall@20 = `86.1%`, `31/36`; unjudged=0 lower bound):**
    - `bm25_only`: `P@1=1.0000`, `MRR=1.0000`, `nDCG@5=0.7746` (`Cov@5=64.4%`)
    - `bm25_baseline_ml`: `P@1=0.8889`, `MRR=0.9444`, `nDCG@5=0.6970` (`Cov@5=55.6%`)
    - `bm25_tuned_ml`: `P@1=0.8889`, `MRR=0.9259`, `nDCG@5=0.7081` (`Cov@5=60.0%`)
  - **Honest conclusion:** Pure BM25 ranked highest on this small synthetic lexical corpus; tuned L1 LR outperformed baseline LR on `P@5`, `R@5`, and `nDCG@5` across both protocols.
- Built **`src/question_answering.py`** (offline extractive sentence selection with source grounding and abstention when evidence is insufficient).
- Upgraded **`app.py`** to a clean 5-tab Streamlit application (Intelligent Search, Question Answering, Model Performance, Dataset Overview, About the Project).

---

## Day 5 — Production Packaging, FastAPI Deployment & Final Docs

- Packaged fitted `models/tuned_model.pkl` via **`src/package_model.py`** into **`models/production_pipeline.pkl`** (no double scaling, no retraining on holdout; exact parity `max diff = 0.0` across all 90 held-out rows) + **`models/production_metadata.json`**.
- Preserved `models/best_model.pkl` and `models/tuned_model.pkl` untouched.
- Implemented separate FastAPI service **`api.py`** (`GET /`, `GET /health`, `GET /model-info`, `POST /predict`, `POST /search`, `POST /answer`) with Pydantic validation, Swagger UI at `/docs`, and CPU-only local binding (`127.0.0.1:8000`).
- Created `docs/ranking_evaluation.md`, `docs/api_documentation.md`, `docs/user_guide.md`, `docs/final_project_report.md`, `docs/deliverables_checklist.md`, `tests/test_production_pipeline.py`, and `tests/test_phase6.py`.

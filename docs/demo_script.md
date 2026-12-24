# 5-Minute Project Demonstration Script

**Project:** Haystack — Intelligent Document Search & Question Answering  
**Presenter Setup (before starting):**
- Terminal 1: `venv\Scripts\python.exe -m streamlit run app.py` (open `http://localhost:8501`)
- Terminal 2: `venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000` (open `http://127.0.0.1:8000/docs`)

---

## [0:00–0:45] Problem & Architecture Introduction
- State the goal: local, CPU-only **intelligent document search, ML relevance scoring, and extractive QA** built with Haystack `3.3.0`, scikit-learn `1.7.2`, Streamlit, and FastAPI — **zero paid APIs or external keys**.
- Highlight the synthetic educational corpus (`180` docs, `12` categories, `360` curated query-document pairs, `36` queries with `27/9` query-grouped split and `0` overlap).
- Note the two separate entry points (`app.py` and `api.py`) sharing `src/` and `preprocessing/`.

## [0:45–1:45] Live Demo — Intelligent Search Tab (`app.py`)
- Point out **`bm25_only`** is the default mode because it achieved the highest ranking scores in our honest held-out evaluation.
- Run query: **`BM25 keyword retrieval in Haystack pipeline`**.
- Expand top result, showing title, content, `document_id`, category, source provenance, and BM25 score.
- Switch mode dropdown to **`BM25 + Tuned L1 Logistic Regression`** and re-run to demonstrate live ML relevance scores alongside BM25 scores (noting scores are estimated relevance, not calibrated confidence percentages).

## [1:45–2:45] Live Demo — Extractive Question Answering Tab (`app.py`)
- Ask **`How does BM25 rank documents?`** → highlight extracted sentence from **`DOC_091` (*How the BM25 Probabilistic Ranking Algorithm Works*)** with full supporting passage.
- Ask **`What is the current stock price of Apple today?`** → show clean **abstention** (`answered=False`, no fabricated answer or source).
- Briefly clarify: extractive sentence selection, **not** generative LLM QA.

## [2:45–3:45] Model & Ranking Performance Tab (`app.py`)
- Show **classification metrics** (`Logistic Regression` baseline CV F1 `0.7261`, ROC-AUC `0.8516`; tuned L1 LR CV F1 `0.7531`, ROC-AUC `0.8718`, keeping only `bm25_score` & `query_doc_jaccard`).
- Show the **learning curve** (generalization gap closed `0.1418 → 0.0156`).
- Show **ranking evaluation** separately: explain honestly why pure BM25 won (`P@1=1.0000`, `MRR=1.0000`, `nDCG@5=0.8691` judged pool) while tuned L1 LR beat baseline LR on `nDCG@5`.

## [3:45–4:30] Live Demo — FastAPI Swagger UI (`127.0.0.1:8000/docs`)
- Execute `GET /health` (`status: ok`, `indexed_documents: 180`, `model_available: true`).
- Execute `GET /model-info` (9-feature contract & active L1 features).
- Execute `POST /search` (default `bm25_only`) and `POST /predict` (powered by packaged `models/production_pipeline.pkl`).

## [4:30–5:00] Closing Summary & Honest Limitations
- Summarize verification: smoke test + all Phase 3–7 test suites passing, `pip check` clean, exact reload parity verified (`max diff = 0.0`).
- Close with key limitations & next steps: synthetic KB, small held-out query sample (`n=9`), incomplete corpus judgments (`10/180`), and future real-world query logs + hybrid dense/BM25 retrieval.

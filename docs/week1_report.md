# Week 1 Report (Draft) — Project Foundation, Environment & Initial Search Application

**Project:** Haystack — Intelligent Document Search and Question Answering System  
**Program:** CYNARIS AI/ML Internship Practice Project  
**Status:** Draft (based strictly on verified foundation and Phase 3 outputs)

---

## 1. Environment & Repository Setup

- **Operating System:** Windows
- **Python Environment:** Isolated existing virtual environment `venv\` (`Python 3.10.11`)
- **Pinned IDE Interpreter:** `.vscode/settings.json` configured to `${workspaceFolder}/venv/Scripts/python.exe`
- **Core Packages Verified (`pip check` -> `No broken requirements found.`):**
  - `haystack-ai==3.3.0`, `pandas==2.3.3`, `numpy==2.2.6`, `scipy==1.15.3`
  - `scikit-learn==1.7.2`, `imbalanced-learn==0.14.2`, `joblib==1.6.0`
  - `matplotlib==3.10.9`, `seaborn==0.13.2`, `pypdf==7.4.2`
  - `fastapi==0.162.5`, `uvicorn==0.54.0`, `pydantic==2.14.4`, `streamlit==1.65.0`, `jupyter==1.1.1`
- **Git Repository Isolation:** Standalone repository initialized inside `Haystack_Practice_Project` on branch `main` with no remotes configured (fully decoupled from unrelated projects). Duplicate unused `.venv` directory (MSYS2 Python 3.14.7, pip-only) removed safely during cleanup.

---

## 2. Official Haystack Framework Usage & Upstream Cloning Status

- **How Haystack is Used:** Uses the official `haystack-ai==3.3.0` library installed inside `venv\`, building modular search pipelines with `Document`, `Pipeline`, `InMemoryDocumentStore`, and `InMemoryBM25Retriever` — completely offline with no API keys or downloaded neural models.
- **Upstream Cloning Requirement Status:** The official upstream `deepset-ai/haystack` Git repository is cloned **separately** for reference at `C:\Users\mr027\OneDrive\Documents\CYNARIS\Haystack_Official_Reference` (verified read-only commit `604d296`). Cloning is kept distinct from execution: upstream repository examples were **not** run, and this project executes the official `haystack-ai==3.3.0` PyPI package installed in `venv\`.

---

## 3. Initial Project Structure & Smoke Test

- Created structured project directories (`data/`, `docs/`, `notebooks/`, `outputs/figures/`, `outputs/metrics/`, `preprocessing/`, `src/`, `tests/`, `datasets/`, `documents/`, `models/`, `reports/`).
- Created foundational files: `README.md`, `requirements.txt`, `.gitignore`, empty `.env.example`, `src/__init__.py`, and `tests/smoke_test_haystack.py`.
- **BM25 Smoke Test (`tests/smoke_test_haystack.py`):**
  - Indexed `5` sample documents in `InMemoryDocumentStore`.
  - Query: `'BM25 keyword retrieval for Haystack document search'`.
  - Top 3 retrieved documents: `doc_1` (`5.9710`), `doc_2` (`5.5014`), `doc_4` (`1.4122`).
  - Result: **PASSED** (exit code `0`).

---

## 4. Week 1 Application Output (`app.py`)

Built a working Streamlit search interface powered by the project's actual `180`-document synthetic knowledge base (`data/sample_dataset.csv`) through `preprocessing.pipeline.build_search_index_from_csv(...)`:

- Search query text input with sample query prompts.
- Optional sidebar category metadata filter and `top_k` slider (`1`–`15`).
- Expandable ranked document cards displaying title, BM25 score, content, document ID, category, source provenance, and keywords.
- Sortable results summary table, KPI metric cards (`180` docs, `180` indexed chunks, `12` categories, mean word count `57.1`), and a Matplotlib category distribution chart.
- Verified headless HTTP server startup (`GET /_stcore/health` → `200 ok`, `GET /` → `200`, `6463` bytes).

### Screenshot Status (`docs/week1_output.png`)

A genuine screenshot has **not** been auto-captured inside the non-interactive execution environment (no fake image was generated). Please capture it manually:

1. Run `venv\Scripts\python.exe -m streamlit run app.py`.
2. Open the local URL printed by Streamlit (default `http://localhost:8501`).
3. Confirm results render for `BM25 keyword retrieval in Haystack pipeline`.
4. Save a browser screenshot to `docs/week1_output.png`.

---

## 5. Multi-Query Haystack Retrieval Verification

All 6 diverse test queries returned the expected category at **Rank 1** inside the 180-document corpus:

| Query | Top-1 Document | Category | BM25 Score |
| :--- | :--- | :--- | :---: |
| `BM25 keyword retrieval in Haystack pipeline` | `DOC_085` | Haystack | `17.0117` |
| `StandardScaler and MinMaxScaler normalization` | `DOC_159` | Data preprocessing | `12.3603` |
| `FastAPI Pydantic validation and Uvicorn ASGI server` | `DOC_123` | FastAPI | `23.2781` |
| `Streamlit cache_resource sidebar layout` | `DOC_138` | Streamlit | `13.5751` |
| `confusion matrix precision recall and f1 score` | `DOC_168` | Model evaluation | `19.6736` |
| `RAG chunk size overlap and source citations` | `DOC_108` | Retrieval-Augmented Generation | `17.9010` |

# User Guide — Haystack Intelligent Document Search & QA

## Prerequisites
- Windows with the existing project virtual environment `venv\` (`Python 3.10.11`, CPU-only — no GPU, CUDA, PyTorch, or API keys required).

## Windows CMD Quick Start

### 1. Activate the original virtual environment
```cmd
venv\Scripts\activate.bat
```

### 2. Launch the Streamlit Application
```cmd
venv\Scripts\python.exe -m streamlit run app.py
```
Open the local URL printed in the terminal (default `http://localhost:8501`).

**Tabs available:**
1. **Intelligent Search** — query box, example queries, retrieval mode selector (`bm25_only`, `bm25_baseline_ml`, `bm25_tuned_ml`), `top_k` slider, optional category filter, execution time, expandable document cards with BM25 & ML relevance scores, and summary table.
2. **Question Answering** — extractive sentence-level QA grounded directly in retrieved passages, including abstention when the knowledge base lacks evidence.
3. **Model Performance** — separated classification vs. ranking evaluation tables and figures.
4. **Dataset Overview** — corpus KPIs, category chart, numeric summary, and cleaned sample rows.
5. **About the Project** — architecture, provenance notice, production package metadata, and limitations.

### 3. Launch the FastAPI REST Service (Separate Terminal)
```cmd
venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000/docs` to test endpoints interactively via Swagger UI.

### 4. Reproduce Evaluation & Packaging
```cmd
venv\Scripts\python.exe src\train_models.py
venv\Scripts\python.exe src\evaluate_models.py
venv\Scripts\python.exe src\tune_model.py
venv\Scripts\python.exe src\evaluate_ranking.py
venv\Scripts\python.exe src\package_model.py
```

### 5. Run All Verification Suites
```cmd
venv\Scripts\python.exe tests\smoke_test_haystack.py
venv\Scripts\python.exe tests\test_phase3.py
venv\Scripts\python.exe tests\test_phase4.py
venv\Scripts\python.exe tests\test_phase5.py
venv\Scripts\python.exe tests\test_production_pipeline.py
venv\Scripts\python.exe tests\test_phase6.py
venv\Scripts\python.exe tests\test_qa_regression.py
venv\Scripts\python.exe -m pip check
```

## Notes
- All documents are from the synthetic educational knowledge base (`CYNARIS Synthetic Educational KB v1.0`).
- ML relevance scores represent estimated ranking scores from `predict_proba`, not calibrated probabilities.
- Extractive QA selects existing sentences from indexed documents; it does not call an LLM or invent text.

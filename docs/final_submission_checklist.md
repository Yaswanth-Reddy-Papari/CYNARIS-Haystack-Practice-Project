# Final Submission Checklist — CYNARIS Haystack Practice Project

Use this checklist before pushing to GitHub and submitting on the CYNARIS portal.

---

## A. Technical & Deliverable Readiness (Verified)
- [x] Isolated Python `3.10.11` virtual environment (`venv\`) — `pip check` reports no broken requirements
- [x] Independent Git repository on branch `main` (zero unrelated remotes)
- [x] `.gitignore` excludes `venv/`, `.venv/`, `.env`, credentials, `__pycache__/`, `.vscode/`, logs — and **keeps** `!models/*.pkl` tracked
- [x] Week 1–4 official datasets (`data/sample_dataset.csv`, `relevance_pairs.csv`, `cleaned_dataset.csv`, `processed_dataset.csv`, `scaled_dataset.csv`, `ml_training_dataset.csv`, `query_splits.csv`, `scored_records.csv`)
- [x] All 4 executed Jupyter notebooks (`week2_day1_eda.ipynb`, `feature_engineering.ipynb`, `scaling.ipynb`, `week3_model_training.ipynb`, `week4_model_evaluation.ipynb`) — 5 notebooks total
- [x] All model artifacts (`best_model.pkl`, `tuned_model.pkl`, `production_pipeline.pkl`, `logistic_regression.pkl`, `decision_tree.pkl`, `random_forest.pkl`, `results.csv`, `model_card.md`, `production_metadata.json`, `decision_tree_rules.txt`, `ranking_results.csv`, `tuning_summary.json`)
- [x] Default search mode set to **`bm25_only`** (best evaluated ranking), with `bm25_baseline_ml` and `bm25_tuned_ml` preserved and `models/production_pipeline.pkl` powering `POST /predict`
- [x] Extractive QA bug fixed (`"How does BM25 rank documents?"` now cites BM25 doc `DOC_091`, not `DOC_095`)
- [x] Upgraded 5-tab Streamlit UI (`app.py`) & separate FastAPI REST API (`api.py`)
- [x] Complete test suites passing (smoke test + Phases 3–7 + production pipeline tests)
- [x] Complete documentation (`README.md`, `docs/week1_report.md`–`week4_report.md`, `model_performance.md`, `ranking_evaluation.md`, `api_documentation.md`, `user_guide.md`, `final_project_report.md`, `viva_preparation.md`, `demo_script.md`)

## B. Screenshots & Visual Evidence (Check / Capture Manually)
- [x] `docs/week1_output.png` exists on disk (already captured by user)
- [ ] Capture updated **Intelligent Search** tab screenshot (`docs/screenshot_search.png`) showing `bm25_only` default mode
- [ ] Capture **Question Answering** tab screenshot (`docs/screenshot_qa.png`) showing `"How does BM25 rank documents?"` → `DOC_091`
- [ ] Capture **Model Performance** tab screenshot (`docs/screenshot_performance.png`) showing classification vs. ranking separation
- [ ] Capture **FastAPI Swagger UI** screenshot (`docs/screenshot_swagger.png`) at `http://127.0.0.1:8000/docs`

## C. Pending Manual GitHub & Portal Actions (Not Performed by Agent)
- [x] Official upstream `deepset-ai/haystack` repository verified separately at `C:\Users\mr027\OneDrive\Documents\CYNARIS\Haystack_Official_Reference` (commit `604d296`; reference clone only — upstream examples were not executed; this app uses `haystack-ai==3.3.0` from PyPI)
- [ ] Review `git status` and note that `README.md` / draft reports contain local `file:///` links — optionally convert any `file:///` links to relative GitHub links before pushing
- [ ] Run `git add .` and `git commit -m "Complete Haystack Search & QA internship project"` on `main`
- [ ] Create your GitHub repository, add remote (`git remote add origin <URL>`), and push (`git push -u origin main`)
- [ ] Submit weekly reports (`week1`–`week4`), final report, repository URL, and screenshots on the CYNARIS portal

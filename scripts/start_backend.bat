@echo off
cd /d "%~dp0.."
echo Starting Haystack FastAPI backend on http://127.0.0.1:8000 ...
venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000

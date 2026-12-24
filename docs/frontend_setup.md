# Frontend Setup & Launch Guide

## Prerequisites
- Existing Python virtual environment: `venv\` (`Python 3.10.11`)
- Node.js `v22.20.0` / npm `10.9.3` (no extra Python venv needed)

## One-Click Windows Launch
```cmd
scripts\start_haystack.bat
```
Starts:
- FastAPI Backend: `http://127.0.0.1:8000` (Swagger: `http://127.0.0.1:8000/docs`)
- Next.js Frontend: `http://localhost:3000`

## Manual Launch Commands
**Terminal 1 — FastAPI Backend:**
```cmd
venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Next.js Frontend:**
```cmd
cd frontend
npm run dev
```

**Production Build & Run:**
```cmd
cd frontend
npm run build
npm run start
```

**Streamlit Fallback Application (Preserved Untouched):**
```cmd
venv\Scripts\python.exe -m streamlit run app.py
```

## Environment Variables (`frontend/.env.example`)
- `BACKEND_URL` — Server-side proxy target (default `http://127.0.0.1:8000`).
- `NEXT_PUBLIC_API_BASE` — Client API prefix (default `/api-proxy`).

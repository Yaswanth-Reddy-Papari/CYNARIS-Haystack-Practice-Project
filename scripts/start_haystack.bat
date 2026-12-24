@echo off
cd /d "%~dp0.."
echo Launching Haystack Knowledge Intelligence Platform...
start "Haystack Backend (FastAPI)" cmd /k "%~dp0start_backend.bat"
timeout /t 3 /nobreak >nul
start "Haystack Frontend (Next.js)" cmd /k "%~dp0start_frontend.bat"
echo.
echo Backend:  http://127.0.0.1:8000/docs
echo Frontend: http://localhost:3000
echo Fallback Streamlit: venv\Scripts\python.exe -m streamlit run app.py

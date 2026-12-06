@echo off
rem Starts the Nightingale dashboard.
rem   Double-click this file, or run it from a terminal in the project folder:
rem     start_dashboard.cmd               opens your browser after a few seconds
rem     start_dashboard.cmd --no-browser  does not open the browser
rem   Stop the dashboard with Ctrl+C, or close this window.

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The project's Python was not found at .venv\Scripts\python.exe
    echo This file must stay in the project folder, D:\PRJ-1\medical.
    pause
    exit /b 1
)

rem Let Python trust Aura's certificate, using the certificate list that comes with the project.
rem Without this the dashboard still works, with the local copy of the graph instead of Aura.
for /f "delims=" %%i in ('.venv\Scripts\python.exe -c "import certifi; print(certifi.where())" 2^>nul') do set "SSL_CERT_FILE=%%i"

if /i not "%~1"=="--no-browser" (
    start "" /b cmd /c "ping -n 9 127.0.0.1 >nul & start http://127.0.0.1:8501"
)

.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
pause

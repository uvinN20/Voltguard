@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating the local Python 3.12 environment...
  py -3.12 -m venv .venv
  if errorlevel 1 goto python_missing
)
".venv\Scripts\python.exe" -c "import numpy,pandas,sklearn,joblib,streamlit,tzdata; assert (numpy.__version__,pandas.__version__,sklearn.__version__,joblib.__version__,streamlit.__version__,tzdata.__version__) == ('2.3.5','2.2.3','1.8.0','1.5.3','1.68.0','2025.2')" >nul 2>&1
if not errorlevel 1 goto launch
echo Installing the pinned packages (first run)...
".venv\Scripts\python.exe" -m pip --disable-pip-version-check install -r requirements.txt
if errorlevel 1 goto setup_failed
:launch
echo Open http://127.0.0.1:8501 if the dashboard does not open automatically.
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto setup_failed
exit /b 0
:python_missing
echo Python 3.12 is required for this launcher. Install it with the Python launcher enabled.
echo You can open OPEN_DEMO.html now without installing Python.
pause
exit /b 1
:setup_failed
echo Setup could not finish. Check the message above. The offline demo is OPEN_DEMO.html.
pause
exit /b 1

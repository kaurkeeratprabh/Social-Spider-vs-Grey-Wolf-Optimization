@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" call ".venv\Scripts\activate.bat"
echo Starting SSO vs GWO live dashboard... (close this window to stop it)
python -m streamlit run dashboard/app.py
pause

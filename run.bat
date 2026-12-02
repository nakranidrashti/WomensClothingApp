
@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3.13 -m venv .venv
)

call ".venv\Scripts\activate.bat"

echo Checking dependencies...
python -m pip install -r requirements.txt

echo Starting Women's Clothing Application...
streamlit run app.py

pause

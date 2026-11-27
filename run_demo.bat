@echo off
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  py -m venv .venv
)
call .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.train --data data\sample_emails.csv --output-dir results_demo --model-dir models_demo
pause

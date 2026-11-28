@echo off
REM One-time setup: creates .venv, installs oaksim, runs a self-check.
cd /d %~dp0
where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
set PYTHONUTF8=1
python -m oaksim check
echo.
echo Setup done. Try:  demo_dronet.bat   or   demo_agent.bat
pause

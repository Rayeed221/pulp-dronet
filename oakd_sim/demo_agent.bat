@echo off
REM Simulator + the LLM drone agent (needs Ollama running with qwen3.5:latest, or add --demo).
cd /d %~dp0
call .venv\Scripts\activate
set PYTHONUTF8=1
set WORLD=%1
if "%WORLD%"=="" set WORLD=worlds\room.yaml
start "oaksim simulator" cmd /k python -m oaksim sim --world %WORLD% --viewer --preview
timeout /t 6 /nobreak >nul
python -m oaksim drone --cwd ..\tiny-pulp-dronet-v3\oak_d_lite_dronet -- python run_agent.py --mavlink-url tcp:127.0.0.1:5763 --allow-takeoff --display %2 %3 %4

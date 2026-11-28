@echo off
REM Simulator in its own window + your UNCHANGED run_dronet_oak.py as the companion computer.
cd /d %~dp0
call .venv\Scripts\activate
set PYTHONUTF8=1
set WORLD=%1
if "%WORLD%"=="" set WORLD=worlds\corridor.yaml
start "oaksim simulator" cmd /k python -m oaksim sim --world %WORLD% --viewer --preview --takeoff 1.2
timeout /t 6 /nobreak >nul
python -m oaksim drone --cwd ..\tiny-pulp-dronet-v3\oak_d_lite_dronet -- python run_dronet_oak.py --mavlink

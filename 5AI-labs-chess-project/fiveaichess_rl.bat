@echo off
rem Starts the RL agent: it decides how far every line is searched. Uses the Python of the venv if it exists
set ROOT=%~dp0
cd /d "%ROOT%"
if exist "%ROOT%.venv\Scripts\python.exe" (
    "%ROOT%.venv\Scripts\python.exe" -m fiveaichess.engines.rl_engine
) else (
    python -m fiveaichess.engines.rl_engine
)

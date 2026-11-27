@echo off
rem Start de minimax-engine (zonder snoeien); gebruikt de venv-Python als die bestaat (nodig voor En Croissant)
set ROOT=%~dp0
if exist "%ROOT%.venv\Scripts\python.exe" (
    "%ROOT%.venv\Scripts\python.exe" -m fiveaichess.engines.minimax_engine
) else (
    python -m fiveaichess.engines.minimax_engine
)

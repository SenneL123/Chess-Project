@echo off
rem Start de alfa-beta-engine; gebruikt de venv-Python als die bestaat (nodig voor En Croissant)
set ROOT=%~dp0
if exist "%ROOT%.venv\Scripts\python.exe" (
    "%ROOT%.venv\Scripts\python.exe" -m fiveaichess.engines.alphabeta_engine
) else (
    python -m fiveaichess.engines.alphabeta_engine
)

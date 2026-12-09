
@echo off
set ROOT=%~dp0

cd /d "%ROOT%"

set PYTHON=%ROOT%..\venv\Scripts\python.exe

if exist "%PYTHON%" (
    "%PYTHON%" -m fiveaichess.engines.minimax_engine
) else (
    echo Virtual environment niet gevonden: %PYTHON% 1>&2
    exit /b 1
)

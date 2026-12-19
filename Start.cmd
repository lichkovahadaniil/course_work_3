@echo off
cd /d "%~dp0"
set "PYTHONPATH=%CD%;%CD%\.deps"
set "PYTHONUTF8=1"
if not exist ".tmp" mkdir ".tmp"
set "TEMP=%CD%\.tmp"
set "TMP=%TEMP%"
set "CUDA_CACHE_PATH=%TEMP%\cuda"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -B launch.pyw
) else (
    start "" pythonw.exe -B launch.pyw
)

@echo off
cd /d "%~dp0"
set "PYTHONPATH=%CD%;%CD%\.deps"
set "PYTHONUTF8=1"
python -B demo.py
if errorlevel 1 pause

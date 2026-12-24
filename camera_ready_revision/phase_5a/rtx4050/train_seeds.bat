@echo off
cd /d "%~dp0"
.venv\Scripts\python run.py verify || exit /b 1
.venv\Scripts\python run.py train || exit /b 1
.venv\Scripts\python run.py collect

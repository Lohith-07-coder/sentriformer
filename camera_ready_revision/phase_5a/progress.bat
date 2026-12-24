@echo off
cd /d "%~dp0..\.."
.venv-phase2\Scripts\python.exe camera_ready_revision\phase_5a\queues.py || (pause & exit /b 1)
start "" "private\phase5a\dashboard.html"

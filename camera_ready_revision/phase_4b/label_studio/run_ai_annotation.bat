@echo off
setlocal
set "HERE=%~dp0"
pushd "%~dp0..\..\.." || exit /b 1
set "PY=.venv-labelstudio\Scripts\python.exe"
set "PYTHONUTF8=1"
".venv-phase2\Scripts\python.exe" -u "%HERE%publish_training.py" || goto fail
popd
if not defined SENTRI_BATCH_TEST pause
exit /b 0
:fail
echo Check the local setup and logs. No data was sent to a hosted annotation service.
popd
if not defined SENTRI_BATCH_TEST pause
exit /b 1

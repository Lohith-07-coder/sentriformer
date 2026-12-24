@echo off
setlocal
set "HERE=%~dp0"
pushd "%~dp0..\..\.." || exit /b 1
set "PY=.venv-labelstudio\Scripts\python.exe"
set "PYTHONUTF8=1"
if not exist ".venv-labelstudio\Scripts\python.exe" (
  uv venv --python 3.11 .venv-labelstudio
  if errorlevel 1 goto fail
)
uv pip install --python "%PY%" -r "%HERE%requirements.txt" || goto fail
uv pip check --python "%PY%" || goto fail
"%PY%" -c "from importlib.metadata import version;print('Label Studio',version('label-studio'))" || goto fail
popd
if not defined SENTRI_BATCH_TEST pause
exit /b 0
:fail
echo Check the local setup and logs. No data was sent to a hosted annotation service.
popd
if not defined SENTRI_BATCH_TEST pause
exit /b 1

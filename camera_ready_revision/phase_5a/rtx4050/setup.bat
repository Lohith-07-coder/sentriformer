@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv || exit /b 1
.venv\Scripts\python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 || exit /b 1
.venv\Scripts\python -m pip install transformers==5.27.1 scikit-learn==1.9.1 pyarrow==19.0.1 numpy==2.4.6 sentencepiece || exit /b 1
.venv\Scripts\python -m pip check || exit /b 1
nvidia-smi

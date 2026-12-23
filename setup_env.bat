@echo off
REM One-shot environment setup for TRACER on Windows.
REM
REM     setup_env.bat
REM
REM Uses conda when available (environment.yml), otherwise a local virtual
REM environment built from environment.txt. Either way it ends by installing
REM the `tracer` package in editable mode and running the test suite.
setlocal
cd /d "%~dp0"

where conda >nul 2>nul
if %errorlevel%==0 (
    echo == conda found: creating the "tracer" environment from environment.yml
    conda env create -f environment.yml || conda env update -f environment.yml --prune
    call conda activate tracer
    python -m pip install -e . --no-deps
) else (
    echo == conda not found: creating a local virtual environment from environment.txt
    python -m venv .venv
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    python -m pip install -r environment.txt
    python -m pip install -e .
)

python -c "import torch, numpy, tracer; print('torch', torch.__version__, '| numpy', numpy.__version__, '| tracer', tracer.__version__)"
echo == running the test suite
python -m unittest tests.test_tracer
echo == done. Try:  python reproduce/halting_eval.py --seed 0
endlocal

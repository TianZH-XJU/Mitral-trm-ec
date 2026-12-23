#!/usr/bin/env bash
# One-shot environment setup for TRACER (Linux / macOS, Git Bash on Windows).
#
#   bash setup_env.sh
#
# Uses conda when available (environment.yml), otherwise a local virtual
# environment built from environment.txt. Either way it ends by installing
# the `tracer` package in editable mode and running the test suite.
set -euo pipefail
cd "$(dirname "$0")"

if command -v conda >/dev/null 2>&1; then
    echo "== conda found: creating the 'tracer' environment from environment.yml"
    conda env create -f environment.yml 2>/dev/null \
        || conda env update -f environment.yml --prune
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate tracer
    python -m pip install -e . --no-deps
else
    echo "== conda not found: creating a local virtual environment from environment.txt"
    python3 -m venv .venv
    # shellcheck disable=SC1091
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r environment.txt
    python -m pip install -e .
fi

python -c "import torch, numpy, tracer; print('torch', torch.__version__, '| numpy', numpy.__version__, '| tracer', tracer.__version__)"
echo "== running the test suite"
python -m unittest tests.test_tracer
echo "== done. Try:  python reproduce/halting_eval.py --seed 0"

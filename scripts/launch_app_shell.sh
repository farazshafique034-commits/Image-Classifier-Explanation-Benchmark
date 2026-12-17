#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python_bin="$PWD/.venv/bin/python"

if [[ ! -x "$python_bin" ]]; then
    printf '%s\n' "The project virtual environment is missing at .venv/bin/python." >&2
    exit 1
fi

export PYTHONPATH="$PWD/src:$PWD"
export MPLBACKEND=Agg
export HF_HUB_OFFLINE=1
mkdir -p results/logs

if [[ "${1:-}" == "--check" ]]; then
    "$python_bin" -m pip check
    "$python_bin" -m pytest -q tests/test_phase2_engineering.py
    "$python_bin" -u scripts/audit_saved_study.py
    "$python_bin" -u scripts/check_demo.py
    exit 0
fi

port="${1:-8501}"
exec "$python_bin" scripts/run_workbench_streamlit.py run app/workbench.py \
    --server.address localhost --server.port "$port"

#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_dir"

python_bin="$project_dir/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    printf '%s\n' 'Project Python is missing at .venv/bin/python.' >&2
    exit 1
fi

export PYTHONPATH="$project_dir/src:$project_dir${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

port=$("$python_bin" - <<'AI375_LOCAL_PORT'
from socket import AF_INET, SOCK_STREAM, socket

with socket(AF_INET, SOCK_STREAM) as listener:
    listener.bind(("127.0.0.1", 0))
    print(listener.getsockname()[1])
AI375_LOCAL_PORT
)

printf 'Full Visual Explanation Lab — http://127.0.0.1:%s\n' "$port"
exec "$python_bin" -m streamlit run "$project_dir/app/Home.py" \
    --server.address 127.0.0.1 \
    --server.port "$port" \
    --server.headless false \
    --browser.serverAddress 127.0.0.1 \
    --browser.serverPort "$port" \
    --client.showSidebarNavigation true

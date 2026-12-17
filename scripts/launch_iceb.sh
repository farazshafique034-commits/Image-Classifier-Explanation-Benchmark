#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
python_bin="$root/.venv/bin/python"
export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg

if [[ ! -x "$python_bin" ]]; then
    printf '%s\n' 'Project Python is missing at .venv/bin/python.' >&2
    exit 1
fi

if [[ "${1:-}" == "--check" ]]; then
    exec "$python_bin" -B app/ICEB.py --check
fi

entry="$root/app/ICEB.py"
if ! "$python_bin" -B app/ICEB.py --check; then
    printf '%s\n' 'The ICEB shell could not start. Opening the standard app.' >&2
    entry="$root/app/Home.py"
fi

port=$("$python_bin" -B - <<'ICEB_PORT'
from socket import AF_INET, SOCK_STREAM, socket

with socket(AF_INET, SOCK_STREAM) as listener:
    listener.bind(("127.0.0.1", 0))
    print(listener.getsockname()[1])
ICEB_PORT
)

printf '\nICEB · http://127.0.0.1:%s\n' "$port"
exec "$python_bin" -m streamlit run "$entry" \
    --server.address 127.0.0.1 \
    --server.port "$port" \
    --browser.serverAddress 127.0.0.1 \
    --browser.serverPort "$port" \
    --server.headless false \
    --client.toolbarMode viewer \
    --client.showSidebarNavigation true

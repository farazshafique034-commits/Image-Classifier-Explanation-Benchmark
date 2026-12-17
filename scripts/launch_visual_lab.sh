#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

case "${1:-}" in
    --check-design)
        exec .venv/bin/python -B -m pytest -q -p no:cacheprovider tests/test_design_system.py
        ;;
    --check-shell)
        exec .venv/bin/python -B -m pytest -q -p no:cacheprovider \
            tests/test_design_system.py tests/test_app_shell.py
        ;;
esac

export AI375_DISPLAY_PROFILE=workbench
if [[ "${1:-}" == "--projector" ]]; then
    shift
    export AI375_DISPLAY_PROFILE=projector
    export STREAMLIT_CLIENT_TOOLBAR_MODE=minimal
fi

if [[ "$#" -gt 1 || ( "$#" -eq 1 && ! "${1:-}" =~ ^[0-9]+$ ) ]]; then
    printf '%s\n' "Usage: bash scripts/launch_visual_lab.sh [--projector] [port]" \
        "       bash scripts/launch_visual_lab.sh --check-shell" >&2
    exit 2
fi

export STREAMLIT_THEME_BASE=".streamlit/theme_${AI375_DISPLAY_PROFILE}.toml"
printf 'Display profile: %s\n' "$AI375_DISPLAY_PROFILE"
exec bash scripts/launch_app_shell.sh "$@"

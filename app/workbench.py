"""Shared entrypoint for the existing Visual Explanation Lab pages.

Explain owns the existing active_explanation session record. The shell reads
its recorded device and leaves case data and widget keys with the pages.
The launcher selects the display profile for the process.
"""

from collections.abc import Mapping
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

import streamlit as st

from app.services.design_system import evidence_card, inject_css, is_projector


ACTIVE_EXPLANATION_KEY = "active_explanation"
REFERENCE_SUMMARY = Path(
    "results/runs/phase5_faithfulness/20261217T065555636374Z/summary.json"
)
PROJECT_CONFIG = Path("config/project.toml")

PAGE_SECTIONS = {
    "explain": "Explore",
    "compare": "Explore",
    "experiment lab": "Explore",
    "benchmark dashboard": "Evidence",
    "failures and sanity checks": "Evidence",
    "about": "Evidence",
    "presenter": "Present",
}


def page_files(app_dir: Path) -> list[Path]:
    """Find the existing page scripts and put numbered pages in order."""
    def order(path: Path) -> tuple[int, str]:
        prefix = re.match(r"\d+", path.stem)
        return (int(prefix.group()) if prefix else 0, path.name.casefold())

    return sorted(
        (
            path for path in (app_dir / "pages").glob("*.py")
            if path.is_file() and not path.name.startswith("_")
        ),
        key=order,
    )


def reference_run_fields(project_root: Path) -> dict[str, str]:
    summary_path = project_root / REFERENCE_SUMMARY
    try:
        report = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not report:
            raise ValueError("Expected a saved benchmark summary.")
        run_id = summary_path.parent.name
        stamp = datetime.strptime(run_id, "%Y%m%dT%H%M%S%fZ")
        run_fields = {
            "Phase 5 reference run": run_id,
            "Run time (UTC)": stamp.strftime("%Y-%m-%d %H:%M:%S"),
        }
    except (OSError, ValueError):
        run_fields = {
            "Phase 5 reference run": "Saved summary unavailable",
            "Run time (UTC)": "Unavailable",
        }

    try:
        config_bytes = (project_root / PROJECT_CONFIG).read_bytes()
        config_prefix = sha256(config_bytes).hexdigest()[:12]
    except OSError:
        config_prefix = "Unavailable"

    return {**run_fields, "Current config SHA-256 prefix": config_prefix}


def explanation_device(state: Mapping) -> str:
    case = state.get(ACTIVE_EXPLANATION_KEY)
    if not isinstance(case, Mapping) or not case:
        return "No active explanation"

    for field in ("device_used", "actual_device", "device"):
        value = str(case.get(field, "")).strip().casefold()
        if re.fullmatch(r"(?:cpu|mps|cuda)(?::\d+)?", value):
            return value.upper()

    return "Device unavailable for this case"


def run_app(app_dir: Path) -> None:
    projector = is_projector()
    st.set_page_config(
        page_title="Visual Explanation Lab",
        layout="wide",
        initial_sidebar_state="collapsed" if projector else "auto",
    )

    groups = {
        "": [st.Page(app_dir / "Home.py", title="Home", default=True)],
        "Explore": [],
        "Evidence": [],
        "Present": [],
    }
    for path in page_files(app_dir):
        page = st.Page(path)
        name = " ".join(page.title.replace("_", " ").casefold().split())
        groups[PAGE_SECTIONS.get(name, "Explore")].append(page)

    page = st.navigation(
        {section: pages for section, pages in groups.items() if pages},
        position="sidebar",
        expanded=True,
    )
    inject_css()

    body = st.container()
    footer = st.empty()
    saved_fields = reference_run_fields(app_dir.parent)
    device_before = explanation_device(st.session_state)

    with footer.container():
        evidence_card(
            "Run provenance",
            {**saved_fields, "Session explanation device": device_before},
        )

    with body:
        page.run()

    device_after = explanation_device(st.session_state)
    if device_after != device_before:
        with footer.container():
            evidence_card(
                "Run provenance",
                {**saved_fields, "Session explanation device": device_after},
            )


if __name__ == "__main__":
    run_app(Path(__file__).resolve().parent)

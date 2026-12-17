"""Verify provenance and registered navigation using lightweight fixture pages."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

from app import workbench


def test_provenance_uses_saved_summary_and_current_config(tmp_path):
    summary = tmp_path / workbench.REFERENCE_SUMMARY
    summary.parent.mkdir(parents=True)
    summary.write_text('{"study": "fixture"}', encoding="utf-8")
    config = tmp_path / workbench.PROJECT_CONFIG
    config.parent.mkdir()
    config.write_bytes(b"seed = 17\n")

    fields = workbench.reference_run_fields(tmp_path)
    assert fields["Phase 5 reference run"] == summary.parent.name
    assert fields["Run time (UTC)"] == "2026-12-17 06:55:55"
    assert fields["Current config SHA-256 prefix"] == sha256(config.read_bytes()).hexdigest()[:12]

    summary.write_text("invalid JSON", encoding="utf-8")
    assert workbench.reference_run_fields(tmp_path)["Phase 5 reference run"] == "Saved summary unavailable"


def test_explanation_device_uses_recorded_fallback():
    state = {"active_explanation": {"device": "mps", "device_used": "cpu"}}
    assert workbench.explanation_device(state) == "CPU"
    assert workbench.explanation_device({}) == "No active explanation"
    assert workbench.explanation_device({"active_explanation": {"device": "auto"}}) == (
        "Device unavailable for this case"
    )


def test_navigation_retains_the_active_explanation(tmp_path):
    app_dir = tmp_path / "app"
    pages = app_dir / "pages"
    pages.mkdir(parents=True)

    entrypoint = app_dir / "workbench.py"
    entrypoint.write_text(
        Path(workbench.__file__).read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (app_dir / "Home.py").write_text(
        'import streamlit as st\n'
        'st.set_page_config(page_title="Home")\n'
        'st.title("Home fixture")\n'
        'st.page_link("pages/1_Explain.py", label="Explain")\n',
        encoding="utf-8",
    )
    (pages / "1_Explain.py").write_text(
        'import streamlit as st\n'
        'st.title("Explain fixture")\n'
        'if st.button("Create case", key="create_case"):\n'
        '    st.session_state["active_explanation"] = '
        '{"image_id": "fixture-image", "device_used": "cpu"}\n'
        'st.page_link("pages/2_Experiment_Lab.py", label="Experiment Lab")\n',
        encoding="utf-8",
    )
    (pages / "2_Experiment_Lab.py").write_text(
        'import streamlit as st\n'
        'st.title("Experiment Lab fixture")\n'
        'case = st.session_state.get("active_explanation")\n'
        'st.text(case["image_id"] if case else "Choose an explanation")\n'
        'st.page_link("Home.py", label="Home")\n'
        'if st.button("Return to Home", key="return_home"):\n'
        '    st.switch_page("Home.py")\n',
        encoding="utf-8",
    )

    project_root = Path(workbench.__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(project_root), env.get("PYTHONPATH", "")) if path
    )

    probe = """
import runpy
import sys
from unittest.mock import patch

from streamlit.runtime.pages_manager import PagesManager
from streamlit.testing.v1 import AppTest

use_registered_routes = runpy.run_path(
    "scripts/run_workbench_streamlit.py"
)["use_registered_routes"]
original_init = PagesManager.__init__

def initialize_registered_routes(self, *args, **kwargs):
    # AppTest resets page discovery before constructing each manager.
    # Reapply the same startup setting used by the actual launcher.
    use_registered_routes()
    original_init(self, *args, **kwargs)
    assert PagesManager.uses_pages_directory is False

with patch.object(PagesManager, "__init__", initialize_registered_routes):
    entrypoint = sys.argv[1]
    app = AppTest.from_file(entrypoint, default_timeout=8).run()
    assert not app.exception, app.exception
    assert app.title[0].value == "Home fixture"

    app.switch_page("pages/1_Explain.py").run()
    assert not app.exception, app.exception
    app.button(key="create_case").click().run()
    assert not app.exception, app.exception

    app.switch_page("pages/2_Experiment_Lab.py").run()
    assert not app.exception, app.exception
    assert app.title[0].value == "Experiment Lab fixture"
    assert app.text[0].value == "fixture-image"
    assert app.session_state["active_explanation"]["device_used"] == "cpu"

    app.button(key="return_home").click().run()
    assert not app.exception, app.exception
    assert app.title[0].value == "Home fixture"
    assert app.session_state["active_explanation"]["image_id"] == "fixture-image"

    direct = AppTest.from_file(entrypoint, default_timeout=8)
    direct.switch_page("pages/2_Experiment_Lab.py").run()
    assert not direct.exception, direct.exception
    assert direct.title[0].value == "Experiment Lab fixture"
    assert direct.text[0].value == "Choose an explanation"
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe, str(entrypoint)],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr

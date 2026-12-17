"""Checks for the design system that require no model checkpoints."""

import os
import re
import subprocess
import sys
import tomllib

import plotly.graph_objects as go
import pytest

from app.services import design_system as design


def contrast_ratio(first, second):
    def luminance(color):
        channels = [int(color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
        linear = [
            channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
            for channel in channels
        ]
        return sum(weight * value for weight, value in zip((0.2126, 0.7152, 0.0722), linear))

    darker, lighter = sorted((luminance(first), luminance(second)))
    return (lighter + 0.05) / (darker + 0.05)


def read_display_settings(output):
    """Read the display settings from Streamlit's config output."""
    wanted = {
        "theme": {"base", "backgroundColor", "baseFontSize"},
        "client": {"toolbarMode"},
    }
    settings = {}
    section = ""
    for raw_line in re.sub(r"\x1b\[[0-9;]*m", "", output).splitlines():
        line = raw_line.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            continue
        key, separator, _ = line.partition("=")
        key = key.strip()
        if separator and key in wanted.get(section, ()):
            settings[f"{section}.{key}"] = tomllib.loads(line)[key]
    return settings


@pytest.mark.parametrize("mode", ("workbench", "projector"))
def test_streamlit_cli_loads_local_profile(tmp_path, mode):
    (tmp_path / ".streamlit").mkdir()
    for name, relative_path in design.THEME_FILES.items():
        (tmp_path / relative_path).write_text(design.theme_toml(name), encoding="utf-8")
    (tmp_path / ".streamlit/config.toml").write_text(
        design.toml_table("theme", {"base": design.THEME_FILES["workbench"]}),
        encoding="utf-8",
    )

    env = {key: value for key, value in os.environ.items() if not key.startswith("STREAMLIT_")}
    env["STREAMLIT_THEME_BASE"] = design.THEME_FILES[mode]
    if mode == "projector":
        env["STREAMLIT_CLIENT_TOOLBAR_MODE"] = "minimal"

    result = subprocess.run(
        [sys.executable, "-B", "-m", "streamlit", "config", "show"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    actual = read_display_settings(result.stdout)
    expected = design.PROFILES[mode]
    assert actual.get("theme.base") == expected.base, actual
    assert str(actual.get("theme.backgroundColor", "")).lower() == expected.canvas.lower(), actual
    assert actual.get("theme.baseFontSize") == expected.font_size, actual
    if mode == "projector":
        assert actual.get("client.toolbarMode") == "minimal", actual
    print(f"{mode}: {expected.base} base, {expected.canvas} background, {expected.font_size} px")


@pytest.mark.parametrize("mode", ("workbench", "projector"))
def test_contrast_and_plotly_styles(mode):
    profile = design.PROFILES[mode]
    assert contrast_ratio(profile.text, profile.canvas) >= 4.5
    assert contrast_ratio(profile.muted, profile.surface) >= 4.5
    assert contrast_ratio("#FFFFFF", profile.primary) >= 4.5

    figure = go.Figure(layout={"template": design.plotly_template(mode)})
    assert figure.layout.template.layout.plot_bgcolor == profile.surface
    assert figure.layout.template.layout.scene.xaxis.backgroundcolor == profile.surface
    styles = [design.method_trace_style(method, mode) for method in design.METHOD_STYLES]
    assert len({style["line"]["dash"] for style in styles}) == len(styles)
    assert len({style["marker"]["symbol"] for style in styles}) == len(styles)
    assert all(contrast_ratio(style["line"]["color"], profile.surface) >= 3 for style in styles)
    for style in styles:
        go.Scatter(mode="lines+markers", **style)


def test_components_escape_display_text(monkeypatch):
    rendered = []
    monkeypatch.setattr(design.st, "html", rendered.append)
    design.inject_css("projector")
    design.card("Image <sample>", "Reference & control")
    design.metric_tile("Score <original>", "A&B")
    design.method_badge("grad_cam")
    design.evidence_card("Case details", {"Target": "<example>"})

    assert ".vel-card" in rendered[0]
    assert "&lt;sample&gt;" in rendered[1]
    assert "Reference &amp; control" in rendered[1]
    assert "A&amp;B" in rendered[2]
    assert "Grad-CAM" in rendered[3]
    assert "&lt;example&gt;" in rendered[4]


def test_projector_flag(monkeypatch):
    monkeypatch.delenv("AI375_DISPLAY_PROFILE", raising=False)
    assert design.display_mode() == "workbench"
    monkeypatch.setenv("AI375_DISPLAY_PROFILE", "projector")
    assert design.is_projector()

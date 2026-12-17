"""Shared display profiles, method styles, and UI components."""

from dataclasses import dataclass
from html import escape
import json
import os
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st


BODY_FONT = "Arial, Helvetica, sans-serif"
HEADING_FONT = "Avenir Next, Arial, sans-serif"
MONO_FONT = "Menlo, Consolas, monospace"
SALIENCY_COLORMAP = "Magma"
STYLESHEET = Path(__file__).resolve().parents[1] / "styles" / "workbench.css"

THEME_FILES = {
    "workbench": ".streamlit/theme_workbench.toml",
    "projector": ".streamlit/theme_projector.toml",
}


@dataclass(frozen=True)
class DisplayProfile:
    base: str
    canvas: str
    surface: str
    sidebar: str
    text: str
    muted: str
    border: str
    primary: str
    link: str
    font_size: int


PROFILES = {
    "workbench": DisplayProfile(
        "dark", "#070B16", "#0E1530", "#10172B", "#E8ECFF",
        "#8D97C0", "#516583", "#116C85", "#63DCF0", 16,
    ),
    "projector": DisplayProfile(
        "light", "#FFFFFF", "#F2F5FA", "#EAF0F8", "#101828",
        "#334155", "#748299", "#124C79", "#124C79", 20,
    ),
}


@dataclass(frozen=True)
class MethodStyle:
    label: str
    workbench: str
    projector: str
    dash: str
    marker: str

    def color(self, mode: str) -> str:
        return self.projector if mode == "projector" else self.workbench


METHOD_STYLES = {
    "grad_cam": MethodStyle("Grad-CAM", "#56B4E9", "#005F91", "solid", "circle"),
    "grad_cam_plus_plus": MethodStyle("Grad-CAM++", "#009E73", "#006B4F", "dash", "square"),
    "raw_attention": MethodStyle("Raw attention", "#E69F00", "#8A4B00", "dot", "diamond"),
    "attention_rollout": MethodStyle("Attention rollout", "#CC79A7", "#8F386C", "dashdot", "triangle-up"),
    "random": MethodStyle("Random control", "#9AA3B2", "#465568", "longdash", "x"),
    "center_first": MethodStyle("Center-first control", "#F0E442", "#635700", "longdashdot", "cross"),
}


def display_mode() -> str:
    return "projector" if os.environ.get("AI375_DISPLAY_PROFILE") == "projector" else "workbench"


def is_projector() -> bool:
    return display_mode() == "projector"


def is_safe_mode() -> bool:
    return os.environ.get("AI375_SAFE_MODE") == "1"


def toml_table(section: str, settings: dict) -> str:
    lines = [f"[{section}]"]
    lines.extend(f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in settings.items())
    return "\n".join(lines) + "\n"


def theme_toml(mode: str) -> str:
    profile = PROFILES[mode]
    main = {
        "base": profile.base,
        "primaryColor": profile.primary,
        "backgroundColor": profile.canvas,
        "secondaryBackgroundColor": profile.surface,
        "textColor": profile.text,
        "linkColor": profile.link,
        "linkUnderline": True,
        "borderColor": profile.border,
        "dataframeHeaderBackgroundColor": profile.surface,
        "dataframeHeaderTextColor": profile.text,
        "font": BODY_FONT,
        "headingFont": HEADING_FONT,
        "codeFont": MONO_FONT,
        "baseFontSize": profile.font_size,
        "baseFontWeight": 400,
        "baseRadius": "0.65rem",
        "showWidgetBorder": True,
        "showSidebarBorder": True,
        "headingFontSizes": ["2.6rem", "1.85rem", "1.25rem"],
        "metricValueFontSize": "2.1rem",
        "chartCategoricalColors": [style.color(mode) for style in METHOD_STYLES.values()],
    }
    sidebar = {
        "backgroundColor": profile.sidebar,
        "secondaryBackgroundColor": profile.surface,
    }
    return toml_table("theme", main) + "\n" + toml_table("theme.sidebar", sidebar)


def plotly_template(mode: str | None = None) -> go.layout.Template:
    selected = mode or display_mode()
    profile = PROFILES[selected]
    axis = {
        "gridcolor": profile.border,
        "linecolor": profile.border,
        "zerolinecolor": profile.border,
    }
    scene_axis = {**axis, "showbackground": True, "backgroundcolor": profile.surface}
    return go.layout.Template(
        layout={
            "paper_bgcolor": profile.canvas,
            "plot_bgcolor": profile.surface,
            "font": {"family": BODY_FONT, "color": profile.text, "size": profile.font_size - 1},
            "colorway": [style.color(selected) for style in METHOD_STYLES.values()],
            "colorscale": {"sequential": SALIENCY_COLORMAP},
            "xaxis": axis,
            "yaxis": axis,
            "scene": {
                "bgcolor": profile.canvas,
                "xaxis": scene_axis,
                "yaxis": scene_axis,
                "zaxis": scene_axis,
            },
            "hoverlabel": {"bgcolor": profile.surface, "font": {"color": profile.text}},
        }
    )


def method_trace_style(method: str, mode: str | None = None) -> dict:
    selected = mode or display_mode()
    style = METHOD_STYLES[method]
    color = style.color(selected)
    return {
        "name": style.label,
        "line": {"color": color, "dash": style.dash, "width": 3},
        "marker": {"color": color, "symbol": style.marker, "size": 7},
    }


def inject_css(mode: str | None = None) -> None:
    if is_safe_mode():
        return

    selected = mode or display_mode()
    profile = PROFILES[selected]
    dark = selected == "workbench"
    try:
        stylesheet = STYLESHEET.read_text(encoding="utf-8")
    except OSError:
        return

    variables = {
        "--vel-surface": profile.surface,
        "--vel-elevated": "#151D3D" if dark else "#F2F5FA",
        "--vel-text": profile.text,
        "--vel-muted": profile.muted,
        "--vel-border": profile.border,
        "--vel-primary": profile.primary,
        "--vel-heading": HEADING_FONT,
        "--vel-mono": MONO_FONT,
        "--vel-radius": "0.8rem",
        "--vel-brand": "linear-gradient(110deg, #22D3EE, #A78BFA, #F472B6)",
        "--vel-title-color": "transparent" if dark else profile.text,
        "--vel-glow-opacity": "0.44" if dark else "0",
        "--vel-hero-motion": "vel-drift 28s ease-in-out infinite alternate" if dark else "none",
    }
    declarations = "\n".join(f"{name}: {value};" for name, value in variables.items())
    st.html(f"<style>:root {{ {declarations} }}\n{stylesheet}</style>")


def card(title: str, description: str) -> None:
    if is_safe_mode():
        with st.container(border=True):
            st.subheader(title)
            st.text(description)
        return

    st.html(
        f'<article class="vel-card"><h3>{escape(title)}</h3>'
        f"<p>{escape(description)}</p></article>"
    )


def metric_tile(label: str, value: str, detail: str = "") -> None:
    if is_safe_mode():
        with st.container(border=True):
            st.metric(label, value)
            if detail:
                st.caption(detail)
        return

    detail_html = f"<p>{escape(detail)}</p>" if detail else ""
    st.html(
        f'<article class="vel-card"><h3>{escape(label)}</h3>'
        f'<div class="vel-metric">{escape(value)}</div>{detail_html}</article>'
    )


def method_badge(method: str, mode: str | None = None) -> None:
    style = METHOD_STYLES[method]
    if is_safe_mode():
        st.caption(style.label)
        return

    color = style.color(mode or display_mode())
    st.html(
        f'<span class="vel-method" style="--vel-method-color:{color}">'
        f"{escape(style.label)}</span>"
    )


def evidence_card(title: str, fields: dict[str, str]) -> None:
    if is_safe_mode():
        with st.container(border=True):
            st.subheader(title)
            for label, value in fields.items():
                st.text(f"{label}: {value}")
        return

    entries = "".join(
        f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
        for label, value in fields.items()
    )
    st.html(
        f'<article class="vel-card"><h3>{escape(title)}</h3>'
        f'<dl class="vel-evidence">{entries}</dl></article>'
    )

"""Check browser click events and collect the local Lab source for integration."""

from functools import lru_cache
from importlib.metadata import version
import json
from pathlib import Path
import sys

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
CHART_CONFIG = {"displaylogo": False, "scrollZoom": False}

PLOTLY_CLICK_HOOK = r"""
const plot = document.getElementById("{plot_id}");
plot.on("plotly_click", (event) => {
    const point = event.points?.[0];
    if (!point || point.data?.name !== "Grid samples") return;

    const cell = point.customdata ?? point.data.customdata?.[point.pointNumber];
    if (!cell || !Number.isInteger(cell[0]) || !Number.isInteger(cell[1])) return;

    window.parent.postMessage({
        source: "ai375-relief-probe",
        row: cell[0],
        column: cell[1],
        plotly_js_version: Plotly.version
    }, "*");
});
"""

BRIDGE_JS = r"""
export default function ({ parentElement, data, setTriggerValue }) {
    const frame = parentElement.querySelector("iframe");

    function receive(event) {
        if (event.source !== frame.contentWindow || event.origin !== "null") return;

        const message = event.data;
        if (message?.source !== "ai375-relief-probe") return;
        if (![1, 2].includes(message.row) || message.column !== message.row) return;

        setTriggerValue("patch", {
            row: message.row,
            column: message.column,
            plotly_js_version: message.plotly_js_version
        });
    }

    window.addEventListener("message", receive);
    if (frame.srcdoc !== data.chart) frame.srcdoc = data.chart;
    return () => window.removeEventListener("message", receive);
}
"""


def sample_chart(three_dimensional):
    marker = {"size": 12, "color": ["#16766E", "#E39A28"]}
    points = {
        "x": [1, 2], "y": [1, 2],
        "customdata": [[1, 1], [2, 2]],
        "mode": "markers+text",
        "text": ["Patch (1, 1)", "Patch (2, 2)"],
        "textposition": "top center",
        "marker": marker,
        "name": "Grid samples",
        "hovertemplate": "Row %{customdata[0]} · column %{customdata[1]}<extra></extra>",
    }
    if three_dimensional:
        figure = go.Figure(go.Scatter3d(z=[0.3, 0.8], **points))
        figure.update_layout(scene={
            "xaxis": {"title": "Column", "range": [0, 3]},
            "yaxis": {"title": "Row", "range": [3, 0]},
            "zaxis": {"title": "Display height", "range": [0, 1]},
            "dragmode": "orbit",
            "camera": {"eye": {"x": 1.5, "y": 1.5, "z": 1.5}},
        })
    else:
        figure = go.Figure(go.Scatter(**points))
        figure.update_xaxes(title="Column", range=[0.5, 2.5], tickvals=[1, 2])
        figure.update_yaxes(title="Row", range=[2.5, 0.5], tickvals=[1, 2])

    figure.update_layout(
        height=340, margin={"l": 12, "r": 12, "t": 18, "b": 10},
        clickmode="event+select", showlegend=False, uirevision="ai375-probe",
    )
    return figure


@lru_cache(maxsize=1)
def embedded_chart():
    return pio.to_html(
        sample_chart(True), include_plotlyjs=True, full_html=True,
        auto_play=False, post_script=PLOTLY_CLICK_HOOK, config=CHART_CONFIG,
    )


@st.cache_resource(show_spinner=False)
def register_bridge():
    return st.components.v2.component(
        "ai375_phase10_local_click_probe",
        html='<iframe title="3D patch click probe" sandbox="allow-scripts"></iframe>',
        css="iframe{display:block;width:100%;height:365px;border:0}",
        js=BRIDGE_JS,
    )


def selected_points(event):
    return event.get("selection", {}).get("points", [])


def handoff_report(event_report):
    pages = sorted(
        path for path in (ROOT / "app" / "pages").glob("*.py")
        if "experimentlab" in "".join(ch for ch in path.stem.lower() if ch.isalnum())
    )
    service = ROOT / "app" / "services" / "experiment_lab.py"
    sections = ["BEGIN AI375 PHASE 10 PART 3", json.dumps(event_report, indent=2, default=str)]
    if not pages:
        sections.append("Experiment Lab page filename not found.")
        sections.extend(f"Page available: {p.name}" for p in sorted((ROOT / "app" / "pages").glob("*.py")))

    for path in [*pages, service]:
        relative = path.relative_to(ROOT)
        try:
            source = path.read_text(encoding="utf-8")
        except OSError as error:
            sections.append(f"Could not read {relative}: {error}")
        else:
            sections.append(f"--- {relative} ---\n{source.rstrip()}")

    sections.append("END AI375 PHASE 10 PART 3")
    return "\n\n".join(sections)


def main():
    st.set_page_config(page_title="AI375 · 3D Picking Probe", layout="wide")
    st.title("3D picking probe")
    st.write("Click the colored dot for patch (2, 2) in each chart. Watch the reported points below each view.")

    left, right = st.columns(2)
    with left:
        st.subheader("2D control")
        native_2d = st.plotly_chart(
            sample_chart(False), key="native_2d_probe", width="stretch",
            on_select="rerun", selection_mode="points", config=CHART_CONFIG,
        )
        points_2d = selected_points(native_2d)
        st.json(points_2d)

    with right:
        st.subheader("Native 3D selection")
        native_3d = st.plotly_chart(
            sample_chart(True), key="native_3d_probe", width="stretch",
            on_select="rerun", selection_mode="points", config=CHART_CONFIG,
        )
        points_3d = selected_points(native_3d)
        st.json(points_3d)

    bridge_enabled = st.checkbox("Show direct Plotly click probe")
    if bridge_enabled:
        st.subheader("Direct Plotly click")
        if hasattr(getattr(st.components, "v2", None), "component"):
            mount = register_bridge()
            result = mount(
                data={"chart": embedded_chart()},
                key="direct_3d_probe",
                on_patch_change=lambda: None,
            )
            if result.patch is not None:
                st.session_state["probe_last_direct_patch"] = result.patch
            st.json(st.session_state.get("probe_last_direct_patch"))
        else:
            st.info("This installation does not expose Streamlit Components v2.")

    report = {
        "python": sys.version.split()[0],
        "streamlit": version("streamlit"),
        "plotly": version("plotly"),
        "native_2d_points": points_2d,
        "native_3d_points": points_3d,
        "direct_probe_enabled": bridge_enabled,
        "direct_3d_patch": st.session_state.get("probe_last_direct_patch"),
    }
    with st.expander("Copy results and Experiment Lab source"):
        st.code(handoff_report(report), language="text")


if __name__ == "__main__":
    main()

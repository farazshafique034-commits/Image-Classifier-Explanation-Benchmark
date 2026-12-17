"""Connect clicks on scoring-grid samples to Streamlit's patch controls."""

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from app.services.patch_handoff import patch_position
from app.services.saliency_relief import CHART_HEIGHT


FRAME_SCRIPT = r"""
const plot = document.getElementById("{plot_id}");
const view = plot.layout.uirevision;
const channel = "ai375-relief-picking";
const outline = plot.data.findIndex((trace) => trace.name === "Selected scoring patch");
const marker = plot.data.findIndex((trace) => trace.name === "Selected display cell");

window.addEventListener("message", (event) => {
    const message = event.data;
    if (event.source !== window.parent || message?.channel !== channel) return;
    if (message.kind !== "selection" || message.view !== view) return;

    const { border, dot } = message.selection;
    Plotly.restyle(plot, {
        x: [border.x, dot.x],
        y: [border.y, dot.y],
        z: [border.z, dot.z],
        customdata: [[], dot.customdata]
    }, [outline, marker]).catch((error) => console.warn("Patch highlight update failed", error));
});

plot.on("plotly_click", (event) => {
    const point = event.points?.[0];
    if (!point || point.data?.name !== "Grid samples") return;

    const cell = point.customdata ?? point.data.customdata?.[point.pointNumber];
    if (!cell || !Number.isInteger(cell[0]) || !Number.isInteger(cell[1])) return;

    window.parent.postMessage({
        channel,
        kind: "patch",
        view,
        row: cell[0],
        column: cell[1]
    }, "*");
});

window.parent.postMessage({ channel, kind: "ready", view }, "*");
"""

COMPONENT_SCRIPT = r"""
export default function ({ parentElement, data, setTriggerValue }) {
    const frame = parentElement.querySelector("iframe");
    const channel = "ai375-relief-picking";
    frame.ai375Listener?.abort();
    const listener = new AbortController();
    frame.ai375Listener = listener;

    function sendSelection() {
        frame.contentWindow?.postMessage({
            channel,
            kind: "selection",
            view: data.view,
            selection: data.selection
        }, "*");
    }

    function receive(event) {
        const message = event.data;
        if (event.source !== frame.contentWindow || event.origin !== "null") return;
        if (message?.channel !== channel || message.view !== data.view) return;

        if (message.kind === "ready") {
            sendSelection();
        } else if (
            message.kind === "patch"
            && Number.isInteger(message.row)
            && Number.isInteger(message.column)
            && message.row >= 1 && message.row <= data.side
            && message.column >= 1 && message.column <= data.side
        ) {
            setTriggerValue("patch", {
                view: message.view,
                row: message.row,
                column: message.column
            });
        }
    }

    window.addEventListener("message", receive, {signal: listener.signal});
    if (frame.srcdoc !== data.chart) {
        frame.srcdoc = data.chart;
    } else {
        sendSelection();
    }
    return () => listener.abort();
}
"""


def split_selection(figure):
    """Keep the chart geometry stable and pass highlights separately."""
    base = go.Figure(figure)
    traces = {trace.name: trace for trace in base.data}
    samples = traces["Grid samples"]
    border = traces["Selected scoring patch"]
    dot = traces["Selected display cell"]

    samples.customdata = np.asarray(samples.customdata).tolist()
    samples.marker.size = 5
    selection = {
        "border": {axis: list(getattr(border, axis)) for axis in ("x", "y", "z")},
        "dot": {axis: list(getattr(dot, axis)) for axis in ("x", "y", "z")},
    }
    selection["dot"]["customdata"] = np.asarray(dot.customdata).tolist()

    border.update(x=[], y=[], z=[])
    dot.update(x=[], y=[], z=[], customdata=[])
    return base, selection


@st.cache_data(show_spinner=False, max_entries=4)
def _embedded_chart(figure_json, _figure):
    """Cache the trusted document by its complete figure specification."""
    return pio.to_html(
        _figure, div_id="ai375-pickable-relief",
        include_plotlyjs=True, full_html=True, auto_play=False,
        post_script=FRAME_SCRIPT,
        config={"displaylogo": False, "responsive": True, "scrollZoom": False},
    )


@st.cache_resource(show_spinner=False)
def _register_picker():
    return st.components.v2.component(
        "ai375_relief_patch_picker",
        html='<iframe title="Select a scoring patch on the 3D relief" sandbox="allow-scripts"></iframe>',
        css=f"iframe{{display:block;width:100%;height:{CHART_HEIGHT + 18}px;border:0}}",
        js=COMPONENT_SCRIPT,
    )


def show_relief_picker(figure, side, widget_key, on_pick):
    base, selection = split_selection(figure)
    view = str(base.layout.uirevision)
    chart = _embedded_chart(base.to_json(), base)

    def receive_patch():
        state = st.session_state.get(widget_key, {}) or {}
        event = state.get("patch")
        if isinstance(event, dict) and event.get("view") == view:
            position = patch_position((event.get("row"), event.get("column")), side)
            if position is not None:
                on_pick(position)

    _register_picker()(
        key=widget_key,
        data={"chart": chart, "view": view, "selection": selection, "side": side},
        on_patch_change=receive_patch,
    )

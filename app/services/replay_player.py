"""Render measured replay steps in an offline player."""

import base64
import json

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots


def replay_figure(report, step_index=0, *, terrain=False, light=False):
    steps = report["steps"]
    current = steps[step_index]
    x = [step["protocol_percent"] for step in steps]
    background = "#FFFFFF" if light else "#0B1321"
    panel = "#F2F6F8" if light else "#101B2D"
    text = "#172A2A" if light else "#EAF1FA"
    accent = "#117A70" if light else "#48DDCC"

    if terrain:
        figure = make_subplots(
            rows=1, cols=2, specs=[[{"type": "xy"}, {"type": "surface"}]],
            column_widths=[0.56, 0.44], horizontal_spacing=0.11,
            subplot_titles=("Fixed-target probability", "Relative saliency terrain"),
        )
    else:
        figure = go.Figure()

    curve_traces = (
        go.Scatter(
            x=x, y=[step["random_low"] for step in steps], mode="lines",
            line={"width": 0}, showlegend=False, hoverinfo="skip",
        ),
        go.Scatter(
            x=x, y=[step["random_high"] for step in steps], mode="lines",
            line={"width": 0}, fill="tonexty",
            fillcolor="rgba(148,163,184,0.24)", name="Random-order range", hoverinfo="skip",
        ),
        go.Scatter(
            x=x, y=[step["random_mean"] for step in steps], mode="lines",
            name="Random mean", line={"color": "#8191A5", "dash": "dash"},
            hovertemplate="%{x:.1f}% · %{y:.2%}<extra>Random mean</extra>",
        ),
        go.Scatter(
            x=x, y=[step["probability"] for step in steps], mode="lines+markers",
            name="Ranked order", line={"color": accent, "width": 3},
            hovertemplate="%{x:.1f}% · %{y:.2%}<extra>Ranked order</extra>",
        ),
        go.Scatter(
            x=[current["protocol_percent"]], y=[current["probability"]], mode="markers",
            name="Current step", marker={"color": "#EBA33B", "size": 11},
            hovertemplate="%{x:.1f}% · %{y:.2%}<extra>Current step</extra>",
        ),
    )
    for trace in curve_traces:
        if terrain:
            figure.add_trace(trace, row=1, col=1)
        else:
            figure.add_trace(trace)

    operation = "removed" if report["mode"] == "deletion" else "restored"
    figure.update_xaxes(title_text=f"Protocol percent {operation}", range=[0, 100])
    figure.update_yaxes(title_text="Probability", range=[0, 1], tickformat=".0%")

    if terrain:
        side = report["grid_side"]
        axis = list(range(1, side + 1))
        visible = np.asarray(current["original_visible"], dtype=bool)
        heights = np.asarray(report["relative_saliency"])
        figure.add_trace(go.Surface(
            x=axis, y=axis, z=np.where(visible, heights, 0).tolist(),
            customdata=np.where(visible, "Original patch", "Filled patch").tolist(),
            colorscale="Inferno", cmin=0, cmax=1, showscale=False,
            hovertemplate=(
                "Row %{y:.0f} · column %{x:.0f}<br>"
                "%{customdata}<br>Relative height %{z:.3f}<extra></extra>"
            ),
        ), row=1, col=2)
        figure.update_layout(scene={
            "xaxis": {"title": "Patch column", "range": [1, side]},
            "yaxis": {"title": "Patch row", "range": [side, 1]},
            "zaxis": {"title": "Relative height", "range": [0, 1.04]},
            "camera": {"eye": {"x": 1.45, "y": 1.55, "z": 1.1}},
            "aspectmode": "manual", "aspectratio": {"x": 1, "y": 1, "z": 0.6},
            "uirevision": "saved-replay-camera",
        })

    figure.update_layout(
        height=388 if terrain else 360, uirevision="saved-case-replay",
        paper_bgcolor=background, plot_bgcolor=panel, font={"color": text},
        margin={"l": 48, "r": 12, "t": 45 if terrain else 14, "b": 76},
        legend={"orientation": "h", "y": -0.28, "x": 0},
    )
    return figure


PLAYER_SCRIPT = r"""
const chart = document.getElementById("{plot_id}");
const data = JSON.parse(document.getElementById("replay-data").textContent);
const image = document.getElementById("current-image");
const score = document.getElementById("current-score");
const position = document.getElementById("current-step");
const slider = document.getElementById("step-slider");
const play = document.getElementById("play");
const pause = document.getElementById("pause");
const message = document.getElementById("player-message");
const motion = window.matchMedia("(prefers-reduced-motion: reduce)");

const pictures = data.images.map((src) => {
    const picture = new Image();
    picture.src = src;
    return picture;
});
const operation = data.mode === "deletion" ? "removed" : "restored";
slider.max = data.steps.length - 1;

let shown = 0;
let requested = 0;
let drawing = false;
let playing = false;
let timer = null;

function updateText(index) {
    const step = data.steps[index];
    image.src = pictures[index].src;
    image.alt = `Exact model input with ${step.count} patches ${operation}`;
    score.textContent = `${(100 * step.probability).toFixed(2)}%`;
    position.textContent =
        `Step ${index + 1}/${data.steps.length} · ${step.count}/${data.total} patches ${operation} ` +
        `(${(100 * step.patch_fraction).toFixed(1)}%)`;
    slider.value = index;
    slider.setAttribute("aria-valuetext", position.textContent);
}

function stop() {
    playing = false;
    window.clearTimeout(timer);
    play.disabled = motion.matches;
    pause.disabled = true;
    message.textContent = motion.matches ? "Reduced motion is enabled. Use the step slider." : "";
}

async function showStep(index) {
    requested = Math.max(0, Math.min(data.steps.length - 1, index));
    if (drawing) return;
    drawing = true;
    try {
        while (requested !== shown) {
            const next = requested;
            const step = data.steps[next];
            const heights = data.heights.map((row, r) =>
                row.map((height, c) => step.original_visible[r][c] ? height : 0));
            const labels = step.original_visible.map((row) =>
                row.map((visible) => visible ? "Original patch" : "Filled patch"));

            await Plotly.restyle(chart, {
                x: [[step.protocol_percent]], y: [[step.probability]]
            }, [4]);
            await Plotly.restyle(chart, {z: [heights], customdata: [labels]}, [5]);
            shown = next;
            updateText(shown);
        }
    } catch (error) {
        stop();
        message.textContent = "The chart could not update. Use the 2D step viewer in Experiment Lab.";
    } finally {
        drawing = false;
    }
}

function schedule() {
    timer = window.setTimeout(async () => {
        if (!playing) return;
        if (shown >= data.steps.length - 1) {
            stop();
            return;
        }
        await showStep(shown + 1);
        if (playing && shown < data.steps.length - 1) {
            schedule();
        } else {
            stop();
        }
    }, 750);
}

play.addEventListener("click", async () => {
    if (playing || motion.matches) return;
    playing = true;
    play.disabled = true;
    pause.disabled = false;
    if (shown === data.steps.length - 1) await showStep(0);
    if (playing) schedule();
});
pause.addEventListener("click", stop);
slider.addEventListener("input", () => {
    stop();
    showStep(Number(slider.value));
});
motion.addEventListener("change", stop);
document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
});

updateText(0);
stop();
"""


def make_player(report, png_frames, *, light=False):
    images = [
        "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        for png in png_frames
    ]
    payload = {
        "mode": report["mode"],
        "total": report["grid_side"] ** 2,
        "heights": report["relative_saliency"],
        "steps": report["steps"],
        "images": images,
    }
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    figure = replay_figure(report, terrain=True, light=light)
    plot = pio.to_html(
        figure, include_plotlyjs=True, full_html=False, auto_play=False,
        post_script=PLAYER_SCRIPT,
        config={"displaylogo": False, "responsive": True, "scrollZoom": False},
    )
    background, panel, text = (
        ("#FFFFFF", "#F2F6F8", "#172A2A") if light else ("#0B1321", "#142137", "#EAF1FA")
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Visual Explanation Lab — Case Replay</title><style>'
        f"body{{margin:0;background:{background};color:{text};font:15px system-ui,sans-serif}}"
        f".controls{{display:flex;gap:8px;align-items:center;flex-wrap:wrap;"
        f"padding:10px;background:{panel};border-radius:8px}}"
        ".overview{display:flex;align-items:center;gap:18px;padding:8px 12px}"
        ".overview img{height:124px;width:124px;object-fit:contain;border-radius:7px}"
        "button{padding:6px 11px;border:1px solid #64748b;border-radius:5px;"
        "background:#145B55;color:#fff;font:inherit}"
        "button:disabled{opacity:.55}label{display:flex;align-items:center;gap:8px}"
        "#current-score{font-size:30px;font-weight:650}p{margin:6px 0}"
        "</style></head><body><main>"
        '<div class="controls"><button id="play" type="button">Play</button>'
        '<button id="pause" type="button" disabled>Pause</button>'
        '<label for="step-slider">Measured step'
        '<input id="step-slider" type="range" min="0" max="0" step="1" value="0"></label>'
        '<span id="player-message" role="status"></span></div>'
        '<div class="overview"><img id="current-image" alt="Exact model input">'
        '<div><p>Fixed-target probability</p><div id="current-score"></div>'
        '<p id="current-step"></p></div></div>'
        '<script id="replay-data" type="application/json">' + encoded + "</script>"
        + plot + "</main></body></html>"
    )

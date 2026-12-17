"""Compare aligned saliency grids and render linked 3D views."""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots


def scoring_grid(values, shape):
    grid = np.asarray(values, dtype=np.float64)
    if grid.shape == (shape[0] * shape[1],):
        grid = grid.reshape(shape)
    if grid.shape != shape or not np.isfinite(grid).all():
        raise ValueError("The explanation does not match the finite common scoring grid.")
    return grid


def relative_grid(grid):
    minimum = float(grid.min())
    maximum = float(grid.max())
    if minimum == maximum:
        return np.zeros_like(grid)
    return (grid - minimum) / (maximum - minimum)


def checked_order(order, total):
    indices = np.asarray(order)
    if (
        indices.shape != (total,)
        or indices.dtype.kind not in "iu"
        or not np.array_equal(np.sort(indices), np.arange(total))
    ):
        raise ValueError("The explanation has no complete stored patch order.")
    return indices


def agreement(left, right, left_order, right_order, top_count=20):
    if left.shape != right.shape or left.ndim != 2 or left.size < 2:
        raise ValueError("Agreement requires two aligned grids with at least two cells.")
    count = min(top_count, left.size)
    if np.ptp(left) == 0 or np.ptp(right) == 0:
        return {"spearman": None, "shared": None, "top_count": count}

    left_ranks = pd.Series(left.ravel()).rank(method="average").to_numpy()
    right_ranks = pd.Series(right.ravel()).rank(method="average").to_numpy()
    correlation = float(np.clip(np.corrcoef(left_ranks, right_ranks)[0, 1], -1, 1))
    first = checked_order(left_order, left.size)[:count]
    second = checked_order(right_order, right.size)[:count]
    shared = len(np.intersect1d(first, second))
    return {"spearman": correlation, "shared": shared, "top_count": count}


def terrain_figure(left, right, size, titles, colorscale, template):
    if left.shape != right.shape or left.ndim != 2 or min(left.shape) < 2:
        raise ValueError("The terrain viewer needs two matching two-dimensional grids.")

    rows, columns = left.shape
    width, height = size
    x = ((np.arange(columns) + 0.5) * width / columns).tolist()
    y = ((np.arange(rows) + 0.5) * height / rows).tolist()
    row_index, column_index = np.indices(left.shape)
    figure = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "surface"}, {"type": "surface"}]],
        horizontal_spacing=0.05,
        subplot_titles=tuple(escape(title) for title in titles),
    )

    for position, grid in enumerate((left, right), start=1):
        hover = np.stack((row_index + 1, column_index + 1, grid), axis=-1)
        figure.add_trace(go.Surface(
            x=x, y=y, z=relative_grid(grid).tolist(),
            customdata=hover.tolist(), cmin=0, cmax=1, colorscale=colorscale,
            showscale=position == 2,
            colorbar={"title": {"text": "Relative"}, "thickness": 12, "len": 0.57},
            hovertemplate=(
                "Row %{customdata[0]:.0f} · column %{customdata[1]:.0f}<br>"
                "Scoring value %{customdata[2]:.5g}<br>"
                "Relative height %{z:.3f}<extra></extra>"
            ),
        ), row=1, col=position)

    camera = {
        "eye": {"x": 1.55, "y": 1.65, "z": 1.15},
        "center": {"x": 0, "y": 0, "z": 0},
        "up": {"x": 0, "y": 0, "z": 1},
        "projection": {"type": "perspective"},
    }
    longest = max(width, height)
    figure.update_scenes(
        xaxis={"title": "Crop x (px)", "range": [0, width], "nticks": 4},
        yaxis={"title": "Crop y (px)", "range": [height, 0], "nticks": 4},
        zaxis={"title": "Relative", "range": [0, 1.05], "tickvals": [0, 0.5, 1]},
        aspectmode="manual",
        aspectratio={"x": width / longest, "y": height / longest, "z": 0.62},
        camera=camera, dragmode="orbit",
    )
    figure.update_layout(
        template=template, height=480, showlegend=False,
        margin={"l": 15, "r": 68, "t": 48, "b": 20},
    )
    return figure


CAMERA_SCRIPT = r"""
const graph = document.getElementById("{plot_id}");
const link = document.getElementById("camera-link");
const status = document.getElementById("camera-status");
const left = "scene";
const right = "scene2";
let updating = false;

function currentCamera(scene) {
    return JSON.parse(JSON.stringify(graph.layout[scene].camera || {}));
}

const defaultCamera = currentCamera(left);
const topCamera = {
    eye: {x: 0, y: 0, z: 2.45},
    center: {x: 0, y: 0, z: 0},
    up: {x: 0, y: 1, z: 0},
    projection: {type: "orthographic"}
};

async function updateCamera(changes) {
    if (updating) return;
    updating = true;
    try {
        await Plotly.relayout(graph, changes);
        status.textContent = "";
    } catch (error) {
        status.textContent = "Camera update failed. You can still inspect the aligned heatmaps.";
    } finally {
        updating = false;
    }
}

function changedCamera(event, scene) {
    const key = `${scene}.camera`;
    const value = event[key] ?? event[scene]?.camera;
    if (value && typeof value === "object") {
        return {...currentCamera(scene), ...value};
    }
    if (Object.keys(event).some((name) => name.startsWith(`${key}.`))) {
        return currentCamera(scene);
    }
    return null;
}

graph.on("plotly_relayout", (event) => {
    if (updating || !link.checked) return;
    const leftCamera = changedCamera(event, left);
    const rightCamera = changedCamera(event, right);
    if (Boolean(leftCamera) === Boolean(rightCamera)) return;
    const target = leftCamera ? right : left;
    const camera = leftCamera || rightCamera;
    if (JSON.stringify(camera) === JSON.stringify(currentCamera(target))) return;
    updateCamera({[`${target}.camera`]: camera});
});

link.addEventListener("change", () => {
    if (link.checked) updateCamera({"scene2.camera": currentCamera(left)});
});
document.getElementById("camera-reset").addEventListener("click", () =>
    updateCamera({"scene.camera": defaultCamera, "scene2.camera": defaultCamera}));
document.getElementById("camera-top").addEventListener("click", () =>
    updateCamera({"scene.camera": topCamera, "scene2.camera": topCamera}));
"""


def terrain_html(figure, *, projector=False):
    chart = pio.to_html(
        figure, full_html=False, include_plotlyjs=True, auto_play=False,
        post_script=CAMERA_SCRIPT,
        config={"displaylogo": False, "responsive": True, "scrollZoom": False},
    )
    background, panel, foreground = (
        ("#FFFFFF", "#EFF5F6", "#172A2A") if projector else ("#0B1321", "#142137", "#EAF1FA")
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Linked saliency terrains</title><style>'
        f"body{{margin:0;background:{background};color:{foreground};font:15px system-ui,sans-serif}}"
        f".tools{{background:{panel};display:flex;align-items:center;gap:10px;"
        "padding:10px;flex-wrap:wrap;border-radius:8px}"
        "button{padding:6px 10px;border:1px solid #729196;border-radius:5px;"
        "background:#145B55;color:#fff;font:inherit}"
        "</style></head><body>"
        '<div class="tools"><label><input id="camera-link" type="checkbox" checked> Link cameras</label>'
        '<button type="button" id="camera-top">Top view</button>'
        '<button type="button" id="camera-reset">Reset view</button>'
        '<span id="camera-status" role="status"></span></div>'
        + chart + "</body></html>"
    )

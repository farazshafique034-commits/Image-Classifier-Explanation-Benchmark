"""Render an existing explanation map in the coordinate system of its model crop."""

import numpy as np
from PIL import Image
import plotly.graph_objects as go
import plotly.io as pio


MODES = ("Surface", "Wireframe", "Patch towers")
CAMERAS = ("Perspective", "Top down")
CHART_HEIGHT = 430
FLOOR_Z = -0.055
SELECTION_COLOR = "#22D3EE"

CUBE_FACES = np.array([
    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
    [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
], dtype=np.int32)


def _image_floor(crop):
    """Build a lightweight RGB reference plane from the model crop."""
    size = 32
    width, height = crop.size
    pixels = np.asarray(crop.convert("RGB").resize((size, size), Image.Resampling.BOX))
    x, y = np.meshgrid(
        np.linspace(0, width, size + 1),
        np.linspace(0, height, size + 1),
    )
    vertex_grid = np.arange((size + 1) ** 2).reshape(size + 1, size + 1)
    a = vertex_grid[:-1, :-1].ravel()
    b = vertex_grid[:-1, 1:].ravel()
    c = vertex_grid[1:, 1:].ravel()
    d = vertex_grid[1:, :-1].ravel()
    faces = np.concatenate(
        (np.column_stack((a, b, c)), np.column_stack((a, c, d))), axis=0,
    )
    colors = [f"rgb({red},{green},{blue})" for red, green, blue in pixels.reshape(-1, 3)]
    return go.Mesh3d(
        x=x.ravel(), y=y.ravel(), z=np.full(x.size, FLOOR_Z),
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        facecolor=colors * 2,
        flatshading=True,
        lighting={"ambient": 1, "diffuse": 0, "specular": 0, "fresnel": 0},
        hoverinfo="skip", name="Model crop",
    )


def _wireframe(x_grid, y_grid, heights, color):
    lines = [[], [], []]
    for grids in ((x_grid, y_grid, heights), (x_grid.T, y_grid.T, heights.T)):
        for row in range(grids[0].shape[0]):
            for axis, grid in zip(lines, grids):
                axis.extend(grid[row].tolist())
                axis.append(None)
    return go.Scatter3d(
        x=lines[0], y=lines[1], z=lines[2],
        mode="lines", line={"color": color, "width": 3},
        hoverinfo="skip", name="Wireframe",
    )


def _towers(x, y, heights, cell_width, cell_height, colorscale):
    rows, columns = np.nonzero(heights > 0)
    if not rows.size:
        return None

    tops = heights[rows, columns]
    x_offsets = np.array([-1, 1, 1, -1, -1, 1, 1, -1]) * cell_width * 0.37
    y_offsets = np.array([-1, -1, 1, 1, -1, -1, 1, 1]) * cell_height * 0.37
    z_offsets = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    offsets = (8 * np.arange(tops.size, dtype=np.int32))[:, None, None]
    faces = (CUBE_FACES + offsets).reshape(-1, 3)

    return go.Mesh3d(
        x=(x[columns, None] + x_offsets).ravel(),
        y=(y[rows, None] + y_offsets).ravel(),
        z=(tops[:, None] * z_offsets).ravel(),
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        intensity=np.repeat(tops, 8), intensitymode="vertex",
        colorscale=colorscale, cmin=0, cmax=1, showscale=False,
        flatshading=True,
        lighting={"ambient": 0.72, "diffuse": 0.65, "specular": 0.12},
        hoverinfo="skip", name="Patch towers",
    )


def _ranks(values, order):
    flat = values.ravel()
    if order is None:
        order = np.argsort(-flat, kind="stable")
    else:
        order = np.asarray(order)
        if order.ndim != 1 or order.dtype.kind not in "iu":
            raise ValueError("A scoring order must be a one-dimensional array of integers.")
        if not np.array_equal(np.sort(order), np.arange(flat.size)):
            raise ValueError("The scoring order must contain each grid cell once.")

    ranks = np.empty(flat.size, dtype=np.int32)
    ranks[order] = np.arange(1, flat.size + 1)
    return ranks


def make_relief(
    crop, values, scoring_shape, selected, *,
    mode="Surface", camera="Perspective", colorscale="Magma", gain=1.0,
    show_image=True, revision="relief", order=None, template=None,
    wire_color="#8196AE",
):
    """Plot sample centers and outline the exact selected scoring cell."""
    if not isinstance(crop, Image.Image):
        crop = Image.fromarray(np.asarray(crop))
    width, height = crop.size
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("The relief needs a nonempty, finite 2D map.")
    if mode not in MODES or camera not in CAMERAS or not 0.5 <= gain <= 1.8:
        raise ValueError("Select a supported relief mode, camera, and height.")
    score_rows, score_columns = scoring_shape
    row, column = selected
    if not 1 <= row <= score_rows or not 1 <= column <= score_columns:
        raise ValueError("The selected patch is outside the scoring grid.")

    rows, columns = values.shape
    low, high = float(values.min()), float(values.max())
    flat = high == low
    heights = np.zeros_like(values) if flat else (values - low) / (high - low)
    ranks = _ranks(values, order)

    dx, dy = width / columns, height / rows
    x = (np.arange(columns) + 0.5) * dx
    y = (np.arange(rows) + 0.5) * dy
    x_grid, y_grid = np.meshgrid(x, y)
    row_ids, column_ids = np.indices(values.shape)
    hover = np.column_stack((
        row_ids.ravel() + 1, column_ids.ravel() + 1, values.ravel(), ranks,
    ))
    rank_text = "All cells tied" if flat else "Rank %{customdata[3]:.0f}"
    hover_template = (
        "Row %{customdata[0]:.0f} · column %{customdata[1]:.0f}"
        "<br>Map value %{customdata[2]:.5g}"
        "<br>Relative height %{z:.3f}<br>" + rank_text + "<extra></extra>"
    )

    figure = go.Figure()
    if show_image:
        figure.add_trace(_image_floor(crop))

    if mode == "Surface":
        figure.add_trace(go.Surface(
            x=x, y=y, z=heights, colorscale=colorscale, cmin=0, cmax=1,
            showscale=False, opacity=0.89, hoverinfo="skip", name="Surface",
        ))
    elif mode == "Wireframe":
        figure.add_trace(_wireframe(x_grid, y_grid, heights, wire_color))
    else:
        towers = _towers(x, y, heights, dx, dy, colorscale)
        if towers is not None:
            figure.add_trace(towers)

    figure.add_trace(go.Scatter3d(
        x=x_grid.ravel(), y=y_grid.ravel(), z=heights.ravel(),
        customdata=hover, hovertemplate=hover_template, mode="markers",
        marker={
            "size": 3, "color": heights.ravel(), "colorscale": colorscale,
            "cmin": 0, "cmax": 1, "showscale": True,
            "colorbar": {
                "title": {"text": "Relative saliency", "side": "top"},
                "orientation": "h", "thickness": 10, "len": 0.65,
                "x": 0.5, "xanchor": "center", "y": 0.01, "yanchor": "bottom",
                "tickvals": [0, 0.5, 1],
            },
        },
        name="Grid samples",
    ))

    left = (column - 1) * width / score_columns
    right = column * width / score_columns
    top = (row - 1) * height / score_rows
    bottom = row * height / score_rows
    figure.add_trace(go.Scatter3d(
        x=[left, right, right, left, left],
        y=[top, top, bottom, bottom, top],
        z=[FLOOR_Z + 0.012] * 5,
        mode="lines", line={"color": SELECTION_COLOR, "width": 7},
        hoverinfo="skip", name="Selected scoring patch",
    ))

    # Locate the display cell containing the center of the selected scoring patch.
    display_row = ((2 * row - 1) * rows) // (2 * score_rows)
    display_column = ((2 * column - 1) * columns) // (2 * score_columns)
    hover_index = display_row * columns + display_column
    figure.add_trace(go.Scatter3d(
        x=[x[display_column]], y=[y[display_row]],
        z=[heights[display_row, display_column]],
        customdata=[hover[hover_index].tolist()], hovertemplate=hover_template,
        mode="markers", marker={
            "size": 7, "color": SELECTION_COLOR, "line": {"width": 1, "color": "#172A2A"},
        },
        name="Selected display cell",
    ))

    if camera == "Top down":
        camera_options = {
            "eye": {"x": 0, "y": 0, "z": 2.6}, "up": {"x": 0, "y": 1, "z": 0},
            "projection": {"type": "orthographic"},
        }
    else:
        camera_options = {
            "eye": {"x": 1.45, "y": 1.65, "z": 1.14}, "up": {"x": 0, "y": 0, "z": 1},
            "projection": {"type": "perspective"},
        }

    span = max(width, height)
    figure.update_layout(
        template=template, height=CHART_HEIGHT, showlegend=False, uirevision=revision,
        margin={"l": 0, "r": 0, "t": 4, "b": 4},
        scene={
            "domain": {"x": [0, 1], "y": [0.15, 1]},
            "xaxis": {"title": "Crop x (px)", "range": [0, width], "nticks": 4},
            "yaxis": {"title": "Crop y (px)", "range": [height, 0], "nticks": 4},
            "zaxis": {"title": "Saliency", "range": [-0.065, 1.05], "tickvals": [0, 0.5, 1]},
            "aspectmode": "manual",
            "aspectratio": {"x": width / span, "y": height / span, "z": 0.52 * gain},
            "camera": camera_options, "dragmode": "orbit", "uirevision": revision,
        },
    )
    return figure


ORBIT_SCRIPT = r"""
const plot = document.getElementById("{plot_id}");
const play = document.getElementById("play-orbit");
const pause = document.getElementById("pause-orbit");
const status = document.getElementById("orbit-status");
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
let generation = 0;
let frame = 0;

function stopRotation() {
    generation += 1;
    window.cancelAnimationFrame(frame);
    play.disabled = reduced.matches;
    pause.disabled = true;
    status.textContent = reduced.matches ? "Reduced motion is enabled" : "Paused";
}

play.addEventListener("click", () => {
    if (reduced.matches) return;

    const eye = plot.layout.scene.camera.eye;
    const radius = Math.max(0.7, Math.hypot(eye.x, eye.y));
    const angle = Math.atan2(eye.y, eye.x);
    const started = window.performance.now();
    let lastUpdate = 0;
    const activeGeneration = ++generation;

    play.disabled = true;
    pause.disabled = false;
    status.textContent = "Rotating";

    async function advance(now) {
        if (activeGeneration !== generation) return;
        if (now - lastUpdate >= 45) {
            lastUpdate = now;
            const a = angle + (now - started) * 2 * Math.PI / 16000;
            try {
                await Plotly.relayout(plot, {
                    "scene.camera.eye": {
                        x: radius * Math.cos(a),
                        y: radius * Math.sin(a),
                        z: eye.z
                    }
                });
            } catch (error) {
                stopRotation();
                status.textContent = "Use drag to rotate";
                return;
            }
        }
        if (activeGeneration === generation) {
            frame = window.requestAnimationFrame(advance);
        }
    }

    frame = window.requestAnimationFrame(advance);
});

pause.addEventListener("click", stopRotation);
plot.addEventListener("pointerdown", stopRotation);
document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopRotation();
});
reduced.addEventListener("change", stopRotation);
stopRotation();
"""


def orbit_html(figure):
    """Embed trusted chart data and local playback controls."""
    chart = pio.to_html(
        figure, full_html=False, include_plotlyjs=True, auto_play=False,
        post_script=ORBIT_SCRIPT,
        config={"displaylogo": False, "responsive": True, "scrollZoom": False},
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<style>"
        "body{margin:0;font:14px system-ui,sans-serif}"
        ".controls{display:flex;align-items:center;gap:8px;padding:8px;"
        "background:#101B2D;color:#EAF3F4;border-radius:8px}"
        "button{border:1px solid #578581;border-radius:5px;background:#1F5655;"
        "color:#fff;font:inherit;padding:5px 9px}"
        "button:disabled{opacity:.50}"
        "</style></head><body>"
        '<div class="controls" aria-label="Camera rotation">'
        '<button id="play-orbit" type="button">Play rotation</button>'
        '<button id="pause-orbit" type="button" disabled>Pause</button>'
        '<span id="orbit-status" aria-live="polite"></span></div>'
        + chart + "</body></html>"
    )

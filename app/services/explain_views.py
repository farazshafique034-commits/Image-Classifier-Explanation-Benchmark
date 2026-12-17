"""Render the same crop and patch coordinates in 2D and 3D."""

import base64
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import plotly.graph_objects as go


def png_bytes(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def colored_maps(crop, display_map, colorscale, opacity):
    display = np.clip(np.asarray(display_map, dtype=np.float32), 0.0, 1.0)
    if display.shape != (crop.height, crop.width):
        raise ValueError("The heatmap and visible model crop must have identical dimensions.")

    rgba = plt.get_cmap(colorscale.lower())(display, bytes=True).copy()
    standalone = Image.fromarray(rgba[..., :3])
    rgba[..., 3] = np.rint(255 * display).astype(np.uint8)
    transparent = Image.fromarray(rgba.copy())
    rgba[..., 3] = np.rint(rgba[..., 3] * opacity).astype(np.uint8)
    overlay = Image.alpha_composite(crop.convert("RGBA"), Image.fromarray(rgba)).convert("RGB")
    return standalone, transparent, overlay


def _display_range(values):
    values = np.asarray(values, dtype=np.float32)
    span = float(np.ptp(values))
    return (values - values.min()) / span if span else np.zeros_like(values)


def patch_picker(crop, scores, selected):
    side = scores.shape[0]
    row, column = np.indices(scores.shape)
    scale = side / crop.width
    source = "data:image/png;base64," + base64.b64encode(png_bytes(crop)).decode("ascii")

    figure = go.Figure(go.Image(
        source=source, x0=scale / 2, y0=scale / 2, dx=scale, dy=scale,
        hoverinfo="skip",
    ))
    figure.add_trace(go.Scatter(
        x=column.ravel() + 0.5, y=row.ravel() + 0.5, mode="markers",
        customdata=np.column_stack((row.ravel() + 1, column.ravel() + 1, scores.ravel())),
        marker={"size": 23, "symbol": "square", "color": "rgba(255,255,255,0.06)"},
        selected={"marker": {"opacity": 0.3}},
        unselected={"marker": {"opacity": 0.2}},
        hovertemplate="Row %{customdata[0]}, column %{customdata[1]}<br>"
                      "Patch score %{customdata[2]:.4g}<extra></extra>",
    ))
    selected_row, selected_column = selected
    figure.add_shape(
        type="rect", x0=selected_column - 1, x1=selected_column,
        y0=selected_row - 1, y1=selected_row,
        line={"color": "#22E3CE", "width": 3},
    )
    figure.update_xaxes(range=[0, side], visible=False, constrain="domain")
    figure.update_yaxes(range=[side, 0], visible=False, scaleanchor="x")
    figure.update_layout(
        height=410, margin={"l": 0, "r": 0, "t": 5, "b": 5},
        showlegend=False, clickmode="event+select", dragmode=False,
    )
    return figure


def _photo_floor(crop, side):
    """Create a flat image plane using a color for each triangle."""
    tiles = 36
    photo = np.asarray(crop.resize((tiles, tiles), Image.Resampling.BILINEAR))
    x, y = np.meshgrid(np.linspace(0, side, tiles + 1), np.linspace(0, side, tiles + 1))
    rows, columns = np.indices((tiles, tiles))
    upper_left = (rows * (tiles + 1) + columns).ravel()
    lower_left = upper_left + tiles + 1
    rgb = [f"rgb({r},{g},{b})" for r, g, b in photo.reshape(-1, 3)]
    return go.Mesh3d(
        x=x.ravel(), y=y.ravel(), z=np.full(x.size, -0.045),
        i=np.concatenate((upper_left, upper_left + 1)),
        j=np.concatenate((upper_left + 1, lower_left + 1)),
        k=np.concatenate((lower_left, lower_left)),
        facecolor=rgb + rgb, flatshading=True, hoverinfo="skip",
        lighting={"ambient": 1.0, "diffuse": 0.0, "specular": 0.0},
        showscale=False, showlegend=False,
    )


def saliency_surface(crop, scores, selected, colorscale, camera_view, view_key):
    side = scores.shape[0]
    heights = _display_range(scores)
    centers = np.arange(side) + 0.5
    rows, columns = np.indices(scores.shape)
    figure = go.Figure(_photo_floor(crop, side))
    figure.add_trace(go.Surface(
        x=centers, y=centers, z=heights, colorscale=colorscale,
        opacity=0.76, cmin=0, cmax=1,
        colorbar={"title": "Relative score", "len": 0.68},
        customdata=np.stack((rows + 1, columns + 1, scores), axis=-1),
        hovertemplate="Row %{customdata[0]:.0f}, column %{customdata[1]:.0f}<br>"
                      "Patch score %{customdata[2]:.4g}<br>"
                      "Relative height %{z:.2f}<extra></extra>",
    ))
    row, column = selected
    figure.add_trace(go.Scatter3d(
        x=[column - 0.5], y=[row - 0.5], z=[float(heights[row - 1, column - 1]) + 0.025],
        mode="markers", marker={"size": 6, "color": "#22E3CE", "line": {"color": "#123334", "width": 2}},
        name="Selected patch", hoverinfo="name", showlegend=False,
    ))

    eye = {"x": 1.55, "y": -1.8, "z": 1.45}
    up = {"x": 0, "y": 0, "z": 1}
    if camera_view == "Top down":
        eye = {"x": 0, "y": 0, "z": 2.45}
        up = {"x": 0, "y": -1, "z": 0}

    figure.update_layout(
        height=470, margin={"l": 0, "r": 0, "t": 5, "b": 0},
        uirevision=f"{view_key}:{camera_view}",
        scene={
            "xaxis": {"title": "Patch column", "range": [0, side]},
            "yaxis": {"title": "Patch row", "range": [side, 0]},
            "zaxis": {"title": "Relative saliency", "range": [-0.06, 1.1]},
            "aspectmode": "manual",
            "aspectratio": {"x": 1, "y": 1, "z": 0.48},
            "camera": {"eye": eye, "up": up},
        },
    )
    return figure

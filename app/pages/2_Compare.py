"""Compare methods or targets on one fixed classifier input."""

import csv
from hashlib import sha256
import logging

import numpy as np
import pandas as pd
from PIL import ImageOps
import plotly.graph_objects as go
import streamlit as st

from ai375.config import ROOT, load_config, stable_hash
from ai375.device import available_devices
from app.services import design_system as design
from app.services.compare_terrain import (
    agreement, relative_grid, scoring_grid, terrain_figure, terrain_html,
)
from app.services.explain_views import colored_maps
from app.services.models import METHODS, explain_case, imagenet_labels, session_case
from app.services.results import METHOD_NAMES, MODEL_NAMES
from app.services.target_selection import (
    AUTO, choose_target, published_explanation, ranked_classes,
    selection_namespace, show_inherited_scope, upload_context,
)


LOGGER = logging.getLogger(__name__)
DEVICE_NAMES = {"auto": "Automatic", "cpu": "CPU", "mps": "Apple GPU · MPS", "cuda": "CUDA"}
CACHE_KEY = "ai375_compare_case"
PLOT_CONFIG = {"displaylogo": False, "scrollZoom": False}


def read_pilot(config):
    path = ROOT / config["data"]["manifest_dir"] / "pilot.csv"
    with path.open(encoding="utf-8", newline="") as source:
        samples = {row["image_id"]: row for row in csv.DictReader(source)}
    if not samples:
        raise ValueError("The pilot manifest is empty.")
    ids = list(samples)
    default = next((i for i, key in enumerate(ids) if samples[key]["label"].lower() == "golf ball"), 0)
    selected = st.selectbox(
        "Pilot image", ids, index=default, format_func=lambda key: samples[key]["label"],
    )
    return (ROOT / samples[selected]["relative_path"]).read_bytes()


def choose_case(config):
    handoff = published_explanation(st.session_state)
    sources = (["Last image from Explain"] if handoff else []) + ["Pilot sample", "Upload"]
    source = st.radio("Image source", sources, horizontal=True)

    if source == "Last image from Explain":
        active, case = handoff
        model, checkpoint = active["model"], active["checkpoint"]
        show_inherited_scope(st, active)
        target_default = None if active.get("target_mode") == AUTO else int(active["target_index"])
        request = ("explain", case["key"], case["device"], checkpoint, target_default)
        cache = st.session_state.get(CACHE_KEY)
        if not cache or cache["request"] != request:
            cache = {"request": request, "case": dict(case, maps=dict(case["maps"])), "maps": {}}
            st.session_state[CACHE_KEY] = cache
        return cache, model, checkpoint, target_default

    left, right = st.columns(2)
    model = left.selectbox("Classifier", tuple(METHODS), format_func=MODEL_NAMES.__getitem__)
    devices = ["auto", *[name for name, enabled in available_devices().items() if enabled]]
    requested = right.selectbox("Device", devices, format_func=DEVICE_NAMES.__getitem__)
    checkpoint = config["models"][model]["checkpoint"]
    if source == "Pilot sample":
        contents = read_pilot(config)
    else:
        upload = st.file_uploader("JPEG, PNG, or WebP", type=["jpg", "jpeg", "png", "webp"])
        if upload is None:
            selection_namespace(st.session_state, "compare_target", None)
            selection_namespace(st.session_state, "compare_input", None)
            st.info("Choose an image to compare its explanations.")
            st.stop()
        contents = upload.getvalue()

    request = (source, sha256(contents).hexdigest(), model, checkpoint, requested)
    input_key = selection_namespace(st.session_state, "compare_input", request)
    _, can_continue = upload_context(st, input_key, source_kind=source)
    if not can_continue:
        st.stop()
    cache = st.session_state.get(CACHE_KEY)
    if not cache or cache["request"] != request:
        with st.spinner("Preparing the image and classifier…"):
            case = session_case(contents, model, checkpoint, requested)
        cache = {"request": request, "case": case, "maps": {}}
        st.session_state[CACHE_KEY] = cache
    return cache, model, checkpoint, None


def matched_maps(cache, requests, patch_size):
    """Keep both explanations on the backend recorded by the current case."""
    case = cache["case"]
    for _ in range(2):
        starting_device = case["device"]
        keys = [(starting_device, patch_size, target, method) for target, method in requests]
        outputs = []
        for key, (target, method) in zip(keys, requests, strict=True):
            prepared = cache["maps"].get(key)
            if prepared is None:
                prepared = explain_case(case, target, method, patch_size)
                if case["device"] != starting_device:
                    cache["maps"].clear()
                    break
                cache["maps"][key] = prepared
            outputs.append(prepared)
        if len(outputs) == len(requests):
            if len(cache["maps"]) > 8:
                cache["maps"] = dict(zip(keys, outputs, strict=True))
            return outputs
    raise RuntimeError("The backend changed while preparing the comparison. Choose CPU and retry.")


def choose_targets(cache, model, labels, imported, key):
    methods = METHODS[model]
    probabilities = cache["case"]["probabilities"]
    mode = st.radio("Compare", ("Methods", "Targets"), horizontal=True, key=f"compare_mode_{key}")
    if mode == "Methods":
        target = choose_target(st, labels, probabilities, f"{key}_fixed", imported=imported)
        left, right = st.columns(2)
        first = left.selectbox(
            "Left method", methods, format_func=METHOD_NAMES.__getitem__,
            key=f"compare_left_method_{key}",
        )
        options = tuple(method for method in methods if method != first)
        if not options:
            st.info("This classifier has one available method. Choose Targets to compare classes.")
            st.stop()
        second = right.selectbox(
            "Right method", options, format_func=METHOD_NAMES.__getitem__,
            key=f"compare_right_method_{key}_{first}",
        )
        return (target.index, first), (target.index, second)

    method = st.selectbox(
        "Fixed method", methods, format_func=METHOD_NAMES.__getitem__,
        key=f"compare_fixed_method_{key}",
    )
    left, right = st.columns(2)
    first = choose_target(left, labels, probabilities, f"{key}_left", title="Left target", imported=imported)
    second = choose_target(
        right, labels, probabilities, f"{key}_right_{first.index}", title="Right target",
        excluded=(first.index,),
    )
    return (first.index, method), (second.index, method)


def gauge(value, title, interval, ticks, suffix=""):
    figure = go.Figure(go.Indicator(
        mode="number+gauge", value=value,
        title={"text": title}, number={"suffix": suffix, "valueformat": ".2f" if not suffix else ".0f"},
        gauge={
            "axis": {"range": interval, "tickvals": ticks},
            "bar": {"color": "#248D82"},
            "bgcolor": "rgba(128,145,170,0.16)",
        },
    ))
    figure.update_layout(
        template=design.plotly_template(), height=185,
        margin={"l": 25, "r": 25, "t": 28, "b": 10},
    )
    return figure


def show_agreement(left_grid, right_grid, prepared):
    metrics = agreement(
        left_grid, right_grid, prepared[0]["ranked_patch_indices"], prepared[1]["ranked_patch_indices"],
    )
    st.subheader("Agreement on the scoring grid")
    if metrics["spearman"] is None:
        st.info("At least one map is flat. Rank agreement and top-patch overlap are undefined.")
        return
    count, shared = metrics["top_count"], metrics["shared"]
    left, right = st.columns(2)
    left.plotly_chart(
        gauge(metrics["spearman"], "Spearman rank correlation", [-1, 1], [-1, 0, 1]),
        width="stretch", theme=None, config=PLOT_CONFIG,
        alt="Spearman rank correlation for the two aligned saliency maps",
    )
    right.plotly_chart(
        gauge(100 * shared / count, f"Top-{count} overlap", [0, 100], [0, 50, 100], "%"),
        width="stretch", theme=None, config=PLOT_CONFIG,
        alt="Percentage of high-ranked scoring patches shared by both maps",
    )
    st.caption(
        f"{shared} of {count} highest-ranked patches are shared. "
        "Spearman uses average ranks for ties. Top-patch overlap follows the stored patch order."
    )


@st.cache_data(show_spinner=False, max_entries=4)
def linked_terrain_document(left, right, size, titles, colorscale, projector):
    figure = terrain_figure(left, right, size, titles, colorscale, design.plotly_template())
    return terrain_html(figure, projector=projector)


def show_maps(crop, prepared, grids, titles, key):
    color_col, view_col = st.columns(2)
    colorscale = color_col.selectbox(
        "Colormap", ("Magma", "Viridis", "Inferno", "Cividis"), key=f"compare_color_{key}",
    )
    views = ["Aligned heatmaps"]
    if not design.is_safe_mode() and hasattr(st, "iframe"):
        views.append("Linked 3D terrains")
    view = view_col.radio("View", views, horizontal=True, key=f"compare_view_{key}")

    if view == "Linked 3D terrains":
        st.iframe(
            linked_terrain_document(
                grids[0], grids[1], crop.size, titles, colorscale, design.is_projector(),
            ),
            height=560, alt="Two saliency terrains with linked camera controls",
        )
        st.caption(
            "Drag either terrain and release to align both views. "
            "Height shows relative saliency within each map. The x and y axes locate it on the crop."
        )
    else:
        opacity_col, gray_col = st.columns(2)
        opacity = opacity_col.slider("Overlay opacity", 0.0, 1.0, 0.65, 0.05)
        gray = gray_col.checkbox("Grayscale preview")
        panels = st.columns([0.72, 1, 1])
        panels[0].image(ImageOps.grayscale(crop) if gray else crop, caption="Exact model crop")
        for panel, item, title in zip(panels[1:], prepared, titles, strict=True):
            _, _, overlay = colored_maps(crop, item["display_map"], colorscale, opacity)
            panel.image(ImageOps.grayscale(overlay) if gray else overlay, caption=title)

    with st.expander("Inspect the difference grid"):
        difference = np.abs(relative_grid(grids[0]) - relative_grid(grids[1]))
        rows, columns = difference.shape
        figure = go.Figure(go.Heatmap(
            z=difference, x=list(range(1, columns + 1)), y=list(range(1, rows + 1)),
            colorscale="Viridis", zmin=0, zmax=1,
            hovertemplate="Row %{y} · column %{x}<br>Relative difference %{z:.3f}<extra></extra>",
        ))
        figure.update_xaxes(title_text="Patch column", constrain="domain")
        figure.update_yaxes(title_text="Patch row", autorange="reversed", scaleanchor="x")
        figure.update_layout(
            template=design.plotly_template(), height=350,
            margin={"l": 45, "r": 18, "t": 12, "b": 45},
        )
        st.plotly_chart(figure, width="stretch", theme=None, config=PLOT_CONFIG)
        st.caption("Absolute difference between the two within-map normalized scoring grids.")


def main():
    st.set_page_config(page_title='Compare | Image Classifier Explanation Benchmark (ICEB)', layout="wide")
    st.title("Compare explanations")
    config = load_config()
    try:
        cache, model, checkpoint, default_target = choose_case(config)
        labels = imagenet_labels()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        LOGGER.exception("Compare input preparation failed")
        st.error(f"Could not prepare this comparison. {error}")
        return

    case = cache["case"]
    key = stable_hash({"image": case["image_hash"], "model": model, "checkpoint": checkpoint})[:16]
    backend = case["device"]
    target_key = selection_namespace(st.session_state, "compare_target", (cache["request"], backend))
    requests = choose_targets(cache, model, labels, default_target, target_key)
    patch_size = config["evaluation"]["patch_size"]

    try:
        with st.spinner("Preparing the aligned explanations…"):
            prepared = matched_maps(cache, requests, patch_size)
            crop = case["crop"]
            shape = (crop.height // patch_size, crop.width // patch_size)
            grids = tuple(scoring_grid(item["patch_scores"], shape) for item in prepared)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        LOGGER.exception("Compare explanation preparation failed")
        st.error(f"Could not prepare both explanations. {error}")
        return

    if case["device"] != backend:
        st.rerun()
    if case.get("fallback_message"):
        st.warning(case["fallback_message"])
    if model == "deit_small":
        titles = tuple(METHOD_NAMES[method] for _, method in requests)
        st.caption("Raw attention and rollout are class-independent for a fixed image and network.")
    else:
        titles = tuple(f"{METHOD_NAMES[method]} · {labels[target]}" for target, method in requests)
    st.caption(f"{MODEL_NAMES[model]} · {checkpoint} · {case['device'].upper()} · {shape[0]} × {shape[1]} scoring grid")
    scores = case["probabilities"]
    top = ranked_classes(scores)[0]
    st.caption(f"Top ImageNet prediction: {labels[top]} ({scores[top]:.2%} model score)")
    st.caption(" · ".join(
        f"Selected target: {labels[target]} ({scores[target]:.2%} model score)"
        for target in dict.fromkeys(target for target, _ in requests)
    ))

    show_maps(crop, prepared, grids, titles, key)
    try:
        show_agreement(grids[0], grids[1], prepared)
    except ValueError as error:
        st.warning(f"Could not read the saved patch ranks. {error}")

    row, column = np.indices(shape)
    difference = np.abs(relative_grid(grids[0]) - relative_grid(grids[1]))
    case_table = pd.DataFrame({
        "image_sha256": case["image_hash"], "model": model, "checkpoint": checkpoint,
        "device": case["device"], "patch_row": row.ravel() + 1, "patch_column": column.ravel() + 1,
        "left_target": requests[0][0], "left_method": requests[0][1], "left_score": grids[0].ravel(),
        "right_target": requests[1][0], "right_method": requests[1][1], "right_score": grids[1].ravel(),
        "absolute_relative_difference": difference.ravel(),
    })
    st.download_button(
        "Download compared patch values", case_table.to_csv(index=False),
        f"{case['image_hash'][:8]}_{model}_comparison.csv", "text/csv",
    )


if __name__ == "__main__":
    main()

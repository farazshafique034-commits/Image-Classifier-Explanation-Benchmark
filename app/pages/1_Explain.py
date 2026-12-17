"""Explain an image and send selected scoring patches to Experiment Lab."""

import csv
from hashlib import sha256
import logging

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import plotly.graph_objects as go
import streamlit as st

from ai375.config import ROOT, load_config
from ai375.device import available_devices
from app.services import design_system as design
from app.services.explain_views import colored_maps, patch_picker, png_bytes
from app.services.models import METHODS, explain_case, imagenet_labels, session_case
from app.services.patch_handoff import (
    APPLIED_PAIR_KEY, PENDING_PAIR_KEY, case_context, make_handoff, patch_position,
)
from app.services.relief_picker import show_relief_picker
from app.services.results import METHOD_NAMES, MODEL_NAMES
from app.services.saliency_relief import CAMERAS, CHART_HEIGHT, MODES, make_relief, orbit_html
from app.services.target_selection import (
    choose_target, discard_explanation, publish_explanation, ranked_classes,
    selection_namespace, upload_context,
)


LOGGER = logging.getLogger(__name__)
DEVICE_NAMES = {"auto": "Automatic", "cpu": "CPU", "mps": "Apple GPU · MPS", "cuda": "CUDA"}
COLOR_SCALES = ("Magma", "Viridis", "Inferno", "Cividis")
LAB_PAGE = ROOT / "app" / "pages" / "3_Experiment_Lab.py"


def read_image(config):
    source = st.radio("Image source", ("Pilot sample", "Upload"), horizontal=True)
    if source == "Upload":
        upload = st.file_uploader("JPEG, PNG, or WebP", type=["jpg", "jpeg", "png", "webp"])
        if upload is None:
            discard_explanation(st.session_state)
            selection_namespace(st.session_state, "explain_input", None)
            st.info("Choose an image to explain.")
            st.stop()
        return source, upload.getvalue()

    manifest_path = ROOT / config["data"]["manifest_dir"] / "pilot.csv"
    try:
        with manifest_path.open(encoding="utf-8", newline="") as manifest:
            samples = {row["image_id"]: row for row in csv.DictReader(manifest)}
    except (OSError, KeyError, csv.Error) as error:
        discard_explanation(st.session_state)
        st.error(f"Could not read the pilot manifest. {error}")
        st.stop()
    if not samples:
        discard_explanation(st.session_state)
        st.error("The pilot manifest has no images.")
        st.stop()

    sample_ids = list(samples)
    default_sample = next(
        (index for index, image_id in enumerate(sample_ids)
         if samples[image_id]["label"].lower() == "golf ball"),
        0,
    )
    selected_sample = st.selectbox(
        "Sample image", sample_ids, index=default_sample,
        format_func=lambda image_id: samples[image_id]["label"],
    )
    try:
        return source, (ROOT / samples[selected_sample]["relative_path"]).read_bytes()
    except (OSError, KeyError) as error:
        discard_explanation(st.session_state)
        st.error(f"Could not open this pilot sample. {error}")
        st.stop()


def get_case(state, contents, model_name, checkpoint, requested):
    request_key = (sha256(contents).hexdigest(), model_name, checkpoint, requested)
    cached = state.get("_vel_explain_case")
    if cached is None or cached[0] != request_key:
        case = session_case(contents, model_name, checkpoint, requested)
        state["_vel_explain_case"] = (request_key, case)
        return case
    return cached[1]


def get_explanation(state, case, target, method, patch_size):
    active = state.get("active_explanation") or {}
    if (
        active.get("case_key") == case["key"]
        and active.get("device") == case["device"]
        and active.get("target_index") == target
        and active.get("method") == method
        and active.get("patch_size") == patch_size
        and "prepared" in active
    ):
        return active["prepared"]
    return explain_case(case, target, method, patch_size)


def grayscale_preview(image):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    preview = ImageOps.grayscale(image).convert("RGB")
    if "A" in image.getbands():
        preview.putalpha(image.getchannel("A"))
    return preview


def marked_crop(crop, side, selected):
    if not isinstance(crop, Image.Image):
        crop = Image.fromarray(np.asarray(crop))
    marked = crop.convert("RGB").copy()
    width, height = marked.size
    row, column = selected
    left = (column - 1) * width // side
    right = column * width // side - 1
    top = (row - 1) * height // side
    bottom = row * height // side - 1
    ImageDraw.Draw(marked).rectangle(
        (left, top, right, bottom), outline="#22D3EE", width=max(1, min(width, height) // 90),
    )
    return marked


def _set_selected_patch(view_key, selected):
    st.session_state[f"row_{view_key}"], st.session_state[f"column_{view_key}"] = selected


def _show_picker(crop, scores, ranking, view_key, safe):
    side = scores.shape[0]
    peak = int(ranking[0]) if len(ranking) else (side // 2) * side + side // 2
    default_row, default_column = divmod(peak, side)
    row_key, column_key = f"row_{view_key}", f"column_{view_key}"
    chart_key = f"picker_{view_key}"
    st.session_state.setdefault(row_key, default_row + 1)
    st.session_state.setdefault(column_key, default_column + 1)

    def pick_patch():
        event = st.session_state.get(chart_key, {})
        points = event.get("selection", {}).get("points", [])
        if points:
            data = points[-1].get("customdata")
            if isinstance(data, (tuple, list)):
                position = patch_position(data[:2], side)
                if position is not None:
                    _set_selected_patch(view_key, position)

    row_col, column_col = st.columns(2)
    row_col.number_input("Patch row", 1, side, step=1, key=row_key)
    column_col.number_input("Patch column", 1, side, step=1, key=column_key)
    selected = (int(st.session_state[row_key]), int(st.session_state[column_key]))

    if safe:
        st.image(marked_crop(crop, side, selected), caption="Model crop and selected patch")
    else:
        st.caption("Click a patch center or enter its row and column.")
        figure = patch_picker(crop, scores, selected)
        figure.update_layout(template=design.plotly_template())
        st.plotly_chart(
            figure, width="stretch", theme=None, key=chart_key,
            on_select=pick_patch, selection_mode="points",
            config={"displayModeBar": False},
            alt="Model crop with selectable scoring patches",
        )

    value = scores[selected[0] - 1, selected[1] - 1]
    st.caption(f"Row {selected[0]}, column {selected[1]} · scoring-grid value {value:.4g}")
    return selected


def _show_heatmap(crop, prepared, colorscale, gray, method, target, image_hash, view_key):
    display = st.radio("Display", ("Overlay", "Heatmap only", "Native grid"), horizontal=True)
    opacity = st.slider("Overlay opacity", 0.0, 1.0, 0.65, 0.05, disabled=display != "Overlay")
    standalone, transparent, overlay = colored_maps(crop, prepared["display_map"], colorscale, opacity)

    if display == "Native grid":
        native = np.asarray(prepared["native_map"])
        figure = go.Figure(go.Heatmap(
            z=native, x=list(range(1, native.shape[1] + 1)),
            y=list(range(1, native.shape[0] + 1)),
            colorscale="Greys_r" if gray else colorscale,
            hovertemplate="Row %{y} · column %{x}<br>Value %{z:.5g}<extra></extra>",
        ))
        figure.update_xaxes(title="Column")
        figure.update_yaxes(title="Row", autorange="reversed", scaleanchor="x")
        figure.update_layout(
            template=design.plotly_template(), height=350,
            margin={"l": 36, "r": 12, "t": 12, "b": 38},
        )
        st.plotly_chart(figure, width="stretch", theme=None, key=f"native_{view_key}")
        scoring = prepared["patch_scores"]
        st.caption(
            f"Native resolution {native.shape[0]} × {native.shape[1]} · "
            f"scoring grid {scoring.shape[0]} × {scoring.shape[1]}"
        )
    else:
        shown = overlay if display == "Overlay" else standalone
        st.image(grayscale_preview(shown) if gray else shown, caption=METHOD_NAMES[method])

    st.download_button(
        "Download transparent heatmap PNG", data=png_bytes(transparent),
        file_name=f"{image_hash[:8]}_{method}_{target}_transparent.png", mime="image/png",
    )


def _show_relief(crop, prepared, selected, view_key, model, gray, colorscale, safe, projector):
    scores = prepared["patch_scores"]
    st.subheader("3D saliency relief")

    def show_2d():
        _, _, overlay = colored_maps(crop, prepared["display_map"], colorscale, 0.60)
        preview = grayscale_preview(overlay) if gray else overlay
        st.image(marked_crop(preview, scores.shape[0], selected), caption="Saliency overlay and selected patch")

    if safe or st.checkbox("Use 2D view", key="explain_relief_2d"):
        show_2d()
        return

    gain, image_floor, player, picker = 1.0, True, False, False
    with st.expander("Relief controls", expanded=not projector):
        style_col, camera_col = st.columns(2)
        mode = style_col.selectbox("Geometry", MODES)
        camera = camera_col.selectbox("Camera", CAMERAS)
        basis = st.radio(
            "Display grid", ("Native map", "Scoring grid"),
            index=0 if model == "resnet50" else 1, horizontal=True,
            key=f"relief_grid_{model}",
        )
        if not projector:
            gain = st.slider("Visual height", 0.5, 1.8, 1.0, 0.1)
            image_floor = st.checkbox("Show crop on the base", value=True)
            if basis == "Scoring grid" and hasattr(getattr(st.components, "v2", None), "component"):
                picker = st.checkbox("Click patches in 3D", key="explain_direct_3d_pick")
            if camera == "Perspective" and not picker and hasattr(st, "iframe"):
                player = st.checkbox("Show rotation controls")

    use_scoring = basis == "Scoring grid"
    values = scores if use_scoring else prepared["native_map"]
    revision = f"{view_key}_{basis}_{camera}"
    profile = design.PROFILES[design.display_mode()]
    try:
        figure = make_relief(
            crop, values, scores.shape, selected,
            mode=mode, camera=camera, colorscale="Greys_r" if gray else colorscale,
            gain=gain, show_image=image_floor, revision=revision,
            order=prepared["ranked_patch_indices"] if use_scoring else None,
            template=design.plotly_template(), wire_color=profile.muted,
        )
        if picker:
            st.caption("Click a dot to select its scoring patch.")
            show_relief_picker(
                figure, scores.shape[0], f"relief_picker_{view_key}",
                on_pick=lambda position: _set_selected_patch(view_key, position),
            )
        elif player:
            st.iframe(
                orbit_html(figure), height=CHART_HEIGHT + 58,
                alt="3D saliency relief with Play rotation and Pause controls",
            )
        else:
            st.plotly_chart(
                figure, width="stretch", theme=None, key=f"relief_{view_key}",
                config={"displaylogo": False, "scrollZoom": False},
                alt="3D saliency relief aligned with the selected image patch",
            )
    except Exception:
        LOGGER.exception("Could not render the relief")
        st.warning("The 3D relief could not render. The 2D view is available below.")
        show_2d()
        return

    rows, columns = np.shape(values)
    st.caption(
        f"{basis} · {rows} × {columns} cells. Height represents relative saliency within this map."
    )
    if not use_scoring:
        st.caption("The outline marks the scoring patch. The dot marks the native cell containing its center.")


def _show_predictions(labels, probabilities):
    top5 = np.argsort(-probabilities, kind="stable")[:5]
    st.subheader("Top five predictions")
    st.dataframe(pd.DataFrame({
        "Class": [labels[int(index)] for index in top5],
        "Probability": [f"{probabilities[index]:.2%}" for index in top5],
    }), hide_index=True, width="stretch")


def _show_ab_controls(active):
    st.subheader("A/B experiment")
    try:
        case_id, side = case_context(active, active["patch_size"])
    except (KeyError, ValueError) as error:
        st.info(f"Could not prepare this case for Experiment Lab. {error}")
        return

    state = st.session_state
    draft = state.get("explain_ab_draft", {})
    if draft.get("case_id") != case_id:
        draft = {"case_id": case_id}
        state.pop(PENDING_PAIR_KEY, None)
        state.pop(APPLIED_PAIR_KEY, None)

    a_col, b_col = st.columns(2)
    set_a = a_col.button("Set as Region A", key=f"set_a_{case_id}")
    set_b = b_col.button("Set as Region B", key=f"set_b_{case_id}")
    if set_a:
        draft["a"] = active["selected_patch"]
    if set_b:
        draft["b"] = active["selected_patch"]
    state["explain_ab_draft"] = draft

    a, b = draft.get("a"), draft.get("b")
    ready = a is not None and b is not None and a != b

    # Queue a fresh pair only when the user assigns a region.
    if set_a or set_b:
        if ready:
            state[PENDING_PAIR_KEY] = make_handoff(case_id, side, a, b)
        else:
            state.pop(PENDING_PAIR_KEY, None)
            state.pop(APPLIED_PAIR_KEY, None)

    a_label = f"row {a[0]}, column {a[1]}" if a else "choose a patch"
    b_label = f"row {b[0]}, column {b[1]}" if b else "choose a patch"
    st.caption(f"A · {a_label}   |   B · {b_label}")
    if ready:
        st.caption("Open Experiment Lab from the sidebar to use these patches.")
    elif a is not None and a == b:
        st.info("Choose a different patch for Region B.")

    if st.button("Open A/B test", type="primary", disabled=not ready):
        if PENDING_PAIR_KEY not in state:
            state[PENDING_PAIR_KEY] = make_handoff(case_id, side, a, b)
        st.switch_page(LAB_PAGE)


def main():
    st.set_page_config(page_title='Explain | Image Classifier Explanation Benchmark (ICEB)', layout="wide")
    st.title("Explain an image")
    config = load_config()
    safe, projector = design.is_safe_mode(), design.is_projector()
    devices = ["auto", *[device for device, ready in available_devices().items() if ready]]

    controls, inspection, relief = st.columns([1.05, 1.25, 1.55], gap="medium")
    with controls:
        st.subheader("Image and model")
        source_kind, contents = read_image(config)
        model_name = st.selectbox("Model", tuple(METHODS), format_func=MODEL_NAMES.__getitem__)
        requested = st.selectbox("Device", devices, format_func=DEVICE_NAMES.__getitem__)
        checkpoint = config["models"][model_name]["checkpoint"]
        request_key = (sha256(contents).hexdigest(), model_name, checkpoint, requested)
        state = st.session_state
        current = state.get("active_explanation") or {}
        if current.get("case_key") != request_key or current.get("source_kind") != source_kind:
            discard_explanation(state)
        context_key = selection_namespace(state, "explain_input", (source_kind, request_key))
        input_context, can_continue = upload_context(st, context_key, source_kind=source_kind)
        if not can_continue:
            discard_explanation(state)
            st.stop()
        try:
            with st.spinner("Preparing the image and model…"):
                labels = imagenet_labels()
                case = get_case(st.session_state, contents, model_name, checkpoint, requested)
        except Exception as error:
            discard_explanation(state)
            LOGGER.exception("Prediction failed")
            st.error(f"Prediction could not be computed. {error}")
            st.stop()

        probabilities = case["probabilities"]
        case_key = sha256(repr(case["key"]).encode()).hexdigest()[:16]
        top_class = ranked_classes(probabilities)[0]
        target_key = selection_namespace(state, "explain_target", (context_key, case["device"]))
        selected_target = choose_target(st, labels, probabilities, target_key, title="Explanation target")
        target = selected_target.index
        backend = case["device"]
        method = st.selectbox(
            "Explanation", METHODS[model_name], format_func=METHOD_NAMES.__getitem__,
            key=f"explanation_{model_name}",
        )
        gray = st.checkbox("Grayscale preview", value=False)
        colorscale = st.selectbox("Colormap", COLOR_SCALES, disabled=gray)
        patch_size = config["evaluation"]["patch_size"]
        try:
            with st.spinner("Generating the explanation…"):
                prepared = get_explanation(st.session_state, case, target, method, patch_size)
        except Exception as error:
            discard_explanation(state)
            LOGGER.exception("Explanation failed")
            st.error(f"Explanation could not be computed. {error}")
            st.stop()

        # The CPU fallback rescored the image. Re-select against those probabilities.
        if case["device"] != backend:
            discard_explanation(state)
            st.rerun()

        if case.get("fallback_message"):
            st.warning(case["fallback_message"])
            if case.get("fallback_detail"):
                with st.expander("Device details"):
                    st.code(case["fallback_detail"], language="text")
        st.metric("Top ImageNet prediction", labels[top_class])
        st.caption(f"Model score for top prediction: {probabilities[top_class]:.2%}")
        st.metric("Explanation target", labels[target])
        st.caption(f"Model score for selected target: {probabilities[target]:.2%}")
        st.caption(f"{MODEL_NAMES[model_name]} · {case['device'].upper()} · {checkpoint}")
        if model_name == "deit_small":
            st.caption("DeiT attention depends on the image. Switching the target changes the probability shown.")

    crop = case["crop"]
    shown_crop = grayscale_preview(crop) if gray else crop
    view_key = f"{case_key}_{case['device']}_{target}_{method}_{patch_size}"
    with inspection:
        st.subheader("Inspect a patch")
        crop_tab, heatmap_tab = st.tabs(("Model crop", "Heatmap and export"))
        with crop_tab:
            selected = _show_picker(
                shown_crop, prepared["patch_scores"], prepared["ranked_patch_indices"], view_key, safe,
            )
        with heatmap_tab:
            _show_heatmap(crop, prepared, colorscale, gray, method, target, case["image_hash"], view_key)

        active = {
            "case_key": case["key"], "model": model_name, "checkpoint": checkpoint,
            "device": case["device"], "target_index": target, "target_label": labels[target],
            "method": method, "patch_size": patch_size, "selected_patch": selected,
            "prepared": prepared, "crop": crop, "image_hash": case["image_hash"],
            "target_mode": selected_target.mode, "source_kind": source_kind,
            "input_context": input_context,
        }
        publish_explanation(state, active)
        _show_ab_controls(active)

    with relief:
        _show_relief(
            shown_crop, prepared, selected, view_key, model_name, gray, colorscale, safe, projector,
        )
        _show_predictions(labels, probabilities)

    st.page_link(LAB_PAGE, label="Open Experiment Lab")


if __name__ == "__main__":
    main()

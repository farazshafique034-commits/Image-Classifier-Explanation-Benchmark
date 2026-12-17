"""Measure, save, and reopen a single-image patch replay."""

import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import streamlit as st

from ai375.config import ROOT, stable_hash
from ai375.evaluation.faithfulness import patch_levels
from app.services import design_system as design
from app.services.experiment_lab import FILL_LABELS, make_fill, masked_image, measure_live_curve
from app.services.replay_player import make_player, replay_figure
from app.services.results import METHOD_NAMES, MODEL_NAMES


LOGGER = logging.getLogger(__name__)
RUNS_DIR = ROOT / "results" / "runs" / "phase11_case_replay"
SCHEMA_VERSION = 1
MODES = ("deletion", "insertion")


def build_frames(crop, fill, patch_size, ranking, counts, mode):
    """Use the ranked prefix for both the exact image and the terrain mask."""
    original, replacement = crop.convert("RGB"), fill.convert("RGB")
    width, height = original.size
    if replacement.size != original.size or width != height or patch_size < 1 or width % patch_size:
        raise ValueError("Replay needs equal square images and a compatible patch size.")
    if mode not in MODES:
        raise ValueError("Choose deletion or insertion.")

    side = width // patch_size
    total = side ** 2
    indices = np.asarray(ranking)
    if indices.shape != (total,) or indices.dtype.kind not in "iu":
        raise ValueError("Replay needs a complete integer patch ranking.")
    if not np.array_equal(np.sort(indices), np.arange(total)):
        raise ValueError("Replay ranking must include every patch exactly once.")

    levels = np.asarray(counts)
    if (
        levels.ndim != 1 or len(levels) < 2 or levels.dtype.kind not in "iu"
        or levels[0] != 0 or levels[-1] != total or np.any(np.diff(levels.astype(np.int64)) <= 0)
    ):
        raise ValueError("Replay steps must increase from zero through the full grid.")

    deletion = mode == "deletion"
    start, finish = (original, replacement) if deletion else (replacement, original)
    frames, masks = [], []
    for count in levels:
        prefix = indices[:int(count)]
        frames.append(masked_image(start, finish, patch_size, prefix))
        visible = np.full(total, deletion, dtype=bool)
        visible[prefix] = not deletion
        masks.append(visible.reshape(side, side))

    if frames[0].tobytes() != start.tobytes() or frames[-1].tobytes() != finish.tobytes():
        raise ValueError("Replay endpoints do not match the original and filled inputs exactly.")
    return frames, masks


def _normalized_grid(scores, side):
    grid = np.asarray(scores, dtype=np.float64)
    if grid.shape == (side ** 2,):
        grid = grid.reshape(side, side)
    if grid.shape != (side, side) or not np.isfinite(grid).all():
        raise ValueError("Replay needs the finite common scoring grid for this explanation.")
    minimum, maximum = float(grid.min()), float(grid.max())
    return (grid - minimum) / (maximum - minimum) if maximum > minimum else np.zeros_like(grid)


def _signature(case_id, case, fill, fill_name, mode, config_hash):
    prepared = case["prepared"]
    return stable_hash({
        "schema_version": SCHEMA_VERSION,
        "case_id": case_id,
        "mode": mode,
        "fill": fill_name,
        "fill_sha256": sha256(fill.tobytes()).hexdigest(),
        "ranking_sha256": sha256(np.asarray(prepared["ranked_patch_indices"], dtype="<i8").tobytes()).hexdigest(),
        "scoring_grid_sha256": sha256(np.asarray(prepared["patch_scores"], dtype="<f8").tobytes()).hexdigest(),
        "configuration_sha256": config_hash,
        "torch_version": version("torch"),
    })


def _saved_replay(signature):
    for path in sorted(RUNS_DIR.glob("*/summary.json"), reverse=True):
        if path.parent.name.startswith("."):
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if report.get("schema_version") == SCHEMA_VERSION and report.get("signature") == signature:
            return path.parent, report
    return None


def _checked_steps(result, masks, total):
    count = len(masks)
    keys = ("fractions", "method", "random_mean", "random_low", "random_high")
    arrays = {key: np.asarray(result[key], dtype=np.float64) for key in keys}
    if any(values.shape != (count,) or not np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("The measured probabilities do not line up with the replay frames.")
    fractions = arrays["fractions"]
    if not np.isclose(fractions[0], 0) or not np.isclose(fractions[-1], 1) or np.any(np.diff(fractions) <= 0):
        raise ValueError("The measured curve must span zero through one in increasing order.")

    for key in ("method", "random_mean", "random_low", "random_high"):
        values = arrays[key]
        if np.any(values < -1e-7) or np.any(values > 1 + 1e-7):
            raise ValueError(f"Invalid probability in {key}.")
    if np.any(arrays["random_low"] > arrays["random_mean"] + 1e-7):
        raise ValueError("A random mean falls below its measured range.")
    if np.any(arrays["random_high"] < arrays["random_mean"] - 1e-7):
        raise ValueError("A random mean falls above its measured range.")

    return [
        {
            "index": index, "count": int(result["counts"][index]),
            "patch_fraction": int(result["counts"][index]) / total,
            "protocol_percent": float(100 * fractions[index]),
            "probability": float(arrays["method"][index]),
            "random_mean": float(arrays["random_mean"][index]),
            "random_low": float(arrays["random_low"][index]),
            "random_high": float(arrays["random_high"][index]),
            "original_visible": mask.tolist(),
        }
        for index, mask in enumerate(masks)
    ]


def _png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _save_replay(case, case_id, side, evaluation, config_hash, fill_name, fill, mode, signature):
    crop = case["crop"]
    patch_size = evaluation["patch_size"]
    ranking = case["prepared"]["ranked_patch_indices"]
    saliency = _normalized_grid(case["prepared"]["patch_scores"], side)
    _, expected_counts, _ = patch_levels(crop.width, patch_size, evaluation["mask_percentages"])
    frames, masks = build_frames(crop, fill, patch_size, ranking, expected_counts, mode)

    result = measure_live_curve(
        crop, fill, ranking, case["image_hash"], case["model"], case["checkpoint"],
        int(case["target_index"]), case["device"], mode, evaluation,
    )
    if not np.array_equal(result["counts"], expected_counts):
        raise ValueError("The measurement returned different patch counts from the prepared frames.")
    steps = _checked_steps(result, masks, side ** 2)

    created = datetime.now(timezone.utc)
    run_id = created.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    report = {
        "schema_version": SCHEMA_VERSION, "signature": signature,
        "created_at_utc": created.isoformat(), "case_id": case_id,
        "image_sha256": case["image_hash"], "model": case["model"],
        "checkpoint": case["checkpoint"], "method": case["method"],
        "target_index": int(case["target_index"]), "target_label": case["target_label"],
        "requested_device": case["device"], "device": result["device"],
        "fallback_reason": result.get("fallback_reason"),
        "configuration_sha256": config_hash, "mode": mode, "fill": fill_name,
        "fill_sha256": sha256(fill.tobytes()).hexdigest(),
        "grid_side": side, "patch_size_px": patch_size,
        "ranking_row_major": np.asarray(ranking).tolist(),
        "random_seeds": list(evaluation["random_seeds"]),
        "method_auc": float(result["auc"]), "random_mean_auc": float(result["random_auc"]),
        "relative_saliency": saliency.tolist(), "steps": steps,
    }

    png_frames = [_png(frame) for frame in frames]
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    directory = RUNS_DIR / run_id
    with TemporaryDirectory(prefix=".staging-", dir=RUNS_DIR) as temp:
        staging = Path(temp)
        frame_dir = staging / "frames"
        frame_dir.mkdir()
        for index, png in enumerate(png_frames):
            (frame_dir / f"{index:03d}.png").write_bytes(png)
        fields = [field for field in steps[0] if field != "original_visible"]
        with (staging / "steps.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(steps)
        (staging / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (staging / "replay.html").write_text(make_player(report, png_frames), encoding="utf-8")
        staging.rename(directory)
    return directory, report


def _read_frame(directory, index):
    return (directory / "frames" / f"{index:03d}.png").read_bytes()


@st.cache_data(max_entries=4, show_spinner=False)
def _player_document(directory, light):
    path = Path(directory)
    report = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    pictures = [_read_frame(path, index) for index in range(len(report["steps"]))]
    return make_player(report, pictures, light=light)


def show_case_replay(case, case_id, side, evaluation, fill_rgb, config_hash):
    st.subheader("Case replay")
    st.caption(
        f"{MODEL_NAMES[case['model']]} · {METHOD_NAMES[case['method']]} · "
        f"fixed target {case['target_label']}"
    )
    mode_col, fill_col = st.columns(2)
    mode = mode_col.radio("Experiment", MODES, format_func=str.title, horizontal=True)
    choices = (
        ("development_mean_rgb", "gaussian_blur") if mode == "deletion"
        else ("gaussian_blur", "development_mean_rgb")
    )
    fill_name = fill_col.selectbox(
        "Replacement fill", choices, format_func=FILL_LABELS.__getitem__,
        key=f"replay_fill_{case_id}_{mode}",
    )
    fill = make_fill(case["crop"], fill_name, fill_rgb, evaluation["insertion_blur_radius_px"])
    signature = _signature(case_id, case, fill, fill_name, mode, config_hash)
    saved = _saved_replay(signature)

    button_label = "Measure fresh replay" if saved else "Measure and prepare replay"
    if st.button(button_label, type="primary", key=f"build_replay_{signature}"):
        try:
            with st.spinner("Measuring the ranked steps and seeded random orders…"):
                saved = _save_replay(case, case_id, side, evaluation, config_hash, fill_name, fill, mode, signature)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            LOGGER.exception("Case replay preparation failed")
            st.error(f"Could not prepare this replay. {error}")

    if saved is None:
        left, right = st.columns(2)
        if mode == "deletion":
            left.image(case["crop"], caption="Start · original crop")
            right.image(fill, caption="Finish · fully filled crop")
        else:
            left.image(fill, caption="Start · fully filled crop")
            right.image(case["crop"], caption="Finish · original crop")
        st.caption("Measure this case to unlock playback at the configured patch counts.")
        return

    directory, report = saved
    st.caption(
        f"Measured on {report['device'].upper()} · {len(report['steps'])} steps · "
        f"{len(report['random_seeds'])} random orders · {report['checkpoint']}"
    )
    st.caption(
        "The band spans the lowest to highest measured random-order probability on this image. "
        "Terrain heights use the original map's relative scale."
    )
    if report.get("fallback_reason"):
        with st.expander("Device fallback"):
            st.write(report["fallback_reason"])

    viewer = "2D step viewer"
    if not design.is_safe_mode() and hasattr(st, "iframe"):
        viewer = st.radio("View", ("3D player", "2D step viewer"), horizontal=True, key=f"view_{signature}")
    if viewer == "3D player":
        st.iframe(
            _player_document(str(directory), design.is_projector()),
            height=640, alt="Case replay with exact input image, probability chart, and saliency terrain",
        )
    else:
        steps = report["steps"]
        step = st.select_slider(
            "Measured step", options=list(range(len(steps))),
            format_func=lambda index: f"{steps[index]['count']} patches · {steps[index]['patch_fraction']:.1%}",
            key=f"step_{signature}",
        )
        image_col, curve_col = st.columns([1, 2])
        operation = "removed" if mode == "deletion" else "restored"
        image_col.image(_read_frame(directory, step), caption=f"Exact input · {steps[step]['count']} patches {operation}")
        image_col.metric("Fixed-target probability", f"{steps[step]['probability']:.2%}")
        curve_col.plotly_chart(replay_figure(report, step, light=design.is_projector()), width="stretch")

    st.caption(
        f"Ranked AUC {report['method_auc']:.4f} · Random mean AUC {report['random_mean_auc']:.4f}"
    )
    st.caption(f"Saved run · {directory.relative_to(ROOT).as_posix()}")
    csv_col, html_col = st.columns(2)
    csv_col.download_button(
        "Download measured steps", (directory / "steps.csv").read_bytes(),
        f"{mode}_{directory.name}.csv", "text/csv",
    )
    html_col.download_button(
        "Download offline replay", (directory / "replay.html").read_bytes(),
        f"{mode}_{directory.name}.html", "text/html",
    )

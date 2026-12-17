"""Run fixed-target masking comparisons and replay saved measured curves."""

import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd
import streamlit as st

from ai375.config import ROOT, load_config, stable_hash
from ai375.data import load_rgb, model_crop
from app.services.case_replay import show_case_replay
from app.services.target_selection import published_explanation, show_inherited_scope
from app.services.experiment_lab import (
    FILL_LABELS, circular_patches, evidence_png, make_fill, mark_regions,
    masked_image, score_case_images,
)
from app.services.lab_evidence import load_evidence
from app.services.patch_handoff import (
    APPLIED_PAIR_KEY, PENDING_PAIR_KEY, case_context, scoring_checkpoints, validate_handoff,
)
from app.services.results import METHOD_NAMES, MODEL_NAMES, latest_report, resolve_project_path


LOGGER = logging.getLogger(__name__)
PILOT_SOURCE = "Golf-ball pilot"
EXPLAIN_SOURCE = "Image from Explain"
RUNS_DIR = ROOT / "results" / "runs" / "phase10_live_ab_v2"


def golf_ball_case(config, model):
    manifest = ROOT / config["data"]["manifest_dir"] / "pilot.csv"
    with manifest.open(encoding="utf-8", newline="") as source:
        sample = next(row for row in csv.DictReader(source) if row["label"].lower() == "golf ball")
    _, scoring = latest_report("phase4_scoring_grids")
    method = {"resnet50": "grad_cam", "deit_small": "raw_attention"}[model]
    with resolve_project_path(scoring["scoring_index"]).open(encoding="utf-8", newline="") as source:
        record = next(
            row for row in csv.DictReader(source)
            if row["image_id"] == sample["image_id"] and row["method"] == method
        )
    if int(record["target_index"]) != int(sample["imagenet_index"]):
        raise ValueError("The saved pilot map has a different target from the golf-ball class.")

    image_path = ROOT / sample["relative_path"]
    with np.load(resolve_project_path(record["scoring_file"]), allow_pickle=False) as arrays:
        prepared = {key: arrays[key] for key in ("patch_scores", "ranked_patch_indices")}
    return {
        "image_hash": sha256(image_path.read_bytes()).hexdigest(),
        "crop": model_crop(load_rgb(image_path)), "target_index": int(record["target_index"]),
        "target_label": record["target_label"], "model": model,
        "checkpoint": config["models"][model]["checkpoint"], "device": "auto",
        "method": method, "prepared": prepared, "selected_patch": (8, 11),
    }


def receive_handoff(active, patch_size):
    pending = st.session_state.pop(PENDING_PAIR_KEY, None)
    packet = pending if pending is not None else st.session_state.get(APPLIED_PAIR_KEY)
    if packet is None:
        return None

    try:
        if active is None:
            raise ValueError("Open the original explanation again.")
        case_id, side = case_context(active, patch_size)
        accepted = validate_handoff(packet, case_id, side)
    except (KeyError, ValueError) as error:
        st.session_state.pop(APPLIED_PAIR_KEY, None)
        if pending is not None:
            st.warning(f"Could not import the patch pair. {error}")
        return None

    st.session_state[APPLIED_PAIR_KEY] = accepted
    return accepted


def positioned_region(column, label, center, radius, side, key):
    lower, upper = radius + 1, side - radius
    with column:
        st.markdown(f"**{label}**")
        row = st.number_input(
            f"{label} row", min_value=lower, max_value=upper,
            value=min(upper, max(lower, center[0])), step=1, key=f"{key}_row",
        )
        col = st.number_input(
            f"{label} column", min_value=lower, max_value=upper,
            value=min(upper, max(lower, center[1])), step=1, key=f"{key}_col",
        )
    return int(row), int(col)


def save_region_run(rows, png, case_id, handoff, fill_rgb, blur_radius, case, side):
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

    created = datetime.now(timezone.utc)
    run_id = created.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    destination = RUNS_DIR / run_id
    report = {
        "schema_version": 2, "created_at_utc": created.isoformat(),
        "case_id": case_id, "explanation_method": case["method"],
        "explanation_model": case["model"], "scoring_grid_side": side,
        "handoff": handoff, "development_rgb_mean_0_to_1": fill_rgb,
        "blur_radius_px": blur_radius, "csv": "region_comparison.csv",
        "figure": "region_comparison.png", "rows": rows,
    }
    with TemporaryDirectory(prefix=".staged-", dir=RUNS_DIR) as directory:
        staging = Path(directory)
        (staging / "region_comparison.csv").write_text(buffer.getvalue(), encoding="utf-8")
        (staging / "region_comparison.png").write_bytes(png)
        (staging / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        staging.rename(destination)
    return destination


def show_evidence(directory, key):
    try:
        evidence = load_evidence(directory)
        png = (directory / "region_comparison.png").read_bytes()
        csv_bytes = (directory / "region_comparison.csv").read_bytes()
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Could not open this saved comparison. {error}")
        return

    context = evidence["context"]
    summary = evidence["summary"]
    method = summary.get("explanation_method") or evidence["rows"][0].get("explanation_method")
    model = summary.get("explanation_model") or evidence["rows"][0].get("explanation_model")
    fill_label = FILL_LABELS.get(context["fill"], context["fill"])
    coverage = f" · {evidence['coverage']:.1%} of the crop" if evidence["coverage"] is not None else ""

    with st.container(border=True):
        st.subheader("A/B evidence")
        st.write(f"**Fixed target:** {context['case_target']} · ImageNet index {context['target_index']}")
        if method:
            method_label = METHOD_NAMES.get(method, method)
            model_label = MODEL_NAMES.get(model, model)
            if model_label:
                st.caption(f"Explanation used to select regions · {model_label} · {method_label}")
            else:
                st.caption(f"Explanation method · {method_label}")
        st.caption(
            f"{fill_label} · {context['patches_per_region']} patches per region · "
            f"{evidence['pixel_area']:,} pixels per region{coverage}"
        )
        st.caption(
            f"A ({context['a_row']}, {context['a_column']}) · "
            f"B ({context['b_row']}, {context['b_column']}) · "
            f"radius {context['radius_in_patches']} · overlap {context['patches_in_overlap']} patches"
        )
        st.image(png, caption="Recorded regions and exact masked inputs")
        st.dataframe(pd.DataFrame([
            {
                "Classifier": row["model"], "Checkpoint": row["checkpoint"],
                "Device": row["device"].upper(),
                "Original": f"{row['original_probability']:.2%}",
                "A covered": f"{row['a_probability']:.2%}",
                "A change (pp)": f"{row['a_change_pp']:+.2f}",
                "B covered": f"{row['b_probability']:.2%}",
                "B change (pp)": f"{row['b_change_pp']:+.2f}",
            }
            for row in evidence["rows"]
        ]), width="stretch", hide_index=True)
        st.caption("Each change is measured in percentage points from that classifier’s original score.")
        st.caption(f"Saved run · {directory.relative_to(ROOT).as_posix()}")
        csv_col, png_col = st.columns(2)
        csv_col.download_button(
            "Download CSV", csv_bytes, f"ab_{directory.name}.csv", "text/csv", key=f"csv_{key}",
        )
        png_col.download_button(
            "Download PNG", png, f"ab_{directory.name}.png", "image/png", key=f"png_{key}",
        )


def show_regions(case, case_id, side, config, config_hash, fill_rgb, preset, handoff):
    crop, target = case["crop"], int(case["target_index"])
    evaluation = config["evaluation"]
    patch_size = evaluation["patch_size"]
    blur_radius = evaluation["insertion_blur_radius_px"]
    interaction_id = handoff["id"] if handoff else ("pilot" if preset else "manual")
    token = f"{case_id[:16]}_{interaction_id}"

    a_default, b_default = case["selected_patch"], (11, 4)
    default_radius = 3 if preset else 1
    if handoff:
        a_default, b_default = handoff["a"], handoff["b"]
        default_radius = 0
        st.caption(f"Imported from Explain · A {a_default} · B {b_default}")
    elif preset:
        st.caption("A starts on the foreground golf ball. B starts in the darker comparison area.")

    with st.container(border=True):
        st.subheader("Region settings")
        max_radius = min(4, (side - 1) // 2)
        radius = 0
        if max_radius:
            radius = st.slider(
                "Region radius in patches", 0, max_radius, min(default_radius, max_radius),
                key=f"radius_{token}",
            )
        a_col, b_col, fill_col = st.columns(3)
        a = positioned_region(a_col, "Region A", a_default, radius, side, f"a_{token}_{radius}")
        b = positioned_region(b_col, "Region B", b_default, radius, side, f"b_{token}_{radius}")
        fill_name = fill_col.selectbox(
            "Replacement fill", tuple(FILL_LABELS), format_func=FILL_LABELS.__getitem__,
            key=f"region_fill_{token}",
        )
        both = fill_col.checkbox("Run both classifiers", value=preset, key=f"region_models_{token}")
        region_a = circular_patches(*a, radius, side)
        region_b = circular_patches(*b, radius, side)
        count = len(region_a)
        overlap = len(set(region_a) & set(region_b))
        st.caption(f"{count} patches per region · {count / side ** 2:.1%} of the crop")
        if overlap:
            st.warning(f"The two masks share {overlap} patches. Move a center to compare distinct regions.")
        if handoff and (a, b) != (a_default, b_default):
            st.info(f"The controls now use A {a} and B {b}. The imported centers are shown above.")
        compare = st.button("Compare A and B", type="primary")

    names = tuple(MODEL_NAMES) if both else (case["model"],)
    checkpoints = scoring_checkpoints(case, names, config["models"])
    key = (token, a, b, radius, fill_name, checkpoints, config_hash, tuple(fill_rgb))
    saved = st.session_state.get("region_lab_result")
    matching = saved is not None and saved.get("key") == key

    if compare or not matching:
        fill = make_fill(crop, fill_name, fill_rgb, blur_radius)
        annotated = mark_regions(crop, patch_size, region_a, region_b)
        masked_a = masked_image(crop, fill, patch_size, region_a)
        masked_b = masked_image(crop, fill, patch_size, region_b)

    if compare:
        try:
            rows = []
            with st.spinner("Scoring the original and both masked images…"):
                for name, checkpoint in checkpoints:
                    scores, device, fallback = score_case_images(
                        [crop, masked_a, masked_b], name, checkpoint, target, case["device"],
                    )
                    original, score_a, score_b = map(float, scores)
                    rows.append({
                        "image_sha256": case["image_hash"], "model": MODEL_NAMES[name],
                        "checkpoint": checkpoint, "device": device,
                        "case_target": case["target_label"], "target_index": target,
                        "fill": fill_name, "radius_in_patches": radius,
                        "patch_size_px": patch_size, "patches_per_region": count,
                        "patches_in_overlap": overlap,
                        "a_row": a[0], "a_column": a[1], "b_row": b[0], "b_column": b[1],
                        "a_patch_indices_row_major": json.dumps(region_a),
                        "b_patch_indices_row_major": json.dumps(region_b),
                        "original_probability": original, "a_probability": score_a,
                        "b_probability": score_b, "a_change_pp": 100 * (score_a - original),
                        "b_change_pp": 100 * (score_b - original),
                        "fallback_reason": fallback or "", "configuration_sha256": config_hash,
                        "explanation_model": case["model"], "explanation_method": case["method"],
                        "explanation_checkpoint": case["checkpoint"],
                        "explanation_device": case["device"],
                        "handoff_id": handoff["id"] if handoff else "",
                    })
                png = evidence_png(annotated, masked_a, masked_b, rows, case["target_label"], FILL_LABELS[fill_name])
                directory = save_region_run(
                    rows, png, case_id, handoff, fill_rgb, blur_radius, case, side,
                )
            saved = {"key": key, "path": directory.relative_to(ROOT).as_posix()}
            st.session_state["region_lab_result"] = saved
            matching = True
        except Exception as error:
            LOGGER.exception("Region comparison failed")
            st.error(f"The comparison could not be completed. {error}")

    if matching:
        show_evidence(ROOT / saved["path"], key="current")
    else:
        with st.container(border=True):
            st.subheader("Mask preview")
            for column, image, caption in zip(
                st.columns(3), (annotated, masked_a, masked_b),
                ("Selected regions · A teal, B amber", "A covered", "B covered"), strict=True,
            ):
                column.image(image, caption=caption)
            st.caption("Run Compare A and B to measure and save the fixed-target scores.")


def show_saved_runs():
    directories = sorted(
        (path for path in RUNS_DIR.glob("*/summary.json") if not path.parent.name.startswith(".")),
        reverse=True,
    )
    if not directories:
        st.info("Run an A/B comparison to create the first saved evidence card.")
        return
    selected = st.selectbox("Saved run", directories, format_func=lambda path: path.parent.name)
    show_evidence(selected.parent, key="archive")


def main():
    st.set_page_config(page_title='Experiment Lab | Image Classifier Explanation Benchmark (ICEB)', layout="wide")
    st.title("Experiment Lab")
    st.write("Cover selected regions and measure how the same class score changes.")

    config = load_config()
    config_hash = stable_hash(config)
    evaluation = config["evaluation"]
    patch_size = evaluation["patch_size"]
    published = published_explanation(st.session_state)
    active = published[0] if published else None
    try:
        active_id = case_context(active, patch_size)[0] if active else "pilot"
    except (KeyError, ValueError) as error:
        st.info(f"The last Explain case is no longer compatible with this grid. {error}")
        active, active_id = None, "pilot"
    handoff = receive_handoff(active, patch_size)

    region_tab, replay_tab, archive_tab = st.tabs(("A/B region test", "Case replay", "Saved A/B runs"))
    with archive_tab:
        show_saved_runs()

    available_sources = ([EXPLAIN_SOURCE] if active else []) + [PILOT_SOURCE]
    with region_tab:
        source = st.radio(
            "Case source", available_sources, horizontal=True,
            key=f"lab_source_{active_id}_{handoff['id'] if handoff else 'manual'}",
        )
        preset = source == PILOT_SOURCE
        try:
            report_path = ROOT / config["data"]["sample_report"]
            fill_rgb = json.loads(report_path.read_text(encoding="utf-8"))["development_rgb_mean_0_to_1"]
            if preset:
                model = st.selectbox(
                    "Preset classifier", tuple(MODEL_NAMES), format_func=MODEL_NAMES.__getitem__,
                )
                case = golf_ball_case(config, model)
            else:
                case = active
            case_id, side = case_context(case, patch_size)
        except (OSError, ValueError, KeyError, StopIteration) as error:
            st.error(f"Could not load the experiment case. {error}")
            return

        st.caption(
            f"Fixed target · {case['target_label']}  |  {MODEL_NAMES[case['model']]}  |  "
            f"checkpoint {case['checkpoint']}"
        )
        if not preset:
            show_inherited_scope(st, case)
        show_regions(case, case_id, side, config, config_hash, fill_rgb, preset, None if preset else handoff)

    with replay_tab:
        if not preset:
            show_inherited_scope(st, case)
        show_case_replay(case, case_id, side, evaluation, fill_rgb, config_hash)


if __name__ == "__main__":
    main()

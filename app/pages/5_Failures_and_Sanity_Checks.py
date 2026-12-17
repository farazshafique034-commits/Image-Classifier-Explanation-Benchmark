"""Inspect challenging benchmark cases and their recorded evidence."""

from io import BytesIO
from pathlib import Path
import logging

import streamlit as st

from ai375.config import ROOT, load_config, stable_hash
from ai375.data import load_rgb, model_crop
from app.services import design_system as design
from app.services.benchmark import curve_plot, study_tables
from app.services.benchmark_drilldown import build_view, read_source_tables
from app.services.experiment_lab import FILL_LABELS
from app.services.explain_views import colored_maps
from app.services.failure_gallery import RULE_DETAILS, RULE_NAMES, case_rows, select_cases
from app.services.models import explain_case, session_case
from app.services.results import METHOD_NAMES, MODEL_NAMES, read_json, resolve_project_path


LOGGER = logging.getLogger(__name__)
CONDITIONS = {"primary": "Primary fill", "fill_swap": "Swapped fill · matched subset"}
PLOT_CONFIG = {"displaylogo": False, "scrollZoom": False}
OVERLAY_STATE = "ai375_failure_gallery_overlay"


@st.cache_data(show_spinner=False)
def local_tables(study_file, manifest_folder, digest):
    return read_source_tables(Path(study_file), Path(manifest_folder), digest)


@st.cache_data(show_spinner=False, max_entries=60)
def crop_png(path_string, modified_ns):
    crop = model_crop(load_rgb(Path(path_string)))
    buffer = BytesIO()
    crop.save(buffer, format="PNG")
    return buffer.getvalue()


def show_crop(container, relative_path, width):
    path = resolve_project_path(relative_path)
    try:
        container.image(crop_png(str(path), path.stat().st_mtime_ns), width=width)
    except (OSError, ValueError) as error:
        container.warning(f"Could not open the model crop. {error}")


def rule_caption(record, rule):
    if rule == "incorrect":
        return f"Original prediction score · {record['rule_value']:.2%}"
    if rule in {"below_random", "below_center"}:
        return f"{METHOD_NAMES[record['rule_method']]} · {record['rule_value']:+.4f} AUC advantage"
    if rule == "disagreement":
        return f"Absolute paired AUC gap · {record['rule_value']:.4f}"
    return "Previously reviewed benchmark image"


def show_gallery(rows, rule, key):
    st.subheader("Cases selected by this rule")
    st.caption(f"{len(rows)} eligible images. The cards show the first {min(6, len(rows))} in rule order.")
    picker_key = f"failure_case_{key}"
    labels = {
        row.image_id: f"{row.rule_rank}. {row.label} · {row.image_id[:10]}"
        for row in rows.itertuples(index=False)
    }
    for start in range(0, min(len(rows), 6), 3):
        panels = st.columns(3)
        for panel, (_, row) in zip(panels, rows.iloc[start:min(start + 3, 6)].iterrows()):
            with panel:
                with st.container(border=True):
                    st.markdown(f"**{int(row['rule_rank'])}. {row['label']}**")
                    show_crop(st, row["relative_path"], 156)
                    st.caption(f"Fixed target · {row['target_label']}")
                    st.caption(rule_caption(row, rule))
                    if st.button(
                        f"Inspect case {int(row['rule_rank'])}",
                        key=f"failure_card_{key}_{row['image_id']}",
                    ):
                        st.session_state[picker_key] = row["image_id"]

    image_id = st.selectbox("Case evidence", list(labels), format_func=labels.__getitem__, key=picker_key)
    return rows.loc[rows["image_id"].eq(image_id)].iloc[0]


def make_live_overlays(case, config, study, mode):
    """Regenerate two maps for the saved case after checking its configuration."""
    if stable_hash(config) != study["config_sha256"]:
        raise ValueError("The current configuration differs from the saved study configuration.")
    model = case["model"]
    checkpoint = config["models"][model]["checkpoint"]
    path = resolve_project_path(case["relative_path"])
    prepared = session_case(path.read_bytes(), model, checkpoint, case["device"])
    target = int(case["target_index"])
    probabilities = prepared["probabilities"]
    if int(probabilities.argmax()) != target:
        raise ValueError("The regenerated input has a different original top prediction.")
    if abs(float(probabilities[target]) - float(case["original_probability"])) > 0.001:
        raise ValueError("The regenerated original score differs from the saved probability by over 0.1 pp.")

    patch_size = study["evaluation"]["patch_size"]
    methods = (case["reference"], case["candidate"])
    for _ in range(2):
        device = prepared["device"]
        outputs = []
        for method in methods:
            maps = explain_case(prepared, target, method, patch_size)
            if prepared["device"] != device:
                break
            _, _, overlay = colored_maps(prepared["crop"], maps["display_map"], "Magma", 0.65)
            outputs.append((method, overlay))
        if len(outputs) == len(methods):
            return outputs, device
    raise RuntimeError("The backend changed while regenerating the paired maps.")


def show_case(case, view, config, study, mode, key):
    image_id = case["image_id"]
    curves = view.curves.loc[view.curves["image_id"].eq(image_id)]
    scores = view.scores.loc[view.scores["image_id"].eq(image_id)].copy()

    with st.container(border=True):
        st.subheader(f"Evidence · {case['label']}")
        crop_col, curve_col = st.columns([1, 2.6])
        show_crop(crop_col, case["relative_path"], 224)
        crop_col.caption(f"Dataset label · {case['label']}")
        crop_col.caption(f"Original top prediction · {case['target_label']} · index {int(case['target_index'])}")
        crop_col.caption(f"Original probability · {case['original_probability']:.2%}")
        crop_col.caption(f"{MODEL_NAMES[case['model']]} · {case['device'].upper()}")
        crop_col.caption(FILL_LABELS[case["fill"]])

        figure = curve_plot(curves, mode)
        figure.update_layout(template=design.plotly_template())
        curve_col.plotly_chart(
            figure, width="stretch", theme=None, config=PLOT_CONFIG,
            alt="Saved per-image curves for the two methods, random orders, and center-first control",
        )
        curve_col.caption(
            f"Random-order variation comes from {len(study['evaluation']['random_seeds'])} "
            "saved seeds on this image."
        )

        label = "Correct original prediction" if case["correct"] else "Incorrect original prediction"
        st.caption(f"{label} · Candidate advantage {case['candidate_advantage']:+.4f} AUC")
        st.caption(
            "Prediction correctness compares the original class with the dataset label. "
            "The masking test measures how patch order affects the fixed-target probability."
        )
        scores["method"] = scores["method"].map(METHOD_NAMES)
        columns = {
            "method": "Method", "auc": "AUC",
            "random_auc": "Random AUC", "center_auc": "Center-first AUC",
            "advantage_over_random": "Advantage over random",
            "advantage_over_center": "Advantage over center-first",
        }
        st.dataframe(scores[list(columns)].rename(columns=columns), width="stretch", hide_index=True)
        st.download_button(
            "Download this case’s saved curves", curves.to_csv(index=False),
            f"failure_case_{image_id}_{mode}_curves.csv", "text/csv", key=f"failure_curve_{key}",
        )

        overlay_key = f"{key}_{image_id}"
        if st.button("Regenerate paired overlays", key=f"failure_overlay_{overlay_key}"):
            try:
                with st.spinner("Preparing both overlays for this saved target…"):
                    overlays, device = make_live_overlays(case, config, study, mode)
                st.session_state[OVERLAY_STATE] = {
                    "key": overlay_key, "overlays": overlays, "device": device,
                }
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                LOGGER.exception("Could not regenerate failure-case overlays")
                st.warning(f"Could not regenerate the overlays. {error}")

        saved = st.session_state.get(OVERLAY_STATE)
        if saved and saved["key"] == overlay_key:
            st.caption(f"Live overlays for the saved target · {saved['device'].upper()}")
            for panel, (method, overlay) in zip(st.columns(2), saved["overlays"], strict=True):
                panel.image(overlay, caption=METHOD_NAMES[method])


def show_saved_verification():
    root = ROOT / "results" / "runs"
    paths = [root / "phase7_saved_evidence_audit.json", root / "phase7_demo_preflight.json"]
    with st.expander("Saved verification"):
        present = [path for path in paths if path.is_file()]
        if not present:
            st.caption("The current results folder has no saved Phase 7 verification report.")
        for path in present:
            try:
                st.caption(path.relative_to(ROOT).as_posix())
                st.json(read_json(path), expanded=False)
            except (OSError, ValueError) as error:
                st.warning(f"Could not read the verification report. {error}")


def main():
    st.set_page_config(page_title='Failures and Checks | Image Classifier Explanation Benchmark (ICEB)', layout="wide")
    st.title("Failures and Sanity Checks")
    st.write("Inspect cases selected by a declared rule and trace each one to its saved benchmark evidence.")

    try:
        config = load_config()
        evidence, tables, _, _, _ = study_tables()
        study = evidence.study
        manifest, scores = local_tables(
            str(evidence.study_path),
            str(resolve_project_path(config["data"]["manifest_dir"])),
            study["manifest_sha256"],
        )
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not read the audited benchmark. {error}")
        return

    a, b, c = st.columns(3)
    model = a.selectbox("Classifier", tuple(MODEL_NAMES), format_func=MODEL_NAMES.__getitem__)
    mode = b.radio("Masking experiment", ("deletion", "insertion"), format_func=str.title, horizontal=True)
    conditions = {"primary": "Primary fill", "fill_swap": "Swapped fill · matched subset"}
    available = ["primary"] + (["fill_swap"] if study["fill_swap_images"] else [])
    condition = c.selectbox("Replacement protocol", available, format_func=conditions.__getitem__)

    original_top1 = study["evaluation"]["target"] == "original_top1"
    rules = tuple(name for name in RULE_NAMES if original_top1 or name != "incorrect")
    rule = st.selectbox(
        "Selection rule", rules, index=rules.index("below_center"), format_func=RULE_NAMES.__getitem__,
    )
    st.caption(RULE_DETAILS[rule])
    st.caption("Image ID breaks ties. Case counts refer to the current classifier and protocol.")

    try:
        view = build_view(
            tables, scores, manifest, study["evaluation"]["random_seeds"], model, mode, condition,
        )
        cases = case_rows(view, manifest, mode)
        selected = select_cases(cases, view.scores, rule)
    except (ValueError, KeyError) as error:
        st.error(f"Could not align the saved cases. {error}")
        return

    if selected.empty:
        st.info("No saved images meet this rule for the current selection.")
    else:
        run_id = evidence.study_path.parent.name
        key = stable_hash({
            "run": run_id, "model": model, "mode": mode,
            "condition": condition, "rule": rule,
        })[:16]
        st.caption(f"Source run · {run_id} · {len(cases)} paired images in this protocol")
        case = show_gallery(selected, rule, key)
        show_case(case, view, config, study, mode, key)
        st.download_button(
            "Download cases selected by this rule", selected.to_csv(index=False),
            f"{run_id}_{model}_{mode}_{condition}_{rule}.csv", "text/csv",
        )

    show_saved_verification()


if __name__ == "__main__":
    main()

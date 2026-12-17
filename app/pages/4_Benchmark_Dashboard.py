"""Inspect saved benchmark estimates and the exact cases behind them."""

from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai375.config import load_config, stable_hash
from ai375.data import load_rgb, model_crop
from app.services import design_system as design
from app.services.benchmark import study_tables
from app.services.benchmark_drilldown import build_view, choose_rows, read_source_tables
from app.services.experiment_lab import FILL_LABELS
from app.services.results import METHOD_NAMES, MODEL_NAMES, resolve_project_path


CONDITIONS = {"primary": "Primary fill", "fill_swap": "Swapped fill · matched subset"}
CONTROLS = {"random": "Random mean", "center": "Center-first"}
PLOT_CONFIG = {"displaylogo": False, "scrollZoom": False}


@st.cache_data(show_spinner=False)
def load_drilldown_inputs(study_file, manifest_folder, digest):
    return read_source_tables(Path(study_file), Path(manifest_folder), digest)


@st.cache_data(show_spinner=False, max_entries=60)
def crop_png(image_path, modified_ns):
    crop = model_crop(load_rgb(Path(image_path)))
    buffer = BytesIO()
    crop.save(buffer, format="PNG")
    return buffer.getvalue()


def finish_chart(figure, height):
    figure.update_layout(
        template=design.plotly_template(), height=height,
        margin={"l": 45, "r": 24, "t": 18, "b": 52},
    )
    return figure


def method_color(method):
    style = design.METHOD_STYLES.get(method)
    if style is None:
        return None
    return style.projector if design.is_projector() else style.workbench


def interval_chart(rows, labels, x_title):
    figure = go.Figure()
    for record, label in zip(rows, labels, strict=True):
        low, high, mean = record["ci_low"], record["ci_high"], record["mean"]
        paired = int(record["paired_images"])
        if pd.notna(low) and pd.notna(high):
            figure.add_trace(go.Scatter(
                x=[low, high], y=[label, label], mode="lines",
                line={"width": 3, "color": "#1D9688"},
                hovertemplate=f"Bootstrap interval [{low:+.4f}, {high:+.4f}]<extra></extra>",
                showlegend=False,
            ))
        figure.add_trace(go.Scatter(
            x=[mean], y=[label], mode="markers",
            marker={"size": 11, "symbol": "diamond", "color": "#E49A36"},
            hovertemplate=f"Mean %{{x:+.4f}} AUC<br>{paired} paired images<extra></extra>",
            showlegend=False,
        ))
    figure.add_vline(x=0, line_color="#8793A4", line_dash="dash")
    figure.update_xaxes(title_text=x_title, zeroline=False)
    figure.update_yaxes(autorange="reversed", automargin=True)
    return finish_chart(figure, max(190, 88 + 56 * len(labels)))


def probability_chart(curves, mode, candidate, reference, *, one_image):
    figure = go.Figure()
    random = curves[curves["method"].eq("random")]
    random_steps = random.groupby("fraction_changed", sort=True)["probability"].agg(["mean", "min", "max"])
    x_random = 100 * random_steps.index.to_numpy(dtype=float)

    if one_image:
        figure.add_trace(go.Scatter(
            x=x_random, y=random_steps["min"], mode="lines",
            line={"width": 0}, hoverinfo="skip", showlegend=False,
        ))
        figure.add_trace(go.Scatter(
            x=x_random, y=random_steps["max"], mode="lines",
            line={"width": 0}, fill="tonexty", fillcolor="rgba(129,146,172,0.27)",
            name="Random-order range on this image", hoverinfo="skip",
        ))

    middle = curves[curves["method"].eq("center_first")].groupby(
        "fraction_changed", sort=True,
    )["probability"].mean()
    figure.add_trace(go.Scatter(
        x=100 * middle.index.to_numpy(dtype=float), y=middle,
        name="Center-first", mode="lines",
        line={"color": "#BE7C29", "dash": "dot", "width": 2},
        hovertemplate="%{x:.1f}% · %{y:.2%}<extra>Center-first</extra>",
    ))
    figure.add_trace(go.Scatter(
        x=x_random, y=random_steps["mean"], name="Random mean", mode="lines",
        line={"color": "#8191A5", "dash": "dash", "width": 2},
        hovertemplate="%{x:.1f}% · %{y:.2%}<extra>Random mean</extra>",
    ))
    for method, fallback, symbol in ((reference, "#168C83", "circle"), (candidate, "#8D69D4", "diamond")):
        track = curves[curves["method"].eq(method)].groupby(
            "fraction_changed", sort=True,
        )["probability"].mean()
        label = METHOD_NAMES[method]
        figure.add_trace(go.Scatter(
            x=100 * track.index.to_numpy(dtype=float), y=track,
            name=label, mode="lines+markers", marker={"symbol": symbol, "size": 6},
            line={"color": method_color(method) or fallback, "width": 3},
            hovertemplate=f"%{{x:.1f}}% · %{{y:.2%}}<extra>{label}</extra>",
        ))
    operation = "removed" if mode == "deletion" else "restored"
    figure.update_xaxes(title_text=f"Crop patches {operation} (%)", range=[0, 100])
    figure.update_yaxes(title_text="Fixed-target probability", range=[0, 1], tickformat=".0%")
    figure.update_layout(legend={"orientation": "h", "x": 0, "y": -0.27, "yanchor": "top"})
    figure = finish_chart(figure, 385)
    figure.update_layout(margin={"b": 106})
    return figure


def capture_selection(chart_key, picker_key, allowed_images):
    event = st.session_state.get(chart_key, {}) or {}
    points = event.get("selection", {}).get("points", [])
    if not points:
        return
    data = points[-1].get("customdata")
    if isinstance(data, (list, tuple)) and data and data[0] in allowed_images:
        st.session_state[picker_key] = data[0]


def selectable_chart(figure, chart_key, picker_key, allowed_images, alt):
    st.plotly_chart(
        figure, width="stretch", theme=None, key=chart_key, config=PLOT_CONFIG, alt=alt,
        on_select=lambda: capture_selection(chart_key, picker_key, allowed_images),
        selection_mode="points",
    )


def image_dots(pairs, selected_image):
    ordered = pairs.sort_values(["candidate_advantage", "image_id"])
    colors = ["#E49A36" if image == selected_image else "#1D9688" for image in ordered["image_id"]]
    figure = go.Figure(go.Scatter(
        x=ordered["candidate_advantage"], y=list(range(1, len(ordered) + 1)),
        mode="markers", marker={"color": colors, "size": 9},
        customdata=ordered[["image_id", "label", "target_label"]].to_numpy(),
        hovertemplate=(
            "Image %{customdata[0]}<br>True class %{customdata[1]}<br>"
            "Fixed target %{customdata[2]}<br>Advantage %{x:+.4f}<extra></extra>"
        ),
    ))
    figure.add_vline(x=0, line_color="#8793A4", line_dash="dash")
    figure.update_xaxes(title_text="Direction-adjusted candidate advantage · AUC", zeroline=False)
    figure.update_yaxes(title_text="Images sorted by advantage")
    return finish_chart(figure, 320)


def show_overview(view, study, mode, filename):
    summary = view.summary
    candidate, reference = summary["candidate"], summary["reference"]
    candidate_name, reference_name = METHOD_NAMES[candidate], METHOD_NAMES[reference]
    level = f"{study['evaluation']['confidence_level']:.0%}"
    interval = f"[{summary['ci_low']:+.4f}, {summary['ci_high']:+.4f}]"
    if pd.isna(summary["ci_low"]) or pd.isna(summary["ci_high"]):
        interval = "Unavailable"

    with st.container(border=True):
        st.subheader(f"{candidate_name} vs {reference_name}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean paired advantage", f"{summary['mean']:+.4f} AUC")
        m2.metric(f"{level} bootstrap interval", interval)
        m3.metric("Paired images", str(int(summary["paired_images"])))
        st.plotly_chart(
            interval_chart([summary], ["Paired mean"], "Candidate advantage · AUC"),
            width="stretch", theme=None, config=PLOT_CONFIG,
            alt="Mean paired advantage with its across-image bootstrap interval",
        )
        direction = "Lower deletion AUC is better." if mode == "deletion" else "Higher insertion AUC is better."
        st.caption(
            f"{direction} Positive advantage favors {candidate_name}. "
            f"Interval method · {study['confidence_interval']}."
        )

    st.subheader("Mean curves across the paired images")
    st.plotly_chart(
        probability_chart(view.curves, mode, candidate, reference, one_image=False),
        width="stretch", theme=None, config=PLOT_CONFIG,
        alt="Mean probability curves for both explanations, random mean, and center-first",
    )
    st.caption(
        f"Each mean uses the same {len(view.pairs)} paired images. "
        "Open Image evidence for the range across seeds on a particular image."
    )

    if not view.controls.empty:
        with st.expander("Saved intervals against the controls"):
            controls = view.controls.sort_values(["control", "method"])
            labels = [
                f"{METHOD_NAMES[row['method']]} vs {CONTROLS[row['control']]}"
                for _, row in controls.iterrows()
            ]
            st.plotly_chart(
                interval_chart(controls.to_dict("records"), labels, "Method advantage over control · AUC"),
                width="stretch", theme=None, config=PLOT_CONFIG,
                alt="Saved paired bootstrap intervals against the random and center-first controls",
            )
            st.caption("Positive favors the explanation method within the chosen masking mode.")
            st.dataframe(controls, hide_index=True, width="stretch")

    left, right = st.columns(2)
    left.download_button(
        "Download paired results", view.pairs.to_csv(index=False),
        f"{filename}_pairs.csv", "text/csv",
    )
    right.download_button(
        "Download displayed curves", view.curves.to_csv(index=False),
        f"{filename}_curves.csv", "text/csv",
    )


def show_image_evidence(view, study, mode, key, filename, labels):
    picker_key = f"benchmark_image_{key}"
    available = set(labels)
    selected = st.session_state.get(picker_key)
    st.subheader("Choose a paired image")
    st.caption("Click an image dot or use the image selector. Each dot represents one saved pair.")
    selectable_chart(
        image_dots(view.pairs, selected), f"benchmark_dots_{key}", picker_key, available,
        "Selectable per-image paired advantages",
    )
    image_id = st.selectbox("Benchmark image", list(labels), format_func=labels.__getitem__, key=picker_key)
    case = view.pairs.loc[view.pairs["image_id"].eq(image_id)].iloc[0]
    curves = view.curves.loc[view.curves["image_id"].eq(image_id)]
    auc_rows = view.scores.loc[view.scores["image_id"].eq(image_id)].copy()

    with st.container(border=True):
        crop_col, curve_col = st.columns([1, 2.8])
        with crop_col:
            st.subheader("Exact model crop")
            path = resolve_project_path(case["relative_path"])
            try:
                st.image(crop_png(str(path), path.stat().st_mtime_ns), width=224)
            except (OSError, ValueError) as error:
                st.warning(f"Could not open this crop. {error}")
            st.caption(f"Dataset class · {case['label']}")
            st.caption(f"Fixed target · {case['target_label']} · index {int(case['target_index'])}")
            st.caption(f"{MODEL_NAMES[case['model']]} · {case['device'].upper()}")
            st.caption(FILL_LABELS[case["fill"]])
            st.code(image_id, language=None)
        with curve_col:
            st.plotly_chart(
                probability_chart(curves, mode, case["candidate"], case["reference"], one_image=True),
                width="stretch", theme=None, config=PLOT_CONFIG,
                alt="Selected image probabilities for both methods and their saved controls",
            )
            seed_count = len(study["evaluation"]["random_seeds"])
            st.caption(f"The band spans the minimum and maximum of {seed_count} seeded random orders on this image.")
        st.metric("Candidate advantage for this image", f"{case['candidate_advantage']:+.4f} AUC")
        auc_rows["method"] = auc_rows["method"].map(METHOD_NAMES)
        columns = {
            "method": "Method", "auc": "AUC", "random_auc": "Random AUC",
            "center_auc": "Center-first AUC", "advantage_over_random": "Advantage over random",
            "advantage_over_center": "Advantage over center-first",
        }
        st.dataframe(auc_rows[list(columns)].rename(columns=columns), hide_index=True, width="stretch")
        st.download_button(
            "Download this image’s measured curves", curves.to_csv(index=False),
            f"{filename}_{image_id}_curves.csv", "text/csv",
        )


def show_fill_sensitivity(tables, view, model, mode, key, filename):
    frame = tables.get("sensitivity")
    if frame is None:
        st.info("This run has no saved fill sensitivity table.")
        return
    matched = choose_rows(frame, model, mode)
    if matched.empty:
        st.info("This classifier and masking mode have no saved fill sensitivity cases.")
        return
    labels = view.pairs.set_index("image_id")["label"]
    matched = matched.loc[matched["image_id"].isin(labels.index)].copy()
    if matched.empty:
        st.info("No sensitivity cases match the current paired image list.")
        return
    matched["label"] = matched["image_id"].map(labels)
    reversed_order = pd.to_numeric(matched["winner_reversed"], errors="raise").eq(1)
    matched["ordering"] = reversed_order.map({True: "Reversed", False: "Same or tied"})

    st.subheader("Does changing the replacement fill change the ranking?")
    st.metric("Saved winner reversals", f"{int(reversed_order.sum())} / {len(matched)} matched images")
    st.caption("Each point links the same image and method pair under the primary and swapped fills.")
    figure = go.Figure(go.Scatter(
        x=matched["primary_advantage"], y=matched["swapped_fill_advantage"],
        mode="markers", customdata=matched[["image_id", "label", "ordering"]].to_numpy(),
        marker={
            "color": reversed_order.map({True: "#E49A36", False: "#1D9688"}).tolist(),
            "symbol": reversed_order.map({True: "diamond", False: "circle"}).tolist(),
            "size": 9,
        },
        hovertemplate=(
            "Image %{customdata[0]} · %{customdata[1]}<br>"
            "Primary %{x:+.4f}<br>Swapped %{y:+.4f}<br>%{customdata[2]}<extra></extra>"
        ),
    ))
    figure.add_hline(y=0, line_color="#8793A4", line_dash="dash")
    figure.add_vline(x=0, line_color="#8793A4", line_dash="dash")
    figure.update_xaxes(title_text="Candidate advantage with primary fill · AUC")
    figure.update_yaxes(title_text="Candidate advantage with swapped fill · AUC")
    selectable_chart(
        finish_chart(figure, 375), f"benchmark_fills_{key}", f"benchmark_image_{key}",
        set(labels.index), "Per-image advantages under both replacement fills",
    )
    st.caption("Diamond marks a saved reversal. Click a dot, then open Image evidence to inspect that case.")
    st.download_button(
        "Download matched fill comparison", matched.to_csv(index=False),
        f"{filename}_fill_sensitivity.csv", "text/csv",
    )


def show_timing(costs, model):
    timing = pd.DataFrame(costs["timing_summary"])
    timing = timing.loc[timing["model"].eq(model)].copy()
    st.subheader("Measured explanation cost")
    st.caption(
        f"Timing pilot · {costs['pilot_images']} images. "
        "The table separates the shared map-generation stage from the full-curve stage."
    )
    if timing.empty:
        st.info("No saved timing measurements for this classifier.")
        return
    timing["method"] = timing["method"].map(
        lambda name: " + ".join(METHOD_NAMES.get(part, part) for part in name.split(" + ")),
    )
    timing["stage"] = timing["stage"].replace({
        "map_generation": "Both maps together", "full_curve": "Full curve",
    })
    display_columns = {
        "stage": "Timed stage", "method": "Explanation", "mode": "Mode",
        "device": "Device", "samples": "Samples", "median_ms": "Median (ms)", "p90_ms": "P90 (ms)",
    }
    st.dataframe(timing[list(display_columns)].rename(columns=display_columns), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title='Benchmark Dashboard | Image Classifier Explanation Benchmark (ICEB)', layout="wide")
    st.title("Benchmark Dashboard")
    try:
        evidence, tables, _, _, _ = study_tables()
        study = evidence.study
        manifest_dir = resolve_project_path(load_config()["data"]["manifest_dir"])
        manifest, scores = load_drilldown_inputs(
            str(evidence.study_path), str(manifest_dir), study["manifest_sha256"],
        )
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not load audited benchmark evidence. {error}")
        return

    st.write(
        f"Saved masking study on **{study['study_images']} held-out Imagenette images**. "
        "Choose a classifier and masking protocol to inspect its paired evidence."
    )
    model_col, mode_col, condition_col = st.columns(3)
    model = model_col.selectbox("Classifier", tuple(MODEL_NAMES), format_func=MODEL_NAMES.__getitem__)
    mode = mode_col.radio("Masking experiment", ("deletion", "insertion"), format_func=str.title, horizontal=True)
    options = ["primary"] + (["fill_swap"] if study["fill_swap_images"] else [])
    condition = condition_col.selectbox("Replacement protocol", options, format_func=CONDITIONS.__getitem__)

    try:
        view = build_view(
            tables, scores, manifest, study["evaluation"]["random_seeds"], model, mode, condition,
        )
    except (ValueError, KeyError) as error:
        st.error(f"Could not align the evidence for this selection. {error}")
        return

    run_id = evidence.study_path.parent.name
    key = stable_hash({"run": run_id, "model": model, "mode": mode, "condition": condition})[:16]
    filename = f"{run_id}_{model}_{mode}_{condition}"
    fill = view.pairs.iloc[0]["fill"]
    labels = {
        row.image_id: f"{row.label} · {row.image_id[:10]}"
        for row in view.pairs.sort_values(["label", "image_id"]).itertuples(index=False)
    }
    st.caption(f"Replacement fill · {FILL_LABELS[fill]} · {len(view.pairs)} paired images")

    overview, images, fill_tab, timing = st.tabs(("Overview", "Image evidence", "Fill sensitivity", "Timing"))
    with overview:
        show_overview(view, study, mode, filename)
    with images:
        show_image_evidence(view, study, mode, key, filename, labels)
    with fill_tab:
        show_fill_sensitivity(tables, view, model, mode, key, filename)
    with timing:
        show_timing(evidence.costs, model)

    with st.expander("Run provenance"):
        st.write(f"Study run · {run_id}")
        st.caption(f"Protocol · {study['protocol']}")
        st.caption(f"Configuration SHA-256 · {study['config_sha256']}")
        st.caption(f"Manifest SHA-256 · {study['manifest_sha256']}")
        settings = study["evaluation"]
        st.caption(
            f"Target policy · {settings['target']} · {settings['patch_size']} px patches · "
            f"{settings['bootstrap_replicates']} bootstrap replicates"
        )
        st.caption("Random seeds · " + ", ".join(map(str, settings["random_seeds"])))
        st.caption(f"Timing evidence linked to · {evidence.costs['source_study']}")


if __name__ == "__main__":
    main()

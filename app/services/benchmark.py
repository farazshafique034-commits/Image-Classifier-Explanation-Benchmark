"""Load benchmark evidence and audit recorded measurements."""

from collections import defaultdict
from math import isclose
from statistics import mean

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ai375.config import ROOT, load_config, sha256_file, stable_hash, verify_prepared_samples
from ai375.evaluation.faithfulness import METHOD_PAIRS, bootstrap_interval, patch_levels
from ai375.protocol import trapezoid_auc
from app.services.results import METHOD_NAMES, load_evidence, resolve_project_path


AUDIT_PATH = ROOT / "results/runs/phase7_saved_evidence_audit.json"
TABLES = {
    "curves": "curves.csv",
    "metrics": "image_auc.csv",
    "pairs": "paired_method_differences.csv",
    "paired_summary": "paired_summary.csv",
    "control_summary": "control_summary.csv",
    "sensitivity": "fill_sensitivity.csv",
}
FILLS = {
    ("primary", "deletion"): "development_mean_rgb",
    ("primary", "insertion"): "gaussian_blur",
    ("fill_swap", "deletion"): "gaussian_blur",
    ("fill_swap", "insertion"): "development_mean_rgb",
}


@st.cache_data(show_spinner=False)
def read_table(path: str, file_stamp: int) -> pd.DataFrame:
    """Use the file modification timestamp to refresh cached results."""
    return pd.read_csv(path, dtype={"image_id": str})


def table(path):
    return read_table(str(path), path.stat().st_mtime_ns)


def study_tables():
    evidence = load_evidence()
    folder = evidence.study_path.parent
    tables = {
        name: table(folder / filename)
        for name, filename in TABLES.items()
        if (folder / filename).is_file()
    }
    mandatory = set(TABLES) - {"sensitivity"}
    missing = mandatory - set(tables)
    if missing:
        raise ValueError(f"Missing benchmark tables: {', '.join(sorted(missing))}")
    predictions = {
        model: table(resolve_project_path(splits[evidence.study["split"]]["predictions_csv"]))
        for model, splits in evidence.baseline["results"].items()
    }
    config = load_config()
    path = ROOT / config["data"]["manifest_dir"] / f"{evidence.study['split']}.csv"
    manifest = table(path)
    return evidence, tables, predictions, manifest, config


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message, tolerance=1e-9):
    require(
        isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=tolerance),
        f"{message}. Saved {actual}, recalculated {expected}.",
    )


def audit_curves(evidence, tables, predictions, manifest, config):
    study = evidence.study
    _, manifest_hashes = verify_prepared_samples(config)
    require(study["config_sha256"] == stable_hash(config), "Study configuration has changed")
    require(
        study["manifest_sha256"] == manifest_hashes[study["split"]],
        "Study manifest fingerprint differs from the prepared manifest",
    )
    image_ids = set(manifest["image_id"])
    require(len(image_ids) == len(manifest) == study["study_images"], "Image count or IDs differ")

    subset = set()
    if study["fill_swap_images"]:
        fallback = ROOT / config["data"]["manifest_dir"] / "benchmark_fallback.csv"
        subset = set(table(fallback)["image_id"])
        require(
            study["fill_swap_manifest_sha256"] == manifest_hashes["benchmark_fallback"]
            and subset.issubset(image_ids)
            and len(subset) == study["fill_swap_images"],
            "The fill-swap subset differs from the prepared subset",
        )

    by_model = {}
    for model, frame in predictions.items():
        require(
            set(frame["image_id"]) == image_ids and len(frame) == len(image_ids),
            f"Baseline prediction IDs differ for {model}",
        )
        by_model[model] = frame.set_index("image_id").to_dict("index")

    evaluation = config["evaluation"]
    _, counts, fractions = patch_levels(
        config["data"]["crop_size"], evaluation["patch_size"], evaluation["mask_percentages"]
    )
    synsets = manifest.set_index("image_id")["synset"].to_dict()
    observed = defaultdict(dict)
    endpoints = {}
    excluded = {
        (row["model"], row["image_id"], row["method"])
        for row in study["excluded_maps"]
    }
    fields = ["model", "image_id", "mode", "condition", "fill", "method", "seed"]
    for key, frame in tables["curves"].groupby(fields, dropna=False, sort=False):
        model, image_id, mode, condition, fill, method, seed = key
        case = (model, image_id, mode, condition)
        require(fill == FILLS.get((condition, mode)), f"Wrong replacement fill for {case}")
        require(image_id in image_ids, f"Unexpected image {image_id}")
        require(condition != "fill_swap" or image_id in subset, f"Unexpected fill-swap image {image_id}")

        ordered = frame.sort_values("patches_changed")
        require(np.array_equal(ordered["patches_changed"], counts), f"Invalid patch levels for {case}")
        require(
            np.allclose(ordered["fraction_changed"], fractions, rtol=0, atol=1e-12),
            f"Incorrect actual patch fractions for {case}",
        )
        baseline = by_model[model][image_id]
        require(
            ordered["target_index"].eq(baseline["original_top1_index"]).all(),
            f"Target class changed for {case}",
        )
        require(
            ordered["synset"].eq(synsets[image_id]).all()
            and ordered["device"].eq(study["devices"][model]["device"]).all(),
            f"Class or device provenance differs for {case}",
        )
        probabilities = ordered["probability"].to_numpy(dtype=float)
        auc = trapezoid_auc(fractions, probabilities.tolist())
        original, replacement = (
            (probabilities[0], probabilities[-1])
            if mode == "deletion" else (probabilities[-1], probabilities[0])
        )
        anchors = {
            (model, image_id, "original"): original,
            (model, image_id, fill): replacement,
        }
        for anchor, value in anchors.items():
            previous = endpoints.setdefault(anchor, value)
            close(value, previous, f"Endpoint differs across curves for {anchor}")

        if ordered.iloc[0]["device"] == baseline["device"]:
            close(
                original, baseline["original_top1_probability"],
                f"Unmasked probability differs from baseline for {case}", tolerance=0.0005,
            )

        channel = (method, None if pd.isna(seed) else int(seed))
        require(channel not in observed[case], f"Duplicate curve for {case} and {channel}")
        observed[case][channel] = auc

    expected_cases = {
        (model, image_id, mode, condition)
        for model in predictions
        for mode in ("deletion", "insertion")
        for condition, ids in (("primary", image_ids), ("fill_swap", subset))
        for image_id in ids
    }
    require(set(observed) == expected_cases, "Some model, image, or condition curves are missing")
    seeds = evaluation["random_seeds"]
    expected_metrics = {}

    for case, channels in observed.items():
        model, image_id, mode, _ = case
        usable = {
            method for method in METHOD_PAIRS[model]
            if (model, image_id, method) not in excluded
        }
        expected_channels = (
            {("center_first", None)}
            | {("random", seed) for seed in seeds}
            | {(method, None) for method in usable}
        )
        require(set(channels) == expected_channels, f"Missing or unexpected controls or maps for {case}")
        random_auc = mean(channels[("random", seed)] for seed in seeds)
        center_auc = channels[("center_first", None)]
        for method in usable:
            expected_metrics[(*case, method)] = (channels[(method, None)], random_auc, center_auc)

    keys = set()
    for row in tables["metrics"].to_dict("records"):
        key = (row["model"], row["image_id"], row["mode"], row["condition"], row["method"])
        require(key in expected_metrics and key not in keys, f"Unexpected or duplicate AUC row {key}")
        keys.add(key)
        auc, random_auc, center_auc = expected_metrics[key]
        sign = -1 if row["mode"] == "deletion" else 1
        for field, expected in (
            ("auc", auc), ("random_auc", random_auc), ("center_auc", center_auc),
            ("advantage_over_random", sign * (auc - random_auc)),
            ("advantage_over_center", sign * (auc - center_auc)),
        ):
            close(row[field], expected, f"{field} differs for {key}")
    require(keys == set(expected_metrics), "Some calculated image-level AUC rows are missing")
    return expected_metrics, expected_cases


def audit_pairs(evidence, tables, config, metrics, cases):
    study = evidence.study
    contrast = study["primary_contrast"]
    expected_pairs = {}
    for case in cases:
        model, _, mode, _ = case
        reference, candidate = METHOD_PAIRS[model]
        if model == contrast["model"]:
            reference, candidate = contrast["reference"], contrast["candidate"]
        a = metrics.get((*case, candidate))
        b = metrics.get((*case, reference))
        if a is not None and b is not None:
            expected_pairs[case] = (candidate, reference, a[0], b[0])

    actual = {}
    summaries = defaultdict(list)
    for row in tables["pairs"].to_dict("records"):
        case = (row["model"], row["image_id"], row["mode"], row["condition"])
        require(case in expected_pairs and case not in actual, f"Unexpected pair {case}")
        candidate, reference, a, b = expected_pairs[case]
        require((row["candidate"], row["reference"]) == (candidate, reference), f"Wrong pair for {case}")
        close(row["candidate_auc"], a, f"Candidate AUC differs for {case}")
        close(row["reference_auc"], b, f"Reference AUC differs for {case}")
        delta = a - b
        advantage = -delta if row["mode"] == "deletion" else delta
        close(row["candidate_minus_reference_auc"], delta, f"Wrong subtraction for {case}")
        close(row["candidate_advantage"], advantage, f"Wrong advantage direction for {case}")
        actual[case] = advantage
        group = (row["model"], row["mode"], row["condition"], candidate, reference)
        summaries[group].append((row["synset"], advantage))

    require(set(actual) == set(expected_pairs), "Some same-image method pairs are missing")
    config_eval = config["evaluation"]
    seen = set()
    for summary in tables["paired_summary"].to_dict("records"):
        group = tuple(summary[field] for field in ("model", "mode", "condition", "candidate", "reference"))
        require(group in summaries and group not in seen, f"Unexpected paired summary {group}")
        seen.add(group)
        values = summaries[group]
        require(len(values) == summary["paired_images"], f"Incorrect paired count for {group}")
        close(summary["mean"], mean(value for _, value in values), f"Incorrect mean for {group}")
        low, high = bootstrap_interval(
            values, config_eval["bootstrap_replicates"], config_eval["confidence_level"], config["seed"]
        )
        if low is None:
            require(pd.isna(summary["ci_low"]) and pd.isna(summary["ci_high"]), f"Unexpected interval {group}")
        else:
            close(summary["ci_low"], low, f"Incorrect lower interval bound for {group}")
            close(summary["ci_high"], high, f"Incorrect upper interval bound for {group}")
    require(seen == set(summaries), "Some paired summaries are missing")

    expected_sensitivity = {
        (model, image_id, mode): (actual[(model, image_id, mode, "primary")], advantage)
        for (model, image_id, mode, condition), advantage in actual.items()
        if condition == "fill_swap" and (model, image_id, mode, "primary") in actual
    }
    sensitivity = tables.get("sensitivity", pd.DataFrame())
    seen = set()
    for row in sensitivity.to_dict("records"):
        key = (row["model"], row["image_id"], row["mode"])
        require(key in expected_sensitivity and key not in seen, f"Unexpected fill-swap pair {key}")
        seen.add(key)
        original, swapped = expected_sensitivity[key]
        close(row["primary_advantage"], original, f"Primary fill advantage differs for {key}")
        close(row["swapped_fill_advantage"], swapped, f"Swapped fill advantage differs for {key}")
        close(row["advantage_change"], swapped - original, f"Wrong fill-swap change for {key}")
        expected_reversal = int(row["primary_advantage"] * row["swapped_fill_advantage"] < 0)
        require(row["winner_reversed"] == expected_reversal, f"Wrong fill-swap reversal flag for {key}")
    require(seen == set(expected_sensitivity), "Some matched fill-swap comparisons are missing")
    return len(actual), len(seen)


def curve_plot(frame, mode):
    figure = go.Figure()
    random = frame[frame["method"] == "random"]
    if not random.empty:
        averages = random.groupby(["fraction_changed", "seed"])["probability"].mean().unstack()
        x = 100 * averages.index.to_numpy()
        figure.add_scatter(x=x, y=averages.min(axis=1), mode="lines",
                           line={"width": 0}, showlegend=False, hoverinfo="skip")
        figure.add_scatter(x=x, y=averages.max(axis=1), mode="lines",
                           line={"width": 0}, fill="tonexty", name="Random-order range",
                           fillcolor="rgba(100,116,139,0.18)")
        figure.add_scatter(x=x, y=averages.mean(axis=1), mode="lines",
                           line={"color": "#64748B", "dash": "dash"}, name="Random mean")

    colors = {
        "grad_cam": "#16766E", "grad_cam_plus_plus": "#B45309",
        "raw_attention": "#16766E", "attention_rollout": "#B45309",
        "center_first": "#5B52A4",
    }
    for method, rows in frame[frame["method"] != "random"].groupby("method", sort=False):
        series = rows.groupby("fraction_changed")["probability"].mean()
        figure.add_scatter(
            x=100 * series.index.to_numpy(), y=series, mode="lines+markers",
            line={"color": colors[method], "width": 2}, name=METHOD_NAMES.get(method, "Center-first"),
        )
    figure.update_layout(
        height=470, xaxis_title="Percent masked" if mode == "deletion" else "Percent restored",
        yaxis_title="Original target probability", yaxis={"range": [0, 1], "tickformat": ".0%"},
        margin={"l": 55, "r": 15, "t": 15, "b": 110},
        legend={"orientation": "h", "x": 0, "y": -0.26, "yanchor": "top"},
    )
    return figure

"""Align saved benchmark evidence for a single classifier comparison."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ai375.config import sha256_file


@dataclass(frozen=True)
class BenchmarkView:
    pairs: pd.DataFrame
    curves: pd.DataFrame
    scores: pd.DataFrame
    summary: pd.Series
    controls: pd.DataFrame


def read_source_tables(study_path, manifest_dir, manifest_sha256):
    """Find the exact manifest recorded by the study."""
    manifest_path = next(
        (path for path in sorted(manifest_dir.glob("*.csv"))
         if sha256_file(path) == manifest_sha256),
        None,
    )
    if manifest_path is None:
        raise ValueError("Could not find the manifest whose checksum matches this benchmark run.")

    ids = {"image_id": str, "synset": str}
    manifest = pd.read_csv(manifest_path, dtype=ids)
    if manifest["image_id"].duplicated().any():
        raise ValueError("The saved benchmark manifest contains duplicate image IDs.")

    scores = pd.read_csv(
        study_path.parent / "image_auc.csv",
        dtype={**ids, "target_index": "int64"},
    )
    return manifest, scores


def choose_rows(frame, model, mode, condition=None):
    selection = frame["model"].eq(model) & frame["mode"].eq(mode)
    if condition is not None:
        selection &= frame["condition"].eq(condition)
    return frame.loc[selection].copy()


def check_advantage(pairs, mode):
    if mode not in {"deletion", "insertion"}:
        raise ValueError(f"Unknown masking mode: {mode}")
    columns = ["candidate_auc", "reference_auc", "candidate_minus_reference_auc", "candidate_advantage"]
    candidate, reference, saved_raw, saved_advantage = pairs[columns].to_numpy(dtype=float).T
    raw = candidate - reference
    expected = -raw if mode == "deletion" else raw

    if not np.allclose(raw, saved_raw, rtol=0, atol=1e-9):
        raise ValueError("Saved AUC subtraction does not match the two method AUCs.")
    if not np.allclose(expected, saved_advantage, rtol=0, atol=1e-9):
        raise ValueError("Saved candidate advantage does not match the experiment direction.")


def check_curve_orders(curves, methods, seeds):
    """Check that every image has the same steps and expected random orders."""
    expected_methods = set(methods) | {"random", "center_first"}
    if set(curves["method"]) != expected_methods:
        raise ValueError("The selected curves do not contain both methods and both controls.")

    seed_labels = {int(seed) for seed in seeds}
    random = curves["method"].eq("random")
    random_seeds = pd.to_numeric(curves.loc[random, "seed"], errors="raise")
    if set(random_seeds) != seed_labels:
        raise ValueError("Saved random orders differ from the recorded seeds.")

    order = curves["method"].copy()
    order.loc[random] = random_seeds.astype("int64").map(lambda seed: f"random:{seed}")
    keys = curves.assign(order=order)
    if keys.duplicated(["image_id", "order", "patches_changed"]).any():
        raise ValueError("A saved curve repeats a patch step for the same image and order.")

    steps = keys[["patches_changed", "fraction_changed"]].drop_duplicates().sort_values("patches_changed")
    fractions = steps["fraction_changed"].to_numpy(dtype=float)
    if (
        len(steps) < 2
        or steps["patches_changed"].duplicated().any()
        or not np.isfinite(fractions).all()
        or not np.isclose(fractions[0], 0)
        or not np.isclose(fractions[-1], 1)
        or np.any(np.diff(fractions) <= 0)
    ):
        raise ValueError("Saved curves have inconsistent masking-step coordinates.")

    counts = keys.groupby(["image_id", "order"], sort=False).size()
    orders_per_image = len(methods) + 1 + len(seed_labels)
    if not counts.eq(len(steps)).all() or not counts.groupby(level=0).size().eq(orders_per_image).all():
        raise ValueError("At least one image is missing a measured step or random order.")

    probabilities = curves["probability"].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Saved curves contain an invalid probability.")


def build_view(tables, scores, manifest, seeds, model, mode, condition):
    pairs = choose_rows(tables["pairs"], model, mode, condition)
    summary = choose_rows(tables["paired_summary"], model, mode, condition)
    if pairs.empty or len(summary) != 1:
        raise ValueError("The selected protocol needs one saved summary and a nonempty image cohort.")
    if pairs["image_id"].duplicated().any():
        raise ValueError("The selected protocol repeats an image pair.")

    scope = pairs[["candidate", "reference", "fill"]].drop_duplicates()
    if len(scope) != 1:
        raise ValueError("The selected protocol mixes method comparisons or replacement fills.")
    candidate, reference, fill = scope.iloc[0]
    estimate = summary.iloc[0]
    if (
        int(estimate["paired_images"]) != len(pairs)
        or estimate["candidate"] != candidate
        or estimate["reference"] != reference
    ):
        raise ValueError("The saved interval and the per-image pairs belong to different comparisons.")

    check_advantage(pairs, mode)
    if not np.isclose(pairs["candidate_advantage"].mean(), float(estimate["mean"]), rtol=0, atol=1e-8):
        raise ValueError("The saved mean does not match the image-level advantages.")

    indexed = pairs.set_index("image_id")
    auc_rows = choose_rows(scores, model, mode, condition)
    auc_rows = auc_rows[auc_rows["image_id"].isin(indexed.index)].copy()
    methods = (candidate, reference)
    if set(auc_rows["method"]) != set(methods):
        raise ValueError("The saved AUC rows do not match the paired methods.")

    method_tables = []
    for method, auc_column in ((candidate, "candidate_auc"), (reference, "reference_auc")):
        method_rows = auc_rows[auc_rows["method"].eq(method)].set_index("image_id")
        if method_rows.index.has_duplicates or set(method_rows.index) != set(indexed.index):
            raise ValueError(f"{method} does not have exactly one AUC row per paired image.")
        method_rows = method_rows.reindex(indexed.index)
        if not method_rows["synset"].eq(indexed["synset"]).all() or not method_rows["fill"].eq(fill).all():
            raise ValueError("A per-image AUC row uses a different class or replacement fill.")
        if not np.allclose(method_rows["auc"], indexed[auc_column], rtol=0, atol=1e-9):
            raise ValueError("A per-image method AUC differs from the paired AUC record.")
        method_tables.append(method_rows)

    first, second = method_tables
    for field in ("target_index", "target_label", "device"):
        if first[field].isna().any() or not first[field].eq(second[field]).all():
            raise ValueError(f"The paired methods use different {field} values.")

    for field in ("target_index", "target_label", "device"):
        indexed[field] = first[field]

    curves = choose_rows(tables["curves"], model, mode, condition)
    curves = curves[curves["image_id"].isin(indexed.index)].copy()
    if set(curves["image_id"]) != set(indexed.index):
        raise ValueError("Some paired images have no saved probability curves.")
    for field in ("target_index", "target_label", "synset", "fill", "device"):
        expected = curves["image_id"].map(indexed[field])
        if not curves[field].eq(expected).all():
            raise ValueError(f"A saved curve disagrees with its paired case on {field}.")
    check_curve_orders(curves, methods, seeds)

    pairs = indexed.reset_index().merge(
        manifest[["image_id", "synset", "label", "relative_path"]],
        on=["image_id", "synset"], how="left", validate="one_to_one",
    )
    if pairs[["label", "relative_path"]].isna().any().any():
        raise ValueError("An image ID or true class is missing from the verified manifest.")

    controls = choose_rows(tables["control_summary"], model, mode, condition)
    if not controls.empty and not controls["paired_images"].eq(len(pairs)).all():
        raise ValueError("The control intervals and paired comparison have different cohort sizes.")
    return BenchmarkView(pairs, curves, auc_rows, estimate, controls)

"""Select benchmark cases using explicit, reproducible rules."""

import pandas as pd


PARACHUTE_ID = "f3b4836802596046d143"
RULE_NAMES = {
    "incorrect": "Incorrect prediction",
    "below_random": "Below random",
    "below_center": "Below center-first",
    "disagreement": "Largest AUC disagreement",
    "parachute": "Reviewed parachute case",
}
RULE_DETAILS = {
    "incorrect": (
        "Keep images whose original top prediction differs from the dataset label. "
        "Rank by original probability of that prediction, highest first."
    ),
    "below_random": (
        "Keep images where at least one method has negative advantage over random. "
        "Rank by the lower of the two saved method advantages, most negative first."
    ),
    "below_center": (
        "Keep images where at least one method has negative advantage over center-first. "
        "Rank by the lower of the two saved method advantages, most negative first."
    ),
    "disagreement": (
        "Rank the paired images by the absolute difference between the two saved method AUCs, "
        "largest first."
    ),
    "parachute": "Open the previously reviewed parachute image by its saved benchmark ID.",
}


def case_rows(view, manifest, mode):
    """Attach true class IDs and saved original-image probabilities."""
    truth = manifest[["image_id", "imagenet_index"]]
    cases = view.pairs.merge(truth, on="image_id", how="left", validate="one_to_one")
    if cases["imagenet_index"].isna().any():
        raise ValueError("A paired image is missing its true class index.")

    original_column = "start_probability" if mode == "deletion" else "end_probability"
    reference = view.summary["reference"]
    originals = view.scores.loc[
        view.scores["method"].eq(reference), ["image_id", original_column],
    ].rename(columns={original_column: "original_probability"})
    cases = cases.merge(originals, on="image_id", how="left", validate="one_to_one")
    if cases["original_probability"].isna().any():
        raise ValueError("A paired image is missing its saved original probability.")
    cases["correct"] = cases["target_index"].eq(cases["imagenet_index"])
    return cases


def select_cases(cases, scores, rule):
    """Return the eligible rows in display order with stable tie-breaking."""
    if rule not in RULE_NAMES:
        raise ValueError(f"Unknown case-selection rule: {rule}")

    if rule == "incorrect":
        selected = cases.loc[~cases["correct"]].copy()
        selected["rule_value"] = selected["original_probability"]
        ascending = False
    elif rule in {"below_random", "below_center"}:
        control = "random" if rule == "below_random" else "center"
        source = f"advantage_over_{control}"
        ordered = scores[["image_id", "method", source]].sort_values(
            [source, "image_id", "method"],
        ).drop_duplicates("image_id")
        eligible = ordered.loc[ordered[source].lt(0)].rename(
            columns={"method": "rule_method", source: "rule_value"},
        )
        selected = cases.merge(eligible, on="image_id", how="inner", validate="one_to_one")
        ascending = True
    elif rule == "disagreement":
        selected = cases.copy()
        selected["rule_value"] = selected["candidate_minus_reference_auc"].abs()
        ascending = False
    else:
        selected = cases.loc[cases["image_id"].eq(PARACHUTE_ID)].copy()
        selected["rule_value"] = 0.0
        ascending = True

    selected = selected.sort_values(["rule_value", "image_id"], ascending=[ascending, True])
    return selected.assign(rule_rank=range(1, len(selected) + 1)).reset_index(drop=True)

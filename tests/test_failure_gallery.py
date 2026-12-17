"""Check the declared failure-gallery rules on small paired examples."""

import pandas as pd

from app.services.failure_gallery import PARACHUTE_ID, select_cases


def examples():
    cases = pd.DataFrame({
        "image_id": ["b", "a", PARACHUTE_ID],
        "correct": [False, False, True],
        "original_probability": [0.75, 0.75, 0.99],
        "candidate_minus_reference_auc": [-0.3, 0.3, 0.05],
    })
    scores = pd.DataFrame({
        "image_id": ["b", "a", "a", PARACHUTE_ID],
        "method": ["first", "first", "second", "first"],
        "advantage_over_random": [0.0, -0.04, -0.08, 0.1],
        "advantage_over_center": [0.10, 0.2, -0.02, -0.2],
    })
    return cases, scores


def test_incorrect_and_disagreement_ties_use_image_id():
    cases, scores = examples()
    assert select_cases(cases, scores, "incorrect")["image_id"].tolist() == ["a", "b"]
    assert select_cases(cases, scores, "disagreement")["image_id"].tolist() == ["a", "b", PARACHUTE_ID]


def test_control_selection_uses_the_worst_negative_method_per_image():
    cases, scores = examples()
    selected = select_cases(cases, scores, "below_random")
    assert selected["image_id"].tolist() == ["a"]
    assert selected["rule_method"].tolist() == ["second"]
    assert selected["rule_value"].tolist() == [-0.08]
    assert select_cases(cases, scores, "below_center")["image_id"].tolist() == [PARACHUTE_ID, "a"]


def test_reviewed_case_uses_the_recorded_id():
    cases, scores = examples()
    assert select_cases(cases, scores, "parachute")["image_id"].tolist() == [PARACHUTE_ID]

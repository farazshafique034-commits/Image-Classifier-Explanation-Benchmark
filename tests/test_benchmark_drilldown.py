"""Check that the dashboard preserves the benchmark evidence contract."""

import pandas as pd
import pytest

from app.services.benchmark_drilldown import check_advantage, check_curve_orders


@pytest.mark.parametrize("mode,expected", [("deletion", -0.1), ("insertion", 0.1)])
def test_saved_advantage_has_the_correct_direction(mode, expected):
    rows = pd.DataFrame({
        "candidate_auc": [0.4], "reference_auc": [0.3],
        "candidate_minus_reference_auc": [0.1], "candidate_advantage": [expected],
    })
    check_advantage(rows, mode)
    with pytest.raises(ValueError, match="experiment direction"):
        check_advantage(rows.assign(candidate_advantage=-expected), mode)


def example_curves():
    rows = []
    for image in ("a", "b"):
        for method, seed in (("first", None), ("second", None), ("center_first", None), ("random", 375)):
            for count, fraction in ((0, 0.0), (4, 1.0)):
                rows.append({
                    "image_id": image, "method": method, "seed": seed,
                    "patches_changed": count, "fraction_changed": fraction, "probability": 0.5,
                })
    return pd.DataFrame(rows)


def test_all_images_have_complete_orders():
    curves = example_curves()
    check_curve_orders(curves, ("first", "second"), [375])
    with pytest.raises(ValueError, match="missing"):
        check_curve_orders(curves.iloc[:-1], ("first", "second"), [375])


def test_a_duplicate_random_step_is_rejected():
    curves = example_curves()
    with pytest.raises(ValueError, match="repeats"):
        check_curve_orders(pd.concat([curves, curves.iloc[[-1]]]), ("first", "second"), [375])

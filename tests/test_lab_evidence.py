"""Check current and earlier A/B manifest formats."""

import json

import pytest

from app.services.lab_evidence import load_evidence


def example_row():
    return {
        "image_sha256": "a" * 64, "case_target": "sample", "target_index": 1,
        "fill": "development_mean_rgb", "radius_in_patches": 0,
        "patch_size_px": 16, "patches_per_region": 1, "patches_in_overlap": 0,
        "a_row": 1, "a_column": 2, "b_row": 3, "b_column": 4,
    }


def write_summary(path, **fields):
    (path / "summary.json").write_text(
        json.dumps({"schema_version": 2, **fields}), encoding="utf-8",
    )


def test_exact_area_and_coverage(tmp_path):
    write_summary(tmp_path, rows=[example_row()], scoring_grid_side=14)
    evidence = load_evidence(tmp_path)
    assert evidence["pixel_area"] == 256
    assert evidence["coverage"] == pytest.approx(1 / 196)


def test_earlier_runs_keep_area_without_assuming_grid_size(tmp_path):
    write_summary(tmp_path, rows=[example_row()])
    evidence = load_evidence(tmp_path)
    assert evidence["pixel_area"] == 256
    assert evidence["coverage"] is None


def test_rows_cannot_mix_targets(tmp_path):
    first = example_row()
    write_summary(tmp_path, rows=[first, {**first, "target_index": 2}])
    with pytest.raises(ValueError, match="different A/B comparisons"):
        load_evidence(tmp_path)

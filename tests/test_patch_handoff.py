"""Check patch identity, handoff validation, and classifier provenance."""

import numpy as np
from PIL import Image
import pytest

from app.services.patch_handoff import (
    case_context, make_handoff, patch_position, scoring_checkpoints, validate_handoff,
)
from app.services.relief_picker import split_selection
from app.services.saliency_relief import make_relief


@pytest.fixture
def case():
    return {
        "image_hash": "a" * 64,
        "crop": Image.new("RGB", (224, 224), "#314253"),
        "model": "resnet50", "checkpoint": "case_checkpoint", "device": "mps",
        "target_index": 574, "method": "grad_cam", "patch_size": 16,
    }


def test_handoff_preserves_exact_edge_coordinates(case):
    case_id, side = case_context(case, 16)
    packet = make_handoff(case_id, side, (1, 14), (14, 1))
    assert side == 14
    assert validate_handoff(packet, case_id, side) == packet
    assert packet["a"] == (1, 14)
    assert packet["b"] == (14, 1)


@pytest.mark.parametrize("point", [(0, 2), (2, 15), (2.5, 2), (True, 2), "2,2"])
def test_invalid_coordinates_are_rejected(point):
    assert patch_position(point, 14) is None


@pytest.mark.parametrize("field,replacement", [
    ("target_index", 900), ("checkpoint", "new_checkpoint"), ("device", "cpu"),
    ("method", "grad_cam_plus_plus"), ("image_hash", "b" * 64),
    ("crop", Image.new("RGB", (224, 224), "#415263")),
])
def test_handoff_is_rejected_after_the_case_changes(case, field, replacement):
    case_id, side = case_context(case, 16)
    packet = make_handoff(case_id, side, (1, 1), (2, 2))
    updated, updated_side = case_context({**case, field: replacement}, 16)
    with pytest.raises(ValueError, match="different explanation case"):
        validate_handoff(packet, updated, updated_side)


def test_patch_size_change_and_duplicate_pair_are_rejected(case):
    with pytest.raises(ValueError, match="patch size changed"):
        case_context(case, 8)
    case_id, side = case_context(case, 16)
    with pytest.raises(ValueError, match="two different"):
        make_handoff(case_id, side, (4, 5), (4, 5))


def test_live_scoring_uses_the_checkpoint_from_explain(case):
    models = {
        "resnet50": {"checkpoint": "current_config_checkpoint"},
        "deit_small": {"checkpoint": "deit_config_checkpoint"},
    }
    assert scoring_checkpoints(case, ("resnet50", "deit_small"), models) == (
        ("resnet50", "case_checkpoint"),
        ("deit_small", "deit_config_checkpoint"),
    )


def test_picker_preserves_geometry_when_the_highlight_moves(case):
    grid = np.arange(196).reshape(14, 14)
    first = make_relief(case["crop"], grid, (14, 14), (1, 1), show_image=False)
    second = make_relief(case["crop"], grid, (14, 14), (8, 11), show_image=False)

    first_base, first_marker = split_selection(first)
    second_base, second_marker = split_selection(second)

    assert first_base.to_json() == second_base.to_json()
    assert first_marker["dot"]["customdata"][0][:2] == [1, 1]
    assert second_marker["dot"]["customdata"][0][:2] == [8, 11]
    assert second_marker["border"]["x"] == [160, 176, 176, 160, 160]
    assert list(second.data[-1].x) == [168]

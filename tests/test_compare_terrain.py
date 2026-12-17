"""Check comparison statistics and shared terrain coordinates."""

import numpy as np
import pytest

from app.services.compare_terrain import agreement, scoring_grid, terrain_figure


def test_identical_and_reversed_orders():
    values = np.arange(4, dtype=float).reshape(2, 2)
    forward = [3, 2, 1, 0]
    reverse = [0, 1, 2, 3]
    same = agreement(values, values, forward, forward, top_count=2)
    flipped = agreement(values, 3 - values, forward, reverse, top_count=2)
    assert same["spearman"] == pytest.approx(1)
    assert same["shared"] == 2
    assert flipped["spearman"] == pytest.approx(-1)
    assert flipped["shared"] == 0


def test_flat_map_reports_undefined_agreement():
    flat = np.zeros((2, 2))
    values = np.arange(4, dtype=float).reshape(2, 2)
    result = agreement(flat, values, [], [3, 2, 1, 0])
    assert result["spearman"] is None
    assert result["shared"] is None


def test_rejects_wrong_grid_and_duplicate_indices():
    with pytest.raises(ValueError, match="scoring grid"):
        scoring_grid(np.ones((3, 3)), (2, 2))
    values = np.arange(4).reshape(2, 2)
    with pytest.raises(ValueError, match="patch order"):
        agreement(values, values, [3, 3, 1, 0], [3, 2, 1, 0])


def test_both_terrains_share_coordinates_and_initial_camera():
    values = np.arange(4, dtype=float).reshape(2, 2)
    figure = terrain_figure(values, values * 20, (224, 224), ("Left", "Right"), "Magma", None)
    assert list(figure.data[0].x) == [56, 168]
    assert list(figure.data[0].x) == list(figure.data[1].x)
    assert list(figure.data[0].y) == list(figure.data[1].y)
    assert list(figure.layout.scene.yaxis.range) == [224, 0]
    assert list(figure.layout.scene2.yaxis.range) == [224, 0]
    assert figure.layout.scene.camera.to_plotly_json() == figure.layout.scene2.camera.to_plotly_json()
    np.testing.assert_allclose(figure.data[0].z, figure.data[1].z)
    np.testing.assert_array_equal(values, np.arange(4).reshape(2, 2))

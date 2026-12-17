"""Check relief coordinates and display values with small synthetic maps."""

import numpy as np
from PIL import Image
import pytest

from app.services.saliency_relief import MODES, make_relief


@pytest.mark.parametrize("mode", MODES)
def test_scoring_patch_aligns_with_native_map_in_all_modes(mode):
    crop = Image.new("RGB", (224, 224))
    native = np.arange(49, dtype=float).reshape(7, 7)
    original = native.copy()

    figure = make_relief(crop, native, (14, 14), (8, 11), mode=mode, show_image=False)
    traces = {trace.name: trace for trace in figure.data}
    outline = traces["Selected scoring patch"]
    marker = traces["Selected display cell"]

    assert mode in traces
    assert list(outline.x) == [160, 176, 176, 160, 160]
    assert list(outline.y) == [112, 112, 128, 128, 112]
    assert list(marker.x) == [176]
    assert list(marker.y) == [112]
    assert marker.z[0] == pytest.approx(26 / 48)
    assert list(marker.customdata[0]) == [4, 6, 26, 23]
    assert list(figure.layout.scene.yaxis.range) == [224, 0]
    np.testing.assert_array_equal(native, original)


def test_height_control_changes_aspect_and_keeps_sample_values():
    crop = Image.new("RGB", (48, 32))
    values = np.array([[0.2, 0.5], [0.7, 0.9]])
    standard = make_relief(crop, values, (2, 2), (1, 1), show_image=False)
    taller = make_relief(crop, values, (2, 2), (1, 1), gain=1.5, show_image=False)

    np.testing.assert_allclose(standard.data[-1].z, taller.data[-1].z)
    assert taller.layout.scene.aspectratio.z == pytest.approx(
        1.5 * standard.layout.scene.aspectratio.z,
    )


def test_scoring_order_drives_ranks_and_top_down_uses_crop_axes():
    crop = Image.new("RGB", (48, 32), "#102030")
    values = np.array([[0.2, 0.5], [0.5, 0.9]])
    figure = make_relief(
        crop, values, (2, 2), (2, 1), order=[3, 2, 1, 0], camera="Top down",
    )

    floor = figure.data[0]
    assert floor.name == "Model crop"
    assert floor.facecolor[0] == "rgb(16,32,48)"
    assert figure.layout.scene.camera.projection.type == "orthographic"
    assert list(figure.layout.scene.xaxis.range) == [0, 48]
    assert list(figure.layout.scene.yaxis.range) == [32, 0]
    assert list(figure.data[-1].customdata[0]) == [2, 1, 0.5, 2]


def test_flat_map_has_no_positive_towers():
    figure = make_relief(
        Image.new("RGB", (32, 32)), np.ones((2, 2)), (2, 2), (1, 2),
        mode="Patch towers", show_image=False,
    )
    traces = {trace.name: trace for trace in figure.data}
    assert "Patch towers" not in traces
    assert "All cells tied" in traces["Grid samples"].hovertemplate
    np.testing.assert_array_equal(traces["Grid samples"].z, np.zeros(4))


def test_nonfinite_map_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        make_relief(
            Image.new("RGB", (32, 32)), np.array([[0, np.nan], [0, 1]]), (2, 2), (1, 1),
        )

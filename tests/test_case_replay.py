"""Check exact image endpoints and alignment with the terrain mask."""

import numpy as np
from PIL import Image
import pytest

from app.services.case_replay import build_frames


@pytest.mark.parametrize("mode", ("deletion", "insertion"))
def test_exact_endpoints_and_ranked_patch_location(mode):
    original = Image.new("RGB", (4, 4), (200, 10, 20))
    fill = Image.new("RGB", (4, 4), (20, 30, 180))
    expected_start, expected_end = (original, fill) if mode == "deletion" else (fill, original)

    frames, masks = build_frames(
        original, fill, 2, np.array([3, 0, 2, 1]), [0, 1, 4], mode,
    )

    assert frames[0].tobytes() == expected_start.tobytes()
    assert frames[-1].tobytes() == expected_end.tobytes()
    assert frames[1].getpixel((2, 2)) == expected_end.getpixel((2, 2))
    assert frames[1].getpixel((1, 1)) == expected_start.getpixel((1, 1))
    assert bool(masks[1][1, 1]) is (mode == "insertion")
    assert bool(masks[1][0, 0]) is (mode == "deletion")


@pytest.mark.parametrize("ranking", ([0, 0, 2, 3], [0, 1, 2, 4], [0.0, 1.0, 2.0, 3.0]))
def test_rejects_incorrect_patch_ranking(ranking):
    crop = Image.new("RGB", (4, 4))
    with pytest.raises(ValueError, match="ranking"):
        build_frames(crop, crop, 2, ranking, [0, 1, 4], "deletion")


@pytest.mark.parametrize("counts", ([1, 4], [0, 1, 3], [0, 1, 1, 4]))
def test_rejects_incomplete_or_repeated_steps(counts):
    crop = Image.new("RGB", (4, 4))
    with pytest.raises(ValueError, match="steps"):
        build_frames(crop, crop, 2, [0, 1, 2, 3], counts, "deletion")

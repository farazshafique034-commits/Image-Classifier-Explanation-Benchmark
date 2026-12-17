"""Verify the masking, metrics, fingerprints, and resumable runner."""

import numpy as np
import pytest

from ai375.config import stable_hash
from ai375.protocol import mask_patches, trapezoid_auc
from ai375.records import resume_items


def test_masking_the_decisive_patch_lowers_the_toy_score():
    original = np.ones((4, 4, 3), dtype=np.uint8)
    background = np.zeros_like(original)

    def score(image):
        return 0.9 if image[2:, :2].any() else 0.1

    drops = [
        score(original) - score(mask_patches(original, background, 2, [index]))
        for index in range(4)
    ]
    assert drops == pytest.approx([0.0, 0.0, 0.8, 0.0])
    assert np.all(original == 1)


def test_invalid_patch_index_is_rejected():
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Invalid patch index"):
        mask_patches(image, image, 2, [4])


def test_auc_uses_actual_interval_width():
    assert trapezoid_auc([0.0, 0.2, 1.0], [1.0, 0.8, 0.0]) == pytest.approx(0.5)


def test_auc_rejects_repeated_fractions():
    with pytest.raises(ValueError, match="strictly increasing"):
        trapezoid_auc([0.0, 0.5, 0.5], [1.0, 0.7, 0.3])


def test_config_hash_is_stable_and_changes_with_settings():
    assert stable_hash({"seed": 375, "fill": "mean"}) == stable_hash({"fill": "mean", "seed": 375})
    assert stable_hash({"seed": 375}) != stable_hash({"seed": 376})


def test_resume_reuses_finished_items_and_retries_interrupted_item(tmp_path):
    items = [{"id": "first"}, {"id": "second"}]
    settings = {"seed": 375}

    def interrupted(item):
        if item["id"] == "second":
            raise RuntimeError("test interruption")
        return {"score": 1}

    with pytest.raises(RuntimeError, match="test interruption"):
        resume_items(tmp_path, settings, items, interrupted)

    calls = []

    def finish(item):
        calls.append(item["id"])
        return {"score": 2}

    results = resume_items(tmp_path, settings, items, finish)
    assert results == {"first": {"score": 1}, "second": {"score": 2}}
    assert calls == ["second"]

    resume_items(tmp_path, {"seed": 376}, items, finish)
    assert calls == ["second", "first", "second"]


def test_resume_recomputes_an_invalid_record(tmp_path):
    items = [{"id": "sample"}]
    resume_items(tmp_path, {}, items, lambda item: {"score": 1})
    record = next(tmp_path.glob("*/*.json"))
    record.write_text("{interrupted", encoding="utf-8")

    assert resume_items(tmp_path, {}, items, lambda item: {"score": 2}) == {
        "sample": {"score": 2}
    }

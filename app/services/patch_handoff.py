"""Validate a pair of scoring patches and tie it to one explanation case."""

from collections.abc import Mapping
from hashlib import sha256
from numbers import Integral
from uuid import uuid4

from ai375.config import stable_hash


PENDING_PAIR_KEY = "ai375_pending_lab_patch_pair"
APPLIED_PAIR_KEY = "ai375_applied_lab_patch_pair"


def patch_position(value, side):
    """Return a valid one-based coordinate pair, or None."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return None
    if any(isinstance(item, bool) or not isinstance(item, Integral) for item in value):
        return None
    row, column = map(int, value)
    if not (1 <= row <= side and 1 <= column <= side):
        return None
    return row, column


def case_context(case, patch_size):
    """Return the identity and scoring-grid width of a model crop."""
    crop = case["crop"]
    width, height = crop.size
    if case.get("patch_size", patch_size) != patch_size:
        raise ValueError("The scoring patch size changed. Generate the explanation again.")
    if patch_size < 1 or width < patch_size or width != height or width % patch_size:
        raise ValueError("The crop does not fit the configured square scoring grid.")

    identity = stable_hash({
        "image_sha256": case["image_hash"],
        "crop_rgb_sha256": sha256(crop.convert("RGB").tobytes()).hexdigest(),
        "crop_size": [width, height],
        "patch_size_px": patch_size,
        "model": case["model"],
        "checkpoint": case["checkpoint"],
        "device": case["device"],
        "target_index": int(case["target_index"]),
        "method": case["method"],
    })
    return identity, width // patch_size


def _checked_pair(a, b, side):
    a = patch_position(a, side)
    b = patch_position(b, side)
    if a is None or b is None:
        raise ValueError("Both patches must be inside the scoring grid.")
    if a == b:
        raise ValueError("Choose two different scoring patches.")
    return a, b


def make_handoff(case_id, side, a, b):
    a, b = _checked_pair(a, b, side)
    return {"id": uuid4().hex, "case_id": case_id, "a": a, "b": b}


def validate_handoff(packet, case_id, side):
    if not isinstance(packet, Mapping) or packet.get("case_id") != case_id:
        raise ValueError("The import belongs to a different explanation case.")
    handoff_id = packet.get("id")
    if (
        not isinstance(handoff_id, str)
        or len(handoff_id) != 32
        or any(character not in "0123456789abcdef" for character in handoff_id)
    ):
        raise ValueError("The import identifier is invalid.")
    a, b = _checked_pair(packet.get("a"), packet.get("b"), side)
    return {"id": handoff_id, "case_id": case_id, "a": a, "b": b}


def scoring_checkpoints(case, model_names, configured_models):
    """Use the case checkpoint for its classifier."""
    return tuple(
        (name, case["checkpoint"] if name == case["model"] else configured_models[name]["checkpoint"])
        for name in model_names
    )

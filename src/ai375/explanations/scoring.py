"""Align native explanation maps with a shared image-patch scoring grid."""

import numpy as np
import torch
from torch.nn import functional as F


def prepare_scoring_map(native_map, crop_size: int, patch_size: int) -> dict:
    """Preserve native values, create patch scores, and rank patches deterministically."""
    if not 0 < patch_size <= crop_size or crop_size % patch_size:
        raise ValueError("Patch size must divide the model crop.")

    native = np.asarray(native_map, dtype=np.float32)
    if native.ndim != 2 or native.size == 0 or not np.isfinite(native).all():
        raise ValueError("Expected a nonempty, finite 2D explanation map.")

    grid_side = crop_size // patch_size
    if native.shape == (grid_side, grid_side):
        # Each DeiT token already corresponds to one scoring patch.
        patch_scores = native.copy()
        display = native.repeat(patch_size, axis=0).repeat(patch_size, axis=1)
    else:
        # Align the coarser CNN map to the crop and average within each patch.
        resized = F.interpolate(
            torch.from_numpy(native)[None, None],
            size=(crop_size, crop_size),
            mode="bilinear",
            align_corners=False,
        )
        display = resized[0, 0].numpy()
        patch_scores = F.avg_pool2d(resized, kernel_size=patch_size)[0, 0].numpy()

    flat_scores = patch_scores.ravel()
    flat = np.ptp(flat_scores) == 0
    # Stable sorting breaks equal-score ties in row-major order.
    ranking = (
        np.empty(0, dtype=np.int64)
        if flat else np.argsort(-flat_scores, kind="stable")
    )
    display_range = float(np.ptp(display))
    display_map = (
        (display - display.min()) / display_range
        if display_range else np.zeros_like(display)
    )

    return {
        "native_map": native,
        "patch_scores": patch_scores,
        "display_map": display_map,
        "ranked_patch_indices": ranking,
        "status": "flat" if flat else "ok",
    }

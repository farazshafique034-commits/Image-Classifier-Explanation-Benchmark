"""Shared patch masking and curve calculations."""

import math

import numpy as np


def mask_patches(image, background, patch_size, patch_indices):
    """Replace selected row-major patches on a copy of an H × W × C image."""
    if image.ndim != 3 or image.shape != background.shape or image.dtype != background.dtype:
        raise ValueError("Image and background must have matching H × W × C shape and dtype.")

    height, width = image.shape[:2]
    if patch_size <= 0 or height % patch_size or width % patch_size:
        raise ValueError("Patch size must divide the image height and width.")

    columns = width // patch_size
    patch_count = (height // patch_size) * columns
    output = image.copy()
    for index in patch_indices:
        if not isinstance(index, (int, np.integer)) or not 0 <= index < patch_count:
            raise ValueError(f"Invalid patch index: {index}")
        row, column = divmod(index, columns)
        y, x = row * patch_size, column * patch_size
        output[y:y + patch_size, x:x + patch_size] = background[
            y:y + patch_size, x:x + patch_size
        ]
    return output


def trapezoid_auc(fractions, probabilities):
    """Integrate scores over the actual fraction of changed patches."""
    if len(fractions) != len(probabilities) or len(fractions) < 2:
        raise ValueError("A curve requires at least two paired points.")
    if any(not math.isfinite(value) or not 0 <= value <= 1
           for value in (*fractions, *probabilities)):
        raise ValueError("Fractions and probabilities must be finite values from 0 to 1.")
    if any(right <= left for left, right in zip(fractions, fractions[1:])):
        raise ValueError("Fractions must be strictly increasing.")

    return sum(
        (right - left) * (lower + upper) / 2
        for left, right, lower, upper in zip(
            fractions, fractions[1:], probabilities, probabilities[1:]
        )
    )

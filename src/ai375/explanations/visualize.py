"""Render overlays aligned to the visible model crop."""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


METHOD_NAMES = {
    "grad_cam": "Grad-CAM",
    "grad_cam_plus_plus": "Grad-CAM++",
    "raw_attention": "Raw attention",
    "attention_rollout": "Attention rollout",
}


def heatmap_images(crop, display_map):
    """Return standalone RGB, transparent RGBA, and image overlay."""
    rgb = crop.convert("RGB")
    display = np.asarray(display_map, dtype=np.float32)
    if display.shape != (rgb.height, rgb.width) or not np.isfinite(display).all():
        raise ValueError("The heatmap must match the visible crop.")
    if display.min() < 0 or display.max() > 1:
        raise ValueError("Display values must be between zero and one.")

    colors = plt.get_cmap("magma")(display, bytes=True).copy()
    colors[..., 3] = np.rint(255 * display).astype(np.uint8)
    standalone = Image.fromarray(colors[..., :3])
    transparent = Image.fromarray(colors)

    overlay_colors = colors.copy()
    overlay_colors[..., 3] = np.rint(0.65 * colors[..., 3]).astype(np.uint8)
    overlay = Image.alpha_composite(rgb.convert("RGBA"), Image.fromarray(overlay_colors))
    return standalone, transparent, overlay.convert("RGB")

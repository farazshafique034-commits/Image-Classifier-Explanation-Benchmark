"""Build and score image patches using the same crop shown in the app."""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ai375.device import available_devices
from ai375.evaluation.deletion import random_patch_order, score_images
from ai375.evaluation.faithfulness import normalized_crop, patch_levels
from ai375.protocol import mask_patches, trapezoid_auc
from app.services.models import get_model


FILL_LABELS = {
    "development_mean_rgb": "Development mean color",
    "gaussian_blur": "Gaussian blur",
}


def circular_patches(row, column, radius, side):
    """Return whole patches in a disk centered on a one-based row and column."""
    if not (radius + 1 <= row <= side - radius and radius + 1 <= column <= side - radius):
        raise ValueError("The region must fit entirely inside the image.")
    return [
        (row - 1 + dy) * side + (column - 1 + dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dx * dx + dy * dy <= radius * radius
    ]


def make_fill(crop, fill_name, rgb_mean, blur_radius):
    if fill_name == "gaussian_blur":
        return crop.filter(ImageFilter.GaussianBlur(blur_radius))
    if fill_name == "development_mean_rgb":
        rgb = tuple(np.rint(np.asarray(rgb_mean) * 255).astype(int).tolist())
        return Image.new("RGB", crop.size, color=rgb)
    raise ValueError(f"Unknown replacement fill: {fill_name}")


def masked_image(source, replacement, patch_size, patches):
    pixels = mask_patches(
        np.asarray(source.convert("RGB")),
        np.asarray(replacement.convert("RGB")),
        patch_size,
        patches,
    )
    return Image.fromarray(pixels)


def mark_regions(crop, patch_size, region_a, region_b):
    layer = Image.new("RGBA", crop.size)
    draw = ImageDraw.Draw(layer)
    side = crop.width // patch_size
    for patches, color in ((region_a, (18, 214, 195)), (region_b, (255, 177, 70))):
        for patch in patches:
            row, column = divmod(patch, side)
            x, y = column * patch_size, row * patch_size
            draw.rectangle(
                (x, y, x + patch_size - 1, y + patch_size - 1),
                fill=(*color, 45), outline=(*color, 225), width=1,
            )
    return Image.alpha_composite(crop.convert("RGBA"), layer).convert("RGB")


def score_case_images(images, model, checkpoint, target, requested_device):
    """Score the fixed target on one backend for the whole comparison."""
    devices = available_devices()
    preferred = (
        next(name for name, ready in devices.items() if ready)
        if requested_device == "auto" else requested_device
    )
    fallback = None

    def score(device):
        resource = get_model(model, checkpoint, device)
        with resource.lock:
            arrays = [
                normalized_crop(image, resource.classifier).permute(1, 2, 0).contiguous().numpy()
                for image in images
            ]
            return score_images(resource.classifier.model, arrays, target, device, batch_size=8)

    try:
        return score(preferred), preferred, fallback
    except (RuntimeError, NotImplementedError) as error:
        if preferred == "cpu":
            raise
        fallback = str(error)
    return score("cpu"), "cpu", fallback


def measure_live_curve(crop, fill, ranking, image_hash, model, checkpoint,
                       target, device, mode, evaluation):
    patch_size = evaluation["patch_size"]
    side, counts, fractions = patch_levels(
        crop.width, patch_size, evaluation["mask_percentages"]
    )
    if not np.array_equal(np.sort(ranking), np.arange(side ** 2)):
        raise ValueError("This explanation has no complete patch ranking.")

    start, finish = (crop, fill) if mode == "deletion" else (fill, crop)
    orders = [ranking] + [
        random_patch_order(side ** 2, seed, image_hash)
        for seed in evaluation["random_seeds"]
    ]
    images = [start, finish]
    for order in orders:
        images.extend(
            masked_image(start, finish, patch_size, order[:count])
            for count in counts[1:-1]
        )

    scores, used_device, fallback = score_case_images(images, model, checkpoint, target, device)
    first, last = scores[:2]
    interior_count = len(counts) - 2
    curves = []
    for index in range(len(orders)):
        offset = 2 + index * interior_count
        curves.append([first, *scores[offset:offset + interior_count], last])

    random_values = np.asarray(curves[1:])
    return {
        "counts": counts, "fractions": fractions, "method": curves[0],
        "random_mean": random_values.mean(axis=0),
        "random_low": random_values.min(axis=0),
        "random_high": random_values.max(axis=0),
        "auc": trapezoid_auc(fractions, curves[0]),
        "random_auc": float(np.mean([trapezoid_auc(fractions, row) for row in curves[1:]])),
        "device": used_device, "fallback_reason": fallback,
    }


def evidence_png(annotated, masked_a, masked_b, rows, target_label, fill_label):
    figure, axes = plt.subplots(1, 3, figsize=(10, 4.1))
    try:
        titles = ("Selected regions", "A covered", "B covered")
        for axis, image, title in zip(axes, (annotated, masked_a, masked_b), titles, strict=True):
            axis.imshow(image)
            axis.set_title(title)
            axis.axis("off")
        figure.suptitle(
            f"Fixed target: {target_label}  |  {rows[0]['patches_per_region']} patches each  |  {fill_label}"
        )
        evidence = "\n".join(
            f"{row['model']} [{row['device'].upper()}]  |  Original {row['original_probability']:.2%}"
            f"  |  A {row['a_probability']:.2%} ({row['a_change_pp']:+.2f} pp)"
            f"  |  B {row['b_probability']:.2%} ({row['b_change_pp']:+.2f} pp)"
            for row in rows
        )
        figure.text(0.5, 0.04, evidence, ha="center", va="bottom", fontsize=9)
        figure.tight_layout(rect=(0, 0.16, 1, 0.91))
        output = BytesIO()
        figure.savefig(output, format="png", dpi=160)
        return output.getvalue()
    finally:
        plt.close(figure)

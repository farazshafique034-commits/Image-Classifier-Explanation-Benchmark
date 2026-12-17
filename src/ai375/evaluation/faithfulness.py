"""Evaluate ranked patches with fixed targets and matched controls."""

import hashlib

import numpy as np
from PIL import ImageFilter
import torch
from torchvision.transforms import functional as TF

from ai375.data import load_rgb, model_crop
from ai375.evaluation.deletion import random_patch_order, score_images
from ai375.explanations.attention import deit_attention_maps
from ai375.explanations.cam import grad_cam_pair
from ai375.explanations.scoring import prepare_scoring_map
from ai375.protocol import mask_patches, trapezoid_auc


METHOD_PAIRS = {
    "resnet50": ("grad_cam", "grad_cam_plus_plus"),
    "deit_small": ("raw_attention", "attention_rollout"),
}


def center_first(side):
    """Rank patches by distance to the center, with stable row-major ties."""
    row, column = np.indices((side, side))
    center = (side - 1) / 2
    distance_squared = (row - center) ** 2 + (column - center) ** 2
    return np.argsort(distance_squared.ravel(), kind="stable")


def bootstrap_interval(pairs, count, confidence, seed):
    """Resample image-level differences within each dataset class."""
    groups = {}
    for synset, value in pairs:
        groups.setdefault(synset, []).append(value)
    if not groups or all(len(values) == 1 for values in groups.values()):
        return None, None

    rng = np.random.default_rng(seed)
    totals = np.zeros(count, dtype=np.float64)
    for values in groups.values():
        values = np.asarray(values, dtype=np.float64)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        totals += values[indices].sum(axis=1)

    tail = (1.0 - confidence) / 2.0
    bounds = np.quantile(totals / len(pairs), [tail, 1.0 - tail])
    return float(bounds[0]), float(bounds[1])


def normalized_crop(crop, classifier):
    pixels = TF.pil_to_tensor(crop).float().div_(255.0)
    return TF.normalize(pixels, classifier.mean, classifier.std)


def patch_levels(crop_size, patch_size, percentages):
    side = crop_size // patch_size
    total = side ** 2
    counts = [(total * percentage + 50) // 100 for percentage in percentages]
    if counts[0] != 0 or counts[-1] != total or len(counts) != len(set(counts)):
        raise ValueError("Expected unique perturbation levels from zero to full.")
    return side, counts, [count / total for count in counts]


def scores_for_order(model, start, end, order, counts, patch_size, target, device, batch_size):
    images = [mask_patches(start, end, patch_size, order[:count]) for count in counts[1:-1]]
    return score_images(model, images, target, device, batch_size=batch_size)


def evaluate_image(classifier, item, settings, root, device):
    evaluation = settings["evaluation"]
    image = load_rgb(root / item["relative_path"])
    pixels = f"{image.width}x{image.height}:".encode() + image.tobytes()
    if hashlib.sha256(pixels).hexdigest() != item["rgb_sha256"]:
        raise ValueError(f"Image pixels differ from the frozen manifest for {item['id']}.")

    crop = model_crop(image)
    tensor = normalized_crop(crop, classifier)
    original = tensor.permute(1, 2, 0).contiguous().numpy()

    blurred_crop = crop.filter(ImageFilter.GaussianBlur(evaluation["insertion_blur_radius_px"]))
    blurred = normalized_crop(blurred_crop, classifier).permute(1, 2, 0).contiguous().numpy()
    mean = np.asarray(classifier.mean, dtype=np.float32)
    std = np.asarray(classifier.std, dtype=np.float32)
    mean_fill = (np.asarray(settings["fill_rgb"], dtype=np.float32) - mean) / std
    constant = np.broadcast_to(mean_fill, original.shape)

    side, counts, fractions = patch_levels(
        crop.width, evaluation["patch_size"], evaluation["mask_percentages"]
    )
    target = item["target_index"]
    batch_size = settings["batch_size"]
    original_score, mean_score, blur_score = score_images(
        classifier.model, [original, constant, blurred], target, device, batch_size=batch_size
    )
    difference = abs(original_score - item["baseline_probability"])
    if device == item["baseline_device"] and difference > 0.0005:
        raise ValueError(f"Baseline probability mismatch for {classifier.name}/{item['id']}.")

    inputs = tensor.unsqueeze(0).to(device)
    if classifier.name == "resnet50":
        maps = grad_cam_pair(classifier.model, inputs, target)
    else:
        maps = deit_attention_maps(classifier.model, inputs)

    methods = METHOD_PAIRS[classifier.name]
    ranked_orders = []
    excluded = []
    for method in methods:
        grid = prepare_scoring_map(maps[method], crop.width, evaluation["patch_size"])
        if grid["status"] == "ok":
            ranked_orders.append((method, None, grid["ranked_patch_indices"]))
        else:
            excluded.append({"method": method, "reason": grid["status"]})

    orders = [*ranked_orders, ("center_first", None, center_first(side))]
    orders.extend(
        ("random", seed, random_patch_order(side ** 2, seed, item["id"]))
        for seed in evaluation["random_seeds"]
    )

    fills = {
        "development_mean_rgb": (constant, mean_score),
        "gaussian_blur": (blurred, blur_score),
    }
    conditions = [
        ("primary", "deletion", "development_mean_rgb"),
        ("primary", "insertion", "gaussian_blur"),
    ]
    if item["fill_swap"]:
        conditions.extend([
            ("fill_swap", "deletion", "gaussian_blur"),
            ("fill_swap", "insertion", "development_mean_rgb"),
        ])

    curves = []
    for condition, mode, fill_name in conditions:
        fill, fill_score = fills[fill_name]
        if mode == "deletion":
            start, end = original, fill
            first_probability, last_probability = original_score, fill_score
        else:
            start, end = fill, original
            first_probability, last_probability = fill_score, original_score

        for method, seed, order in orders:
            between = scores_for_order(
                classifier.model, start, end, order, counts,
                evaluation["patch_size"], target, device, batch_size,
            )
            probabilities = [first_probability, *between, last_probability]
            curves.append({
                "condition": condition,
                "mode": mode,
                "fill": fill_name,
                "method": method,
                "seed": seed,
                "probabilities": probabilities,
                "auc": trapezoid_auc(fractions, probabilities),
            })

    return {
        "counts": counts,
        "fractions": fractions,
        "curves": curves,
        "excluded": excluded,
        "original_probability": original_score,
        "development_mean_probability": mean_score,
        "blurred_probability": blur_score,
        "absolute_baseline_difference": difference,
    }


def verify_curve_protocol():
    """Check that removing or restoring a decisive patch has the expected effect."""
    image = np.ones((4, 4, 3), dtype=np.float32)
    background = np.zeros_like(image)
    important_first = (2, 0, 1, 3)
    important_last = (0, 1, 3, 2)
    fractions = [0.0, 0.25, 0.5, 0.75, 1.0]

    def area(start, end, order):
        scores = [
            float(mask_patches(start, end, 2, order[:count])[2, 0, 0])
            for count in range(5)
        ]
        return trapezoid_auc(fractions, scores)

    if not area(image, background, important_first) < area(image, background, important_last):
        raise RuntimeError("The toy deletion direction check failed.")
    if not area(background, image, important_first) > area(background, image, important_last):
        raise RuntimeError("The toy insertion direction check failed.")

"""Evaluate fixed-target deletion with shared, seeded random controls."""

import hashlib
import time

import numpy as np
import torch

from ai375.protocol import mask_patches, trapezoid_auc


def random_patch_order(patch_count, seed, image_id):
    """Generate the same seeded control for an image across both models."""
    digest = hashlib.sha256(f"{seed}:{image_id}".encode()).digest()
    image_seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(image_seed).permutation(patch_count)


@torch.no_grad()
def score_images(model, images, target, device, batch_size=4):
    """Score the same class for each HWC image in the batch."""
    scores = []
    for start in range(0, len(images), batch_size):
        batch = np.stack(images[start:start + batch_size])
        inputs = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous().to(device)
        logits = model(inputs).float().cpu()
        if logits.shape != (len(batch), 1000) or not torch.isfinite(logits).all():
            raise RuntimeError("Deletion inference returned invalid logits.")
        scores.extend(logits.softmax(dim=1)[:, target].tolist())
    return scores


def deletion_trial(classifier, item, root, evaluation, fill_rgb, device):
    """Calculate all explanation and random curves for one image and model."""
    start = time.perf_counter()
    tensor = classifier.input_tensor(root / item["relative_path"])
    original = tensor.permute(1, 2, 0).contiguous().numpy()
    mean = np.asarray(classifier.mean, dtype=np.float32)
    std = np.asarray(classifier.std, dtype=np.float32)
    normalized_fill = (np.asarray(fill_rgb, dtype=np.float32) - mean) / std
    background = np.broadcast_to(normalized_fill, original.shape)

    patch_size = evaluation["patch_size"]
    patch_count = (original.shape[0] // patch_size) * (original.shape[1] // patch_size)
    counts = [(patch_count * percent + 50) // 100 for percent in evaluation["mask_percentages"]]
    if counts[0] != 0 or counts[-1] != patch_count or len(set(counts)) != len(counts):
        raise ValueError("Deletion levels must cover distinct patch counts from zero to full.")

    fractions = [count / patch_count for count in counts]
    target = item["target_index"]
    reference, fully_masked = score_images(
        classifier.model, [original, background], target, device
    )
    difference = abs(reference - item["baseline_probability"])
    if device == item["baseline_device"] and difference > 0.0005:
        raise ValueError(
            f"Original probability changed unexpectedly for {item['id']}: {difference:.6g}"
        )

    orders = []
    skipped = []
    for method, entry in item["grids"].items():
        if entry["status"] != "ok":
            skipped.append({"method": method, "reason": entry["status"]})
            continue
        with np.load(root / entry["scoring_file"], allow_pickle=False) as bundle:
            ranking = bundle["ranked_patch_indices"]
        if not np.issubdtype(ranking.dtype, np.integer) or not np.array_equal(
            np.sort(ranking), np.arange(patch_count)
        ):
            raise ValueError(f"Invalid patch ranking for {item['id']} / {method}.")
        orders.append((method, None, ranking))

    for seed in evaluation["random_seeds"]:
        orders.append(("random", seed, random_patch_order(patch_count, seed, item["id"])))

    curves = []
    for method, seed, ranking in orders:
        intermediate_images = [
            mask_patches(original, background, patch_size, ranking[:count])
            for count in counts[1:-1]
        ]
        scores = [
            reference,
            *score_images(classifier.model, intermediate_images, target, device),
            fully_masked,
        ]
        curves.append({
            "method": method,
            "random_seed": seed,
            "patch_counts": counts,
            "fractions": fractions,
            "probabilities": scores,
            "deletion_auc": trapezoid_auc(fractions, scores),
        })

    return {
        "reference_probability": reference,
        "baseline_probability": item["baseline_probability"],
        "absolute_baseline_probability_difference": difference,
        "fully_masked_probability": fully_masked,
        "skipped": skipped,
        "curves": curves,
        "seconds": time.perf_counter() - start,
    }

"""Measure warmed, batch-one inference and memory snapshots."""

import os
import subprocess
import time

import numpy as np
import torch


def synchronize(device: str) -> None:
    """Finish accelerator work before starting or stopping a timer."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def memory_snapshot(device: str) -> dict:
    """Read process RSS and active accelerator tensor memory in bytes."""
    ps = subprocess.run(
        ["/bin/ps", "-o", "rss=", "-p", str(os.getpid())],
        capture_output=True, text=True, check=False,
    )
    rss = ps.stdout.strip()
    snapshot = {
        "process_rss_bytes": int(rss) * 1024 if rss.isdecimal() else None,
        "accelerator_tensor_bytes": None,
    }
    if device == "mps":
        snapshot["accelerator_tensor_bytes"] = int(torch.mps.current_allocated_memory())
    elif device == "cuda":
        snapshot["accelerator_tensor_bytes"] = int(torch.cuda.memory_allocated())
    return snapshot


@torch.no_grad()
def measure_inference(classifier, images, device, warmups=3, repeats=3):
    """Time model forward passes with preprocessed inputs already on device."""
    classifier.model.to(device).eval()
    inputs = [
        (image_id, tensor.unsqueeze(0).to(device))
        for image_id, tensor in images
    ]

    for index in range(warmups):
        classifier.model(inputs[index % len(inputs)][1])
    synchronize(device)
    warmed_memory = memory_snapshot(device)

    records = []
    for repeat in range(1, repeats + 1):
        for image_id, tensor in inputs:
            synchronize(device)
            start = time.perf_counter_ns()
            logits = classifier.model(tensor)
            synchronize(device)
            elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
            del logits
            records.append({
                "model": classifier.name,
                "checkpoint": classifier.checkpoint,
                "device": device,
                "image_id": image_id,
                "repeat": repeat,
                "forward_ms": elapsed_ms,
            })

    values = [row["forward_ms"] for row in records]
    summary = {
        "device": device,
        "batch_size": 1,
        "unique_images": len(inputs),
        "warmup_forward_passes": warmups,
        "repeats_per_image": repeats,
        "timed_forward_passes": len(values),
        "median_ms": float(np.median(values)),
        "p90_ms": float(np.percentile(values, 90)),
        "after_warmup": warmed_memory,
        "after_timing": memory_snapshot(device),
    }
    return records, summary

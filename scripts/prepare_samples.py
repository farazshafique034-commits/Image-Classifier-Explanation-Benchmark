"""Build and verify balanced Imagenette manifests and preview figures."""

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ai375.data import CROP_SIZE, RESIZE_SHORT_EDGE, load_rgb, model_crop


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "raw" / "imagenette2-320"
MANIFEST_DIR = ROOT / "data" / "manifests"
MAPPING = MANIFEST_DIR / "imagenette_classes.csv"
REPORT = ROOT / "results" / "runs" / "phase2_part3_samples.json"
FIGURES = ROOT / "results" / "figures"

SEED = 375
PER_CLASS = {"pilot": 1, "benchmark": 5, "benchmark_fallback": 2, "development": 10}
EXTENSIONS = {".jpg", ".jpeg", ".png"}
FIELDS = (
    "image_id", "relative_path", "split", "source_split", "synset",
    "imagenet_index", "label", "rgb_sha256", "width", "height",
)


def load_class_mapping() -> list[dict]:
    """Read the verified synset-to-ImageNet mapping from Part 2."""
    with MAPPING.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    synsets = {row["synset"] for row in rows}
    indices = {int(row["imagenet_index"]) for row in rows}
    if len(rows) != 10 or len(synsets) != 10 or len(indices) != 10:
        raise ValueError("Expected ten unique class mappings from Phase 2, Part 2.")
    if any(index < 0 or index >= 1000 for index in indices):
        raise ValueError("An ImageNet class index is outside 0–999.")

    for split in ("train", "val"):
        actual = {path.name for path in (DATASET / split).iterdir() if path.is_dir()}
        if actual != synsets:
            raise ValueError(f"The {split} class folders do not match {MAPPING.name}.")
    return sorted(rows, key=lambda row: int(row["imagenet_index"]))


def select_class_images(class_row, source_split, count, used_hashes, exclusions):
    """Select valid images in a repeatable order and reject exact RGB duplicates."""
    synset = class_row["synset"]
    folder = DATASET / source_split / synset
    candidates = [
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    ]

    def selection_key(path):
        relative_path = path.relative_to(ROOT).as_posix()
        digest = hashlib.sha256(f"{SEED}:{relative_path}".encode()).hexdigest()
        return digest, relative_path

    selected = []
    for path in sorted(candidates, key=selection_key):
        relative_path = path.relative_to(ROOT).as_posix()
        try:
            image = load_rgb(path)
            pixel_data = f"{image.width}x{image.height}:".encode() + image.tobytes()
            digest = hashlib.sha256(pixel_data).hexdigest()
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            exclusions.append({"relative_path": relative_path, "reason": str(error)})
            continue

        if digest in used_hashes:
            exclusions.append({"relative_path": relative_path, "reason": "Exact RGB duplicate"})
            continue

        used_hashes.add(digest)
        selected.append({
            "image_id": hashlib.sha256(relative_path.encode()).hexdigest()[:20],
            "relative_path": relative_path,
            "source_split": source_split,
            "synset": synset,
            "imagenet_index": int(class_row["imagenet_index"]),
            "label": class_row["label"],
            "rgb_sha256": digest,
            "width": image.width,
            "height": image.height,
        })
        if len(selected) == count:
            return selected

    raise ValueError(
        f"Found {len(selected)} valid distinct images in {source_split}/{synset}. "
        f"Need {count}."
    )


def build_manifests(classes):
    splits = {name: [] for name in PER_CLASS}
    used_hashes = set()
    exclusions = []

    for class_row in classes:
        validation = select_class_images(
            class_row, "val", PER_CLASS["pilot"] + PER_CLASS["benchmark"],
            used_hashes, exclusions,
        )
        pilot_size = PER_CLASS["pilot"]
        benchmark = validation[pilot_size:]
        splits["pilot"].extend(validation[:pilot_size])
        splits["benchmark"].extend(benchmark)
        splits["benchmark_fallback"].extend(benchmark[:PER_CLASS["benchmark_fallback"]])

    for class_row in classes:
        splits["development"].extend(select_class_images(
            class_row, "train", PER_CLASS["development"], used_hashes, exclusions,
        ))

    return splits, exclusions


def verify_manifests(splits, classes):
    """Verify per-class balance, split sources, and image-level separation."""
    for name, rows in splits.items():
        expected_source = "train" if name == "development" else "val"
        if any(row["source_split"] != expected_source for row in rows):
            raise ValueError(f"{name} contains images from the wrong source split.")
        for class_row in classes:
            count = sum(row["synset"] == class_row["synset"] for row in rows)
            if count != PER_CLASS[name]:
                raise ValueError(f"{name} has an unexpected count for {class_row['synset']}.")

    independent = splits["pilot"] + splits["benchmark"] + splits["development"]
    for field in ("image_id", "rgb_sha256"):
        if len({row[field] for row in independent}) != len(independent):
            raise ValueError(f"Found overlapping or duplicate {field} values.")

    benchmark_ids = {row["image_id"] for row in splits["benchmark"]}
    fallback_ids = {row["image_id"] for row in splits["benchmark_fallback"]}
    if not fallback_ids.issubset(benchmark_ids):
        raise ValueError("The fallback must be a subset of the benchmark.")


def write_bytes(path, contents):
    """Publish each completed file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".write-", dir=path.parent) as temporary:
        candidate = Path(temporary) / path.name
        candidate.write_bytes(contents)
        candidate.replace(path)


def save_manifests(splits):
    hashes = {}
    for name, rows in splits.items():
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({**row, "split": name} for row in rows)
        contents = buffer.getvalue().encode("utf-8")
        write_bytes(MANIFEST_DIR / f"{name}.csv", contents)
        hashes[name] = hashlib.sha256(contents).hexdigest()
    return hashes


def save_figure(figure, filename):
    try:
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=160)
        write_bytes(FIGURES / filename, buffer.getvalue())
    finally:
        plt.close(figure)


def save_previews(splits, classes):
    labels = [row["label"] for row in classes]
    positions = np.arange(len(labels))
    figure, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    for offset, name in enumerate(PER_CLASS):
        counts = [
            sum(row["synset"] == class_row["synset"] for row in splits[name])
            for class_row in classes
        ]
        axis.bar(positions + (offset - 1.5) * 0.19, counts, width=0.18,
                 label=name.replace("_", " ").title())
    axis.set_xticks(positions, labels, rotation=25, ha="right")
    axis.set_ylabel("Selected images")
    axis.set_title("Imagenette sample counts by class")
    axis.legend()
    save_figure(figure, "phase2_class_distribution.png")

    figure, axes = plt.subplots(2, 5, figsize=(11, 5), layout="constrained")
    for axis, row in zip(axes.flat, splits["pilot"], strict=True):
        axis.imshow(model_crop(load_rgb(ROOT / row["relative_path"])))
        axis.set_title(row["label"], fontsize=9)
        axis.axis("off")
    figure.suptitle("Pilot images after model cropping")
    save_figure(figure, "phase2_pilot_crops.png")


def calculate_development_rgb_mean(rows):
    """Compute a mean RGB fill on development crops in the range [0, 1]."""
    totals = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    for row in rows:
        pixels = np.asarray(model_crop(load_rgb(ROOT / row["relative_path"])))
        totals += pixels.sum(axis=(0, 1), dtype=np.float64)
        pixel_count += pixels.shape[0] * pixels.shape[1]
    return (totals / (255 * pixel_count)).tolist()


def main():
    try:
        classes = load_class_mapping()
        splits, exclusions = build_manifests(classes)
        verify_manifests(splits, classes)
        rgb_mean = calculate_development_rgb_mean(splits["development"])
        hashes = save_manifests(splits)
        save_previews(splits, classes)

        counts = {name: len(rows) for name, rows in splits.items()}
        report = {
            "phase": "2.3",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "sampling_seed": SEED,
            "counts": counts,
            "per_class": PER_CLASS,
            "manifest_sha256": hashes,
            "preprocessing": {
                "apply_exif_orientation": True,
                "color_mode": "RGB",
                "resize_short_edge": RESIZE_SHORT_EDGE,
                "resize_filter": "bilinear",
                "center_crop_size": CROP_SIZE,
            },
            "development_rgb_mean_0_to_1": rgb_mean,
            "exclusions_encountered_during_selection": exclusions,
        }
        contents = json.dumps(report, indent=2, allow_nan=False) + "\n"
        write_bytes(REPORT, contents.encode("utf-8"))
    except (OSError, ValueError, KeyError) as error:
        print(f"Phase 2, Part 3 failed: {error}", file=sys.stderr)
        return 1

    print(f"Pilot: {counts['pilot']} images")
    print(f"Benchmark: {counts['benchmark']} images")
    print(f"Benchmark fallback: {counts['benchmark_fallback']} images")
    print(f"Development: {counts['development']} images")
    print("Verified disjoint pilot, benchmark, and development samples.")
    print(f"Saved manifests: {MANIFEST_DIR.relative_to(ROOT)}/")
    print(f"Saved figures: {FIGURES.relative_to(ROOT)}/")
    print(f"Saved report: {REPORT.relative_to(ROOT)}")
    print("Phase 2, Part 3 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Acquire verified Imagenette data and record its ImageNet label mapping."""

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
DATASET_DIR = RAW_DIR / "imagenette2-320"
ARCHIVE = RAW_DIR / "imagenette2-320.tgz"
CLASS_INDEX = RAW_DIR / "imagenet_class_index.json"
MAPPING_CSV = ROOT / "data" / "manifests" / "imagenette_classes.csv"
REPORT_JSON = ROOT / "results" / "runs" / "phase2_part2_dataset.json"

DATASET_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
CLASS_INDEX_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"
)

# Published by Torchvision and Keras for these exact files.
ARCHIVE_MD5 = "3df6f0d01a2c9592104656642f5e78a3"
CLASS_INDEX_MD5 = "c2c37ea517e94d9795004a39431a14cb"

EXPECTED_SYNSETS = {
    "n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
    "n03394916", "n03417042", "n03425413", "n03445777", "n03888257",
}
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


def file_md5(path: Path) -> str:
    """Check a downloaded file against its publisher's checksum."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "md5").hexdigest()


def download_verified(url: str, path: Path, expected_md5: str) -> str:
    """Reuse a valid download and publish a replacement only after verification."""
    if path.is_file() and file_md5(path) == expected_md5:
        print(f"Using verified local copy: {path.name}", flush=True)
        return "cached"

    print(f"Downloading {path.name} ...", flush=True)
    with TemporaryDirectory(prefix=".download-", dir=path.parent) as temporary:
        candidate = Path(temporary) / path.name
        subprocess.run(
            [
                "/usr/bin/curl",
                "--fail",
                "--location",
                "--proto", "=https",
                "--retry", "3",
                "--connect-timeout", "30",
                "--progress-bar",
                "--output", str(candidate),
                url,
            ],
            check=True,
        )
        actual_md5 = file_md5(candidate)
        if actual_md5 != expected_md5:
            raise ValueError(
                f"Checksum mismatch for {path.name}. "
                f"Expected {expected_md5}, received {actual_md5}."
            )
        candidate.replace(path)
    return "downloaded"


def count_images(root: Path) -> dict[str, dict[str, int]]:
    """Require the expected ten class folders in both official splits."""
    counts = {}
    for split in ("train", "val"):
        split_dir = root / split
        directories = {entry.name for entry in split_dir.iterdir() if entry.is_dir()}
        missing = EXPECTED_SYNSETS - directories
        unexpected = directories - EXPECTED_SYNSETS
        if missing or unexpected:
            raise ValueError(
                f"Unexpected class folders in {split_dir}. "
                f"Missing: {sorted(missing)}. Extra: {sorted(unexpected)}."
            )

        counts[split] = {}
        for synset in sorted(EXPECTED_SYNSETS):
            count = sum(
                path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                for path in (split_dir / synset).iterdir()
            )
            if count == 0:
                raise ValueError(f"No image files in {split_dir / synset}.")
            counts[split][synset] = count
    return counts


def prepare_dataset() -> dict[str, dict[str, int]]:
    """Validate cached data or extract into a temporary directory first."""
    if DATASET_DIR.exists():
        print("Checking the existing Imagenette folders ...", flush=True)
        return count_images(DATASET_DIR)

    print("Extracting the verified archive ...", flush=True)
    with TemporaryDirectory(prefix=".imagenette-", dir=RAW_DIR) as temporary:
        staging_dir = Path(temporary)
        with tarfile.open(ARCHIVE, mode="r:gz") as archive:
            archive.extractall(staging_dir, filter="data")

        extracted_dir = staging_dir / DATASET_DIR.name
        counts = count_images(extracted_dir)
        extracted_dir.rename(DATASET_DIR)
        return counts


def build_class_mapping(counts: dict[str, dict[str, int]]) -> list[dict]:
    """Join each Imagenette synset to its original 1,000-class ImageNet ID."""
    source = json.loads(CLASS_INDEX.read_text(encoding="utf-8"))
    if set(source) != {str(index) for index in range(1000)}:
        raise ValueError("The ImageNet index must contain every ID from 0 to 999.")

    by_synset = {
        synset: (int(index), label.replace("_", " "))
        for index, (synset, label) in source.items()
    }
    if len(by_synset) != 1000 or not EXPECTED_SYNSETS.issubset(by_synset):
        raise ValueError("Unexpected WordNet synsets in the ImageNet class index.")

    rows = [
        {
            "synset": synset,
            "imagenet_index": by_synset[synset][0],
            "label": by_synset[synset][1],
            "train_images": counts["train"][synset],
            "val_images": counts["val"][synset],
        }
        for synset in EXPECTED_SYNSETS
    ]
    return sorted(rows, key=lambda row: row["imagenet_index"])


def save_text(path: Path, contents: str) -> None:
    """Write complete output files before publishing them to the project."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".write-", dir=path.parent) as temporary:
        candidate = Path(temporary) / path.name
        candidate.write_text(contents, encoding="utf-8")
        candidate.replace(path)


def main() -> int:
    try:
        RAW_DIR.mkdir(parents=True, exist_ok=True)

        archive_status = download_verified(DATASET_URL, ARCHIVE, ARCHIVE_MD5)
        index_status = download_verified(CLASS_INDEX_URL, CLASS_INDEX, CLASS_INDEX_MD5)

        counts = prepare_dataset()
        rows = build_class_mapping(counts)
        totals = {split: sum(class_counts.values()) for split, class_counts in counts.items()}

        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        save_text(MAPPING_CSV, buffer.getvalue())

        report = {
            "phase": "2.2",
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "Imagenette 320px",
            "dataset_directory": DATASET_DIR.relative_to(ROOT).as_posix(),
            "archive_url": DATASET_URL,
            "archive_verified_md5": ARCHIVE_MD5,
            "archive_status": archive_status,
            "class_index_url": CLASS_INDEX_URL,
            "class_index_verified_md5": CLASS_INDEX_MD5,
            "class_index_status": index_status,
            "class_count": len(rows),
            "image_file_counts": totals,
            "images_by_synset": counts,
            "mapping_csv": MAPPING_CSV.relative_to(ROOT).as_posix(),
            "class_id_meaning": "Zero-based position in the 1000-class ImageNet index",
        }
        save_text(REPORT_JSON, json.dumps(report, indent=2) + "\n")

    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        print(f"Phase 2, Part 2 failed: {error}", file=sys.stderr)
        return 1

    print(f"Classes mapped: {len(rows)}")
    print(f"Image files counted: train={totals['train']:,}, val={totals['val']:,}")
    print(f"Saved mapping: {MAPPING_CSV.relative_to(ROOT)}")
    print(f"Saved report: {REPORT_JSON.relative_to(ROOT)}")
    print("Phase 2, Part 2 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

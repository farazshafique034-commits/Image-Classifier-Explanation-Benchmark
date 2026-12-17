"""Load experiment settings and verify the prepared sample files."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import tomllib


ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "project.toml"
PROVENANCE_PATH = ROOT / "results" / "runs" / "phase2_part4_provenance.json"
LOCK_PATH = ROOT / "requirements-phase2.lock.txt"


def stable_hash(value) -> str:
    """Give equivalent JSON settings the same fingerprint."""
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_json(path: Path, value) -> None:
    """Publish a complete JSON document with an atomic file replacement."""
    payload = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(payload)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_config() -> dict:
    with CONFIG_PATH.open("rb") as source:
        config = tomllib.load(source)

    data, evaluation = config["data"], config["evaluation"]
    crop, patch = data["crop_size"], evaluation["patch_size"]
    if not 0 < patch <= crop <= data["resize_short_edge"] or crop % patch:
        raise ValueError("Choose a crop that divides evenly into scoring patches.")

    percentages = evaluation["mask_percentages"]
    if len(percentages) < 2 or percentages[0] != 0 or percentages[-1] != 100:
        raise ValueError("Mask percentages must start at 0 and end at 100.")
    if sorted(set(percentages)) != percentages:
        raise ValueError("Mask percentages must be unique and increasing.")

    seeds = evaluation["random_seeds"]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Declare at least one random-control seed without duplicates.")
    return config


def verify_prepared_samples(config: dict) -> tuple[dict, dict]:
    """Match configuration and manifest bytes against the Part 3 report."""
    data = config["data"]
    report = json.loads((ROOT / data["sample_report"]).read_text(encoding="utf-8"))
    expected_counts = {
        "pilot": data["pilot_per_class"],
        "benchmark": data["benchmark_per_class"],
        "benchmark_fallback": data["fallback_per_class"],
        "development": data["development_per_class"],
    }

    if report["sampling_seed"] != config["seed"] or report["per_class"] != expected_counts:
        raise ValueError("The seed or split sizes differ from the prepared Part 3 samples.")

    preprocessing = report["preprocessing"]
    if (
        preprocessing["resize_short_edge"] != data["resize_short_edge"]
        or preprocessing["center_crop_size"] != data["crop_size"]
    ):
        raise ValueError("Configured crop geometry differs from the prepared samples.")

    manifest_dir = ROOT / data["manifest_dir"]
    verified = {}
    for split in expected_counts:
        path = manifest_dir / f"{split}.csv"
        digest = sha256_file(path)
        if digest != report["manifest_sha256"][split]:
            raise ValueError(f"{path.name} differs from the file generated in Part 3.")
        verified[split] = digest
    return report, verified


def main() -> int:
    try:
        config = load_config()
        samples, manifests = verify_prepared_samples(config)
        provenance = {
            "phase": "2.4",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "python_executable": sys.executable,
            "config_sha256": stable_hash(config),
            "manifest_sha256": manifests,
            "package_snapshot_sha256": sha256_file(LOCK_PATH),
            "sample_counts": samples["counts"],
            "development_rgb_mean_0_to_1": samples["development_rgb_mean_0_to_1"],
        }
        save_json(PROVENANCE_PATH, provenance)
    except (OSError, KeyError, ValueError) as error:
        print(f"Phase 2, Part 4 failed: {error}", file=sys.stderr)
        return 1

    print(f"Configuration SHA-256: {provenance['config_sha256']}")
    print(f"Verified manifests: {len(manifests)}")
    print(f"Saved provenance: {PROVENANCE_PATH.relative_to(ROOT)}")
    print("Phase 2, Part 4 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

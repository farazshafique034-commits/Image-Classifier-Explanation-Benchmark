"""Generate DeiT pilot explanations and prepare all four scoring grids."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import sys

import numpy as np

from ai375.config import ROOT, load_config, save_json, sha256_file, stable_hash, verify_prepared_samples
from ai375.device import verify_device
from ai375.explanations.attention import deit_attention_maps
from ai375.explanations.scoring import prepare_scoring_map
from ai375.models.classifiers import load_deit
from run_timing_and_cam import load_pilot, read_csv, run_with_device, write_csv


RUNS = ROOT / "results" / "runs"
CNN_METHODS = ("grad_cam", "grad_cam_plus_plus")
DEIT_METHODS = ("raw_attention", "attention_rollout")


def read_latest_summary(directory):
    pointer = json.loads((directory / "latest.json").read_text(encoding="utf-8"))
    path = ROOT / pointer["summary"]
    return json.loads(path.read_text(encoding="utf-8")), path


def generate_deit_maps(classifier, pilot, device):
    classifier.model.to(device).eval()
    outputs = {}
    for row in pilot:
        inputs = classifier.input_tensor(ROOT / row["relative_path"]).unsqueeze(0).to(device)
        outputs[row["image_id"]] = deit_attention_maps(classifier.model, inputs)
    return outputs


def save_deit_outputs(directory, pilot, outputs, targets, classifier, device):
    maps = directory / "maps"
    maps.mkdir()
    records = []
    for row in pilot:
        image_id = row["image_id"]
        result = outputs[image_id]
        baseline = targets[image_id]
        target_index = int(baseline["original_top1_index"])
        path = maps / f"{image_id}.npz"
        np.savez_compressed(path, **{method: result[method] for method in DEIT_METHODS})
        for method in DEIT_METHODS:
            records.append({
                "image_id": image_id,
                "relative_path": row["relative_path"],
                "model": classifier.name,
                "checkpoint": classifier.checkpoint,
                "layer": "blocks[-1]" if method == "raw_attention" else "blocks[0:12]",
                "method": method,
                "device": device,
                "target_index": target_index,
                "target_label": baseline["original_top1_label"],
                "baseline_probability": baseline["original_top1_probability"],
                "target_probability": float(result["probabilities"][target_index]),
                "observed_top1_index": result["observed_top1_index"],
                "explicit_attention_max_logit_diff": result["max_logit_difference"],
                "native_height": 14,
                "native_width": 14,
                "status": "flat" if np.ptp(result[method]) == 0 else "ok",
                "map_file": path.relative_to(ROOT).as_posix(),
            })
    write_csv(directory / "map_index.csv", records)
    return records


def verify_map_records(records, pilot, targets_by_model):
    pilot_by_id = {row["image_id"]: row for row in pilot}
    expected = {
        (row["image_id"], method)
        for row in pilot
        for method in CNN_METHODS + DEIT_METHODS
    }
    keys = {(row["image_id"], row["method"]) for row in records}
    if keys != expected or len(keys) != len(records):
        raise ValueError("Expected exactly one map for each image and method.")

    for row in records:
        image_id = row["image_id"]
        baseline = targets_by_model[row["model"]][image_id]
        if (
            row["relative_path"] != pilot_by_id[image_id]["relative_path"]
            or int(row["target_index"]) != int(baseline["original_top1_index"])
            or row["checkpoint"] != baseline["checkpoint"]
        ):
            raise ValueError(f"Map provenance mismatch for {image_id} ({row['method']}).")


def save_scoring_grids(directory, records, crop_size, patch_size):
    grids = directory / "grids"
    grids.mkdir()
    index = []
    for row in records:
        method = row["method"]
        source_path = ROOT / row["map_file"]
        with np.load(source_path, allow_pickle=False) as source:
            native = source[method]
        if native.shape != (int(row["native_height"]), int(row["native_width"])):
            raise ValueError(f"Native map dimensions differ from the index for {source_path}.")
        prepared = prepare_scoring_map(native, crop_size, patch_size)
        status = prepared.pop("status")
        if status == "ok" and len(prepared["ranked_patch_indices"]) != (crop_size // patch_size) ** 2:
            raise ValueError("A valid scoring grid must rank all patches.")
        output_path = grids / f"{row['image_id']}__{method}.npz"
        np.savez_compressed(output_path, **prepared)
        index.append({
            "image_id": row["image_id"],
            "relative_path": row["relative_path"],
            "model": row["model"],
            "checkpoint": row["checkpoint"],
            "method": method,
            "target_index": row["target_index"],
            "target_label": row["target_label"],
            "source_device": row["device"],
            "source_map": row["map_file"],
            "source_map_sha256": sha256_file(source_path),
            "native_shape": f"{native.shape[0]}x{native.shape[1]}",
            "scoring_shape": f"{crop_size // patch_size}x{crop_size // patch_size}",
            "ranked_patches": len(prepared["ranked_patch_indices"]),
            "status": status,
            "scoring_file": output_path.relative_to(ROOT).as_posix(),
        })
    write_csv(directory / "scoring_index.csv", index)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    options = parser.parse_args()

    try:
        config = load_config()
        _, manifests = verify_prepared_samples(config)
        pilot, cnn_targets, baseline_path = load_pilot(config, manifests)
        baseline = json.loads((ROOT / baseline_path).read_text(encoding="utf-8"))

        deit_csv = baseline["results"]["deit_small"]["pilot"]["predictions_csv"]
        deit_rows = read_csv(ROOT / deit_csv)
        deit_targets = {row["image_id"]: row for row in deit_rows}
        if len(deit_rows) != len(pilot) or set(deit_targets) != {row["image_id"] for row in pilot}:
            raise ValueError("The DeiT baseline predictions do not match the pilot manifest.")
        for row in pilot:
            if deit_targets[row["image_id"]]["rgb_sha256"] != row["rgb_sha256"]:
                raise ValueError("A saved DeiT baseline image fingerprint does not match.")

        cnn_report, cnn_summary_path = read_latest_summary(RUNS / "phase4_cnn")
        config_hash = stable_hash(config)
        if (
            cnn_report["config_sha256"] != config_hash
            or cnn_report["pilot_manifest_sha256"] != manifests["pilot"]
            or cnn_report["source_baseline"] != baseline_path
        ):
            raise ValueError("The CNN maps belong to a different pilot or baseline run.")
        cnn_records = read_csv(ROOT / cnn_report["map_index"])

        device = verify_device(options.device)["verified"]
        classifier = load_deit(config["models"]["deit_small"]["checkpoint"])
        outputs, fallback = run_with_device(
            lambda selected: generate_deit_maps(classifier, pilot, selected),
            device, options.device == "auto",
        )
        map_device = next(classifier.model.parameters()).device.type

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        deit_root = RUNS / "phase4_deit"
        scoring_root = RUNS / "phase4_scoring_grids"
        deit_dir, scoring_dir = deit_root / run_id, scoring_root / run_id
        deit_dir.mkdir(parents=True)
        scoring_dir.mkdir(parents=True)

        new_records = save_deit_outputs(deit_dir, pilot, outputs, deit_targets, classifier, map_device)
        all_records = cnn_records + new_records
        verify_map_records(all_records, pilot, {"resnet50": cnn_targets, "deit_small": deit_targets})
        crop_size = config["data"]["crop_size"]
        patch_size = config["evaluation"]["patch_size"]
        scoring_records = save_scoring_grids(scoring_dir, all_records, crop_size, patch_size)

        provenance = {
            "run_id": run_id,
            "source_baseline": baseline_path,
            "config_sha256": config_hash,
            "pilot_manifest_sha256": manifests["pilot"],
        }
        max_difference = max(result["max_logit_difference"] for result in outputs.values())
        save_json(deit_dir / "summary.json", {
            **provenance,
            "model": classifier.name,
            "checkpoint": classifier.checkpoint,
            "timm_version": version("timm"),
            "device": map_device,
            "fallback_reason": fallback,
            "pilot_images": len(pilot),
            "maps_saved": len(new_records),
            "max_explicit_attention_logit_difference": max_difference,
            "target_policy": "class_independent_map_with_original_top1_reference",
            "map_index": (deit_dir / "map_index.csv").relative_to(ROOT).as_posix(),
        })
        flat_count = sum(row["status"] == "flat" for row in scoring_records)
        save_json(scoring_dir / "summary.json", {
            **provenance,
            "pilot_images": len(pilot),
            "scoring_grids": len(scoring_records),
            "flat_grids": flat_count,
            "crop_size": crop_size,
            "patch_size": patch_size,
            "cnn_summary": cnn_summary_path.relative_to(ROOT).as_posix(),
            "deit_summary": (deit_dir / "summary.json").relative_to(ROOT).as_posix(),
            "scoring_index": (scoring_dir / "scoring_index.csv").relative_to(ROOT).as_posix(),
        })
        for root, directory in ((deit_root, deit_dir), (scoring_root, scoring_dir)):
            save_json(root / "latest.json", {"summary": (directory / "summary.json").relative_to(ROOT).as_posix()})

        print(f"DeiT attention device: {map_device}")
        print(f"Maximum explicit-attention logit difference: {max_difference:.8g}")
        print(f"Saved {len(new_records)} DeiT maps for {len(pilot)} pilot images.")
        print(f"Saved {len(scoring_records)} shared scoring grids. Flat grids: {flat_count}.")
        print(f"Scoring index: {(scoring_dir / 'scoring_index.csv').relative_to(ROOT)}")
        print("Phase 4, Parts 2 and 5 complete.")
        return 0
    except Exception as error:
        print(f"Attention or scoring run failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

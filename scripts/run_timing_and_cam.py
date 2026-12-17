"""Save inference timing and matched ResNet CAM examples for the pilot."""

import argparse
import csv
from datetime import datetime, timezone
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from ai375.config import ROOT, load_config, save_json, stable_hash, verify_prepared_samples
from ai375.data import load_rgb, model_crop
from ai375.device import verify_device
from ai375.evaluation.inference import measure_inference
from ai375.explanations.cam import grad_cam_pair
from ai375.models.classifiers import load_deit, load_resnet


RUNS = ROOT / "results" / "runs"
BASELINE = RUNS / "phase3_baseline"
METHODS = ("grad_cam", "grad_cam_plus_plus")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_pilot(config, manifest_hashes):
    latest = json.loads((BASELINE / "latest.json").read_text(encoding="utf-8"))
    baseline = json.loads((ROOT / latest["summary"]).read_text(encoding="utf-8"))
    if baseline["config_sha256"] != stable_hash(config):
        raise ValueError("The latest baseline belongs to a different project configuration.")
    if baseline["manifest_sha256"].get("pilot") != manifest_hashes["pilot"]:
        raise ValueError("The latest baseline used a different pilot manifest.")

    pilot = read_csv(ROOT / config["data"]["manifest_dir"] / "pilot.csv")
    saved = baseline["results"]["resnet50"]["pilot"]["predictions_csv"]
    predictions = read_csv(ROOT / saved)
    by_id = {row["image_id"]: row for row in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {row["image_id"] for row in pilot}:
        raise ValueError("The saved ResNet pilot predictions do not match the pilot IDs.")
    for row in pilot:
        if by_id[row["image_id"]]["rgb_sha256"] != row["rgb_sha256"]:
            raise ValueError(f"Baseline image fingerprint mismatch for {row['image_id']}.")
    return pilot, by_id, latest["summary"]


def run_with_device(operation, device, allow_fallback):
    try:
        return operation(device), None
    except (RuntimeError, NotImplementedError) as error:
        if device == "cpu" or not allow_fallback:
            raise
        print(f"{device.upper()} operation failed. Repeating this task on CPU: {error}", flush=True)
        return operation("cpu"), str(error)


def compute_cams(classifier, images, baseline_targets, device):
    classifier.model.to(device).eval()
    outputs = {}
    for image_id, tensor in images:
        target = int(baseline_targets[image_id]["original_top1_index"])
        outputs[image_id] = grad_cam_pair(classifier.model, tensor.unsqueeze(0).to(device), target)
    return outputs


def save_cam_results(directory, pilot, targets, outputs, classifier, device):
    maps_dir = directory / "maps"
    maps_dir.mkdir()
    records = []
    for row in pilot:
        image_id = row["image_id"]
        baseline = targets[image_id]
        output = outputs[image_id]
        map_path = maps_dir / f"{image_id}.npz"
        np.savez_compressed(map_path, **{method: output[method] for method in METHODS})
        for method in METHODS:
            values = output[method]
            records.append({
                "image_id": image_id,
                "relative_path": row["relative_path"],
                "model": classifier.name,
                "checkpoint": classifier.checkpoint,
                "layer": "layer4[-1]",
                "method": method,
                "device": device,
                "target_index": baseline["original_top1_index"],
                "target_label": baseline["original_top1_label"],
                "baseline_probability": baseline["original_top1_probability"],
                "target_probability": output["target_probability"],
                "observed_top1_index": output["observed_top1_index"],
                "native_height": values.shape[0],
                "native_width": values.shape[1],
                "status": "flat" if np.ptp(values) == 0 else "ok",
                "grad_cam_reference_max_error": (
                    output["grad_cam_reference_max_error"] if method == "grad_cam" else ""
                ),
                "map_file": map_path.relative_to(ROOT).as_posix(),
            })
    write_csv(directory / "map_index.csv", records)
    return records


def save_gallery(directory, pilot, targets, outputs):
    examples = pilot[:3]
    figure, axes = plt.subplots(len(examples), 3, figsize=(9, 3 * len(examples)), squeeze=False)
    titles = ("Model crop", "Grad-CAM", "Grad-CAM++")

    for row_axes, row in zip(axes, examples, strict=True):
        image_id = row["image_id"]
        crop = model_crop(load_rgb(ROOT / row["relative_path"]))
        label = targets[image_id]["original_top1_label"]
        for index, (axis, title) in enumerate(zip(row_axes, titles, strict=True)):
            axis.imshow(crop)
            if index:
                values = outputs[image_id][METHODS[index - 1]]
                span = float(np.ptp(values))
                scaled = (values - values.min()) / span if span else np.zeros_like(values)
                # Resize the display layer only. Native values are saved in the NPZ.
                mask = torch.from_numpy(scaled)[None, None]
                overlay = torch.nn.functional.interpolate(
                    mask, size=(crop.height, crop.width), mode="bilinear", align_corners=False,
                )[0, 0].numpy()
                axis.imshow(overlay, cmap="magma", vmin=0, vmax=1, alpha=0.65 * overlay)
            axis.set_title(f"{title}\nTarget: {label}", fontsize=9)
            axis.axis("off")

    figure.tight_layout()
    figure.savefig(directory / "cnn_pilot_gallery.png", dpi=160)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    options = parser.parse_args()

    try:
        config = load_config()
        _, manifest_hashes = verify_prepared_samples(config)
        pilot, targets, source_baseline = load_pilot(config, manifest_hashes)
        device = verify_device(options.device)["verified"]
        auto = options.device == "auto"

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        timing_root, cam_root = RUNS / "phase3_inference_benchmark", RUNS / "phase4_cnn"
        timing_dir, cam_dir = timing_root / run_id, cam_root / run_id
        timing_dir.mkdir(parents=True)
        cam_dir.mkdir(parents=True)
        provenance = {
            "run_id": run_id,
            "config_sha256": stable_hash(config),
            "pilot_manifest_sha256": manifest_hashes["pilot"],
            "source_baseline": source_baseline,
        }
        timing_summary, timing_records = {}, []

        for name, loader in (("resnet50", load_resnet), ("deit_small", load_deit)):
            classifier = loader(config["models"][name]["checkpoint"])
            images = [
                (row["image_id"], classifier.input_tensor(ROOT / row["relative_path"]))
                for row in pilot
            ]
            (records, summary), timing_fallback = run_with_device(
                lambda selected: measure_inference(classifier, images, selected),
                device, auto,
            )
            timing_records.extend(records)
            timing_summary[name] = {**summary, "fallback_reason": timing_fallback}
            print(
                f"{name} [{summary['device']}] median {summary['median_ms']:.3f} ms, "
                f"p90 {summary['p90_ms']:.3f} ms",
                flush=True,
            )

            if name == "resnet50":
                outputs, cam_fallback = run_with_device(
                    lambda selected: compute_cams(classifier, images, targets, selected),
                    summary["device"], auto,
                )
                cam_device = str(next(classifier.model.parameters()).device).split(":")[0]
                maps = save_cam_results(cam_dir, pilot, targets, outputs, classifier, cam_device)
                save_gallery(cam_dir, pilot, targets, outputs)
                save_json(cam_dir / "summary.json", {
                    **provenance,
                    "model": name,
                    "checkpoint": classifier.checkpoint,
                    "layer": "layer4[-1]",
                    "device": cam_device,
                    "fallback_reason": cam_fallback,
                    "target_policy": "original_top1_from_saved_baseline",
                    "pilot_images": len(pilot),
                    "maps_saved": len(maps),
                    "flat_maps": sum(row["status"] == "flat" for row in maps),
                    "map_index": (cam_dir / "map_index.csv").relative_to(ROOT).as_posix(),
                    "gallery": (cam_dir / "cnn_pilot_gallery.png").relative_to(ROOT).as_posix(),
                })
                print(f"Saved {len(maps)} native CAM maps for {len(pilot)} pilot images.", flush=True)

            classifier.model.cpu()
            del classifier

        write_csv(timing_dir / "latency.csv", timing_records)
        save_json(timing_dir / "summary.json", {
            **provenance,
            "timing_scope": "warm forward pass, preprocessed inputs already on device",
            "memory_scope": "process RSS and active accelerator tensor snapshots",
            "models": timing_summary,
        })
        for root, directory in ((timing_root, timing_dir), (cam_root, cam_dir)):
            save_json(root / "latest.json", {"summary": (directory / "summary.json").relative_to(ROOT).as_posix()})

        print(f"Saved timing report: {(timing_dir / 'summary.json').relative_to(ROOT)}")
        print(f"Saved CAM gallery: {(cam_dir / 'cnn_pilot_gallery.png').relative_to(ROOT)}")
        print("Phase 3, Part 3 and Phase 4, Part 1 complete.")
        return 0
    except Exception as error:
        print(f"Timing or CAM run failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

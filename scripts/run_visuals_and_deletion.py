"""Export pilot explanations and run the pilot deletion benchmark."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import logging
from statistics import mean
import sys

import matplotlib.pyplot as plt
import numpy as np

from ai375.config import ROOT, load_config, save_json, sha256_file, stable_hash, verify_prepared_samples
from ai375.data import load_rgb, model_crop
from ai375.device import verify_device
from ai375.evaluation.deletion import deletion_trial
from ai375.explanations.visualize import METHOD_NAMES, heatmap_images
from ai375.models.classifiers import load_deit, load_resnet
from ai375.records import resume_items
from run_attention_and_scoring import read_latest_summary
from run_timing_and_cam import load_pilot, read_csv, run_with_device, write_csv


RUNS = ROOT / "results" / "runs"
METHODS_BY_MODEL = {
    "resnet50": ("grad_cam", "grad_cam_plus_plus"),
    "deit_small": ("raw_attention", "attention_rollout"),
}


def save_visuals(directory, pilot, grid_lookup):
    preview = {}
    for row in pilot:
        image_id = row["image_id"]
        crop = model_crop(load_rgb(ROOT / row["relative_path"]))
        image_dir = directory / image_id
        image_dir.mkdir()
        crop.save(image_dir / "model_crop.png")
        preview[image_id] = [("Model crop", crop)]

        for method in METHOD_NAMES:
            record = grid_lookup[image_id, method]
            with np.load(ROOT / record["scoring_file"], allow_pickle=False) as bundle:
                standalone, transparent, overlay = heatmap_images(crop, bundle["display_map"])

            standalone.save(image_dir / f"{method}_heatmap.png")
            transparent.save(image_dir / f"{method}_transparent.png")
            overlay.save(image_dir / f"{method}_overlay.png")
            title = f"{METHOD_NAMES[method]}\n{record['target_label']}"
            preview[image_id].append((title, overlay))

    examples = pilot[:3]
    figure, axes = plt.subplots(len(examples), 5, figsize=(13, 7.5), squeeze=False)
    try:
        for row_axes, row in zip(axes, examples, strict=True):
            panels = preview[row["image_id"]]
            for axis, (title, image) in zip(row_axes, panels, strict=True):
                axis.imshow(image)
                axis.set_title(title, fontsize=9)
                axis.axis("off")
        figure.tight_layout()
        gallery = directory / "pilot_overlays.png"
        figure.savefig(gallery, dpi=160)
    finally:
        plt.close(figure)
    return gallery


def make_items(name, pilot, grid_lookup, baseline_csv):
    baseline = {row["image_id"]: row for row in read_csv(ROOT / baseline_csv)}
    if set(baseline) != {row["image_id"] for row in pilot}:
        raise ValueError(f"{name} baseline does not match the pilot.")
    items = []
    for row in pilot:
        image_id = row["image_id"]
        prediction = baseline[image_id]
        target = int(prediction["original_top1_index"])
        grids = {method: grid_lookup[image_id, method] for method in METHODS_BY_MODEL[name]}
        if any(
            int(record["target_index"]) != target
            or record["checkpoint"] != prediction["checkpoint"]
            or record["relative_path"] != row["relative_path"]
            for record in grids.values()
        ):
            raise ValueError(f"Grid target, checkpoint, or source mismatch for {name}/{image_id}.")
        items.append({
            "id": image_id,
            "relative_path": row["relative_path"],
            "rgb_sha256": row["rgb_sha256"],
            "target_index": target,
            "target_label": prediction["original_top1_label"],
            "baseline_probability": float(prediction["original_top1_probability"]),
            "baseline_device": prediction["device"],
            "grids": grids,
        })
    return items


def evaluate_model(classifier, items, settings, fill_rgb, device):
    classifier.model.to(device).eval()
    run_settings = {
        **settings,
        "device": device,
        "model": classifier.name,
        "checkpoint": classifier.checkpoint,
    }

    def compute(item):
        return deletion_trial(classifier, item, ROOT, settings["evaluation"], fill_rgb, device)

    records = resume_items(RUNS / "phase5_deletion_pilot" / "cache", run_settings, items, compute)
    return device, records


def tabulate_model(model, items, records, device):
    curves, metrics, skipped = [], [], []
    for item in items:
        record = records[item["id"]]
        random_mean = mean(
            curve["deletion_auc"] for curve in record["curves"] if curve["method"] == "random"
        )
        common = {
            "model": model,
            "device": device,
            "image_id": item["id"],
            "target_index": item["target_index"],
            "target_label": item["target_label"],
        }
        skipped.extend({**common, **entry} for entry in record["skipped"])
        for curve in record["curves"]:
            seed = curve["random_seed"] if curve["random_seed"] is not None else ""
            for count, fraction, probability in zip(
                curve["patch_counts"], curve["fractions"], curve["probabilities"], strict=True
            ):
                curves.append({
                    **common,
                    "method": curve["method"],
                    "random_seed": seed,
                    "mode": "deletion",
                    "fill": "development_mean_rgb",
                    "patches_masked": count,
                    "fraction_masked": fraction,
                    "target_probability": probability,
                })
            if curve["method"] != "random":
                metrics.append({
                    **common,
                    "method": curve["method"],
                    "deletion_auc": curve["deletion_auc"],
                    "random_mean_auc": random_mean,
                    "improvement_over_random": random_mean - curve["deletion_auc"],
                })
    return curves, metrics, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        config = load_config()
        _, manifests = verify_prepared_samples(config)
        pilot, _, baseline_path = load_pilot(config, manifests)
        baseline = read_latest_summary(RUNS / "phase3_baseline")[0]
        scoring, scoring_summary = read_latest_summary(RUNS / "phase4_scoring_grids")
        if (
            scoring["config_sha256"] != stable_hash(config)
            or scoring["pilot_manifest_sha256"] != manifests["pilot"]
            or scoring["source_baseline"] != baseline_path
        ):
            raise ValueError("The scoring grids belong to a different configuration or baseline.")

        scoring_path = ROOT / scoring["scoring_index"]
        grid_records = read_csv(scoring_path)
        grid_lookup = {(row["image_id"], row["method"]): row for row in grid_records}
        expected = {(row["image_id"], method) for row in pilot for method in METHOD_NAMES}
        if len(grid_records) != len(expected) or set(grid_lookup) != expected:
            raise ValueError("The scoring index does not contain one grid per pilot image and method.")

        evaluation = config["evaluation"]
        if evaluation["target"] != "original_top1" or evaluation["deletion_fill"] != "development_mean_rgb":
            raise ValueError("This pilot expects original Top-1 targets and development-mean fill.")
        samples = read_latest_samples()
        fill_rgb = samples["development_rgb_mean_0_to_1"]
        if len(fill_rgb) != 3 or any(not 0 <= value <= 1 for value in fill_rgb):
            raise ValueError("Invalid development RGB fill.")

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        visuals_root = ROOT / "results" / "figures" / "phase4_pilot_overlays"
        visuals = visuals_root / run_id
        visuals.mkdir(parents=True)
        gallery = save_visuals(visuals, pilot, grid_lookup)
        print(f"Exported aligned visuals for {len(grid_records)} image-method pairs.", flush=True)
        print(f"Saved overlay gallery: {gallery.relative_to(ROOT)}", flush=True)

        device = verify_device(options.device)["verified"]
        settings = {
            "protocol": "phase5_deletion_pilot_v1",
            "config_sha256": stable_hash(config),
            "pilot_manifest_sha256": manifests["pilot"],
            "scoring_index_sha256": sha256_file(scoring_path),
            "source_baseline": baseline_path,
            "evaluation": evaluation,
            "fill_rgb_0_to_1": fill_rgb,
        }

        all_curves, all_metrics, all_skipped = [], [], []
        model_reports = {}
        for name, loader in (("resnet50", load_resnet), ("deit_small", load_deit)):
            items = make_items(
                name, pilot, grid_lookup, baseline["results"][name]["pilot"]["predictions_csv"],
            )
            classifier = loader(config["models"][name]["checkpoint"])
            print(f"Running {name} deletion on {len(items)} pilot images.", flush=True)
            (used_device, records), fallback = run_with_device(
                lambda selected: evaluate_model(classifier, items, settings, fill_rgb, selected),
                device, options.device == "auto",
            )
            curves, metrics, skipped = tabulate_model(name, items, records, used_device)
            all_curves.extend(curves)
            all_metrics.extend(metrics)
            all_skipped.extend(skipped)
            model_reports[name] = {
                "device": used_device,
                "fallback_reason": fallback,
                "cached_or_measured_item_seconds": sum(record["seconds"] for record in records.values()),
                "maximum_baseline_probability_difference": max(
                    record["absolute_baseline_probability_difference"] for record in records.values()
                ),
            }
            classifier.model.cpu()
            del classifier

        if not all_metrics:
            raise ValueError("Every explanation grid was unusable for ranked deletion.")

        report_root = RUNS / "phase5_deletion_pilot"
        directory = report_root / run_id
        directory.mkdir()
        write_csv(directory / "deletion_curves.csv", all_curves)
        write_csv(directory / "deletion_auc.csv", all_metrics)

        by_method = defaultdict(list)
        for row in all_metrics:
            by_method[row["model"], row["method"]].append(row)
        summaries = []
        for (model, method), rows in sorted(by_method.items()):
            auc = mean(row["deletion_auc"] for row in rows)
            control_auc = mean(row["random_mean_auc"] for row in rows)
            delta = control_auc - auc
            summaries.append({
                "model": model, "method": method, "images": len(rows),
                "mean_deletion_auc": auc, "mean_random_auc": control_auc,
                "mean_improvement_over_random": delta,
            })
            print(
                f"{model} / {method}: deletion AUC {auc:.4f}, "
                f"random {control_auc:.4f}, improvement {delta:+.4f} (n={len(rows)})"
            )

        report_path = directory / "summary.json"
        save_json(report_path, {
            **settings,
            "run_id": run_id,
            "source_scoring_summary": scoring_summary.relative_to(ROOT).as_posix(),
            "pilot_images": len(pilot),
            "curve_points": len(all_curves),
            "models": model_reports,
            "methods": summaries,
            "excluded_maps": all_skipped,
            "curves_csv": (directory / "deletion_curves.csv").relative_to(ROOT).as_posix(),
            "auc_csv": (directory / "deletion_auc.csv").relative_to(ROOT).as_posix(),
            "overlay_gallery": gallery.relative_to(ROOT).as_posix(),
        })
        save_json(report_root / "latest.json", {"summary": report_path.relative_to(ROOT).as_posix()})
        print(f"Saved deletion pilot: {report_path.relative_to(ROOT)}")
        print("Phase 4, Part 6 and Phase 5, Part 1 complete.")
        return 0
    except Exception as error:
        print(f"Visualization or deletion pilot failed: {error}", file=sys.stderr)
        return 1


def read_latest_samples():
    path = ROOT / "results" / "runs" / "phase2_part3_samples.json"
    import json
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())

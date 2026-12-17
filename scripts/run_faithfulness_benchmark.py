"""Run a held-out attribution benchmark and export paired evidence."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from statistics import mean
import sys

import matplotlib.pyplot as plt

from ai375.config import ROOT, load_config, save_json, sha256_file, stable_hash, verify_prepared_samples
from ai375.device import verify_device
from ai375.evaluation import faithfulness
from ai375.models.classifiers import load_deit, load_resnet
from ai375.records import resume_items
from run_timing_and_cam import read_csv, run_with_device, write_csv


BASELINE_ROOT = ROOT / "results" / "runs" / "phase3_baseline"
STUDY_ROOT = ROOT / "results" / "runs" / "phase5_faithfulness"


def load_study_inputs(config, manifest_hashes, split):
    latest = json.loads((BASELINE_ROOT / "latest.json").read_text(encoding="utf-8"))
    baseline_path = ROOT / latest["summary"]
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline["config_sha256"] != stable_hash(config):
        raise ValueError("The classifier baseline belongs to a different configuration.")
    if baseline["manifest_sha256"].get(split) != manifest_hashes[split]:
        raise ValueError("The classifier baseline used a different sample manifest.")

    directory = ROOT / config["data"]["manifest_dir"]
    manifest = read_csv(directory / f"{split}.csv")
    subset = (
        {row["image_id"] for row in read_csv(directory / "benchmark_fallback.csv")}
        if split == "benchmark" else set()
    )
    if not subset.issubset({row["image_id"] for row in manifest}):
        raise ValueError("The fill-swap subset must belong to the benchmark.")
    return baseline_path, baseline, manifest, subset


def make_items(manifest, subset, baseline_file, checkpoint):
    predictions = {row["image_id"]: row for row in read_csv(ROOT / baseline_file)}
    if set(predictions) != {row["image_id"] for row in manifest}:
        raise ValueError("Prediction IDs and manifest IDs differ.")

    items = []
    for row in manifest:
        image_id = row["image_id"]
        predicted = predictions[image_id]
        if predicted["rgb_sha256"] != row["rgb_sha256"] or predicted["checkpoint"] != checkpoint:
            raise ValueError(f"Incompatible baseline prediction for {image_id}.")
        items.append({
            "id": image_id,
            "relative_path": row["relative_path"],
            "rgb_sha256": row["rgb_sha256"],
            "synset": row["synset"],
            "target_index": int(predicted["original_top1_index"]),
            "target_label": predicted["original_top1_label"],
            "baseline_probability": float(predicted["original_top1_probability"]),
            "baseline_device": predicted["device"],
            "fill_swap": image_id in subset,
        })
    return items


def evaluate(classifier, items, settings, device):
    classifier.model.to(device).eval()
    key = {
        **settings, "model": classifier.name,
        "checkpoint": classifier.checkpoint, "device": device,
    }

    def compute(item):
        return faithfulness.evaluate_image(classifier, item, settings, ROOT, device)

    return device, resume_items(STUDY_ROOT / "cache", key, items, compute)


def collect_results(model, items, results, device, curve_rows, auc_rows, exclusions):
    for item in items:
        result = results[item["id"]]
        common = {
            "model": model, "device": device, "image_id": item["id"], "synset": item["synset"],
            "target_index": item["target_index"], "target_label": item["target_label"],
        }
        exclusions.extend({**common, **entry} for entry in result["excluded"])
        grouped = defaultdict(list)

        for curve in result["curves"]:
            key = (curve["condition"], curve["mode"], curve["fill"])
            grouped[key].append(curve)
            for count, fraction, probability in zip(
                result["counts"], result["fractions"], curve["probabilities"], strict=True
            ):
                curve_rows.append({
                    **common, "condition": curve["condition"], "mode": curve["mode"],
                    "fill": curve["fill"], "method": curve["method"], "seed": curve["seed"],
                    "patches_changed": count, "fraction_changed": fraction, "probability": probability,
                })

        for (condition, mode, fill), curves in grouped.items():
            random_auc = mean(curve["auc"] for curve in curves if curve["method"] == "random")
            center_auc = next(curve["auc"] for curve in curves if curve["method"] == "center_first")
            sign = -1 if mode == "deletion" else 1
            for curve in curves:
                if curve["method"] in ("random", "center_first"):
                    continue
                auc_rows.append({
                    **common, "condition": condition, "mode": mode, "fill": fill,
                    "method": curve["method"], "auc": curve["auc"],
                    "random_auc": random_auc, "center_auc": center_auc,
                    "advantage_over_random": sign * (curve["auc"] - random_auc),
                    "advantage_over_center": sign * (curve["auc"] - center_auc),
                    "start_probability": curve["probabilities"][0],
                    "end_probability": curve["probabilities"][-1],
                })


def paired_rows(metrics, contrast):
    groups = defaultdict(dict)
    for row in metrics:
        key = (row["model"], row["mode"], row["condition"], row["image_id"])
        groups[key][row["method"]] = row

    pairs = []
    for (model, mode, condition, image_id), methods in groups.items():
        if model == contrast["model"]:
            reference, candidate = contrast["reference"], contrast["candidate"]
        else:
            reference, candidate = faithfulness.METHOD_PAIRS[model]
        if reference not in methods or candidate not in methods:
            continue
        a, b = methods[candidate], methods[reference]
        difference = a["auc"] - b["auc"]
        pairs.append({
            "model": model, "mode": mode, "condition": condition, "fill": a["fill"],
            "image_id": image_id, "synset": a["synset"], "candidate": candidate,
            "reference": reference, "candidate_auc": a["auc"], "reference_auc": b["auc"],
            "candidate_minus_reference_auc": difference,
            "candidate_advantage": -difference if mode == "deletion" else difference,
        })
    return pairs


def summarize_groups(rows, fields, value, config):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append((row["synset"], row[value]))

    summaries = []
    evaluation = config["evaluation"]
    for key, pairs in sorted(groups.items()):
        low, high = faithfulness.bootstrap_interval(
            pairs, evaluation["bootstrap_replicates"], evaluation["confidence_level"], config["seed"]
        )
        summaries.append({
            **dict(zip(fields, key, strict=True)),
            "paired_images": len(pairs), "mean": mean(value for _, value in pairs),
            "ci_low": low, "ci_high": high,
        })
    return summaries


def save_pair_chart(path, pairs, paired_summary):
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    try:
        for axis, (model, mode) in zip(
            axes.flat,
            [(m, k) for m in ("resnet50", "deit_small") for k in ("deletion", "insertion")],
            strict=True,
        ):
            values = sorted(
                row["candidate_advantage"] for row in pairs
                if row["model"] == model and row["mode"] == mode and row["condition"] == "primary"
            )
            entry = next(
                (row for row in paired_summary
                 if row["model"] == model and row["mode"] == mode and row["condition"] == "primary"),
                None,
            )
            axis.axvline(0, color="0.35", linewidth=1)
            if entry:
                if entry["ci_low"] is not None:
                    axis.axvspan(entry["ci_low"], entry["ci_high"], color="tab:blue", alpha=0.14)
                axis.axvline(entry["mean"], color="tab:blue", linewidth=1)
                axis.scatter(values, range(1, len(values) + 1), s=13, alpha=0.8)
                axis.set_xlabel(f"Positive favors {entry['candidate']}")
            axis.set_title(f"{model} · {mode} · {len(values)} paired images")
            axis.set_ylabel("Images ordered by difference")
        figure.savefig(path, dpi=170)
    finally:
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--split", choices=("pilot", "benchmark"), default="benchmark")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least one")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        faithfulness.verify_curve_protocol()
        print("Toy deletion and insertion direction checks passed.", flush=True)
        config = load_config()
        samples, manifests = verify_prepared_samples(config)
        baseline_path, baseline, manifest, subset = load_study_inputs(config, manifests, args.split)
        preferred_device = verify_device(args.device)["verified"]
        settings = {
            "protocol": "heldout_deletion_insertion_center_fill_swap_v1",
            "split": args.split,
            "config_sha256": stable_hash(config),
            "manifest_sha256": manifests[args.split],
            "fill_swap_manifest_sha256": manifests["benchmark_fallback"] if subset else None,
            "baseline_summary_sha256": sha256_file(baseline_path),
            "evaluation_source_sha256": sha256_file(Path(faithfulness.__file__)),
            "evaluation": config["evaluation"],
            "fill_rgb": samples["development_rgb_mean_0_to_1"],
            "batch_size": args.batch_size,
        }

        curves, metrics, exclusions = [], [], []
        devices = {}
        for name, loader in (("resnet50", load_resnet), ("deit_small", load_deit)):
            checkpoint = config["models"][name]["checkpoint"]
            classifier = loader(checkpoint)
            items = make_items(
                manifest, subset, baseline["results"][name][args.split]["predictions_csv"],
                checkpoint,
            )
            print(
                f"{name}: {len(items)} images, including {len(subset)} fill-swap cases.",
                flush=True,
            )
            (device, records), fallback = run_with_device(
                lambda selected: evaluate(classifier, items, settings, selected),
                preferred_device, args.device == "auto",
            )
            devices[name] = {"device": device, "fallback_reason": fallback}
            collect_results(name, items, records, device, curves, metrics, exclusions)
            classifier.model.cpu()
            del classifier

        pairs = paired_rows(metrics, config["primary_contrast"])
        if not pairs:
            raise ValueError("No valid same-image method pairs were available.")

        pair_fields = ("model", "mode", "condition", "candidate", "reference")
        pair_summary = summarize_groups(pairs, pair_fields, "candidate_advantage", config)
        control_fields = ("model", "mode", "condition", "method")
        controls = [
            {**row, "control": control}
            for control in ("random", "center")
            for row in summarize_groups(metrics, control_fields, f"advantage_over_{control}", config)
        ]

        primary_pairs = {
            (row["model"], row["mode"], row["image_id"]): row
            for row in pairs if row["condition"] == "primary"
        }
        sensitivity = []
        for row in pairs:
            if row["condition"] != "fill_swap":
                continue
            key = (row["model"], row["mode"], row["image_id"])
            first = primary_pairs[key]["candidate_advantage"]
            second = row["candidate_advantage"]
            sensitivity.append({
                "model": row["model"], "mode": row["mode"], "image_id": row["image_id"],
                "synset": row["synset"], "candidate": row["candidate"], "reference": row["reference"],
                "primary_advantage": first, "swapped_fill_advantage": second,
                "advantage_change": second - first,
                "winner_reversed": int(first * second < 0),
            })

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = STUDY_ROOT / run_id
        output.mkdir(parents=True)
        write_csv(output / "curves.csv", curves)
        write_csv(output / "image_auc.csv", metrics)
        write_csv(output / "paired_method_differences.csv", pairs)
        write_csv(output / "paired_summary.csv", pair_summary)
        write_csv(output / "control_summary.csv", controls)
        if sensitivity:
            write_csv(output / "fill_sensitivity.csv", sensitivity)
        save_pair_chart(output / "paired_differences.png", pairs, pair_summary)

        report = output / "summary.json"
        save_json(report, {
            **settings,
            "source_baseline": baseline_path.relative_to(ROOT).as_posix(),
            "primary_contrast": config["primary_contrast"],
            "study_images": len(manifest),
            "fill_swap_images": len(subset),
            "devices": devices,
            "excluded_maps": exclusions,
            "paired_summary": pair_summary,
            "control_summary": controls,
            "fill_sensitivity_summary": summarize_groups(
                sensitivity, ("model", "mode"), "advantage_change", config
            ),
            "fill_swap_winner_reversals": sum(row["winner_reversed"] for row in sensitivity),
            "confidence_interval": "image-level percentile bootstrap stratified by true class",
        })
        save_json(STUDY_ROOT / "latest.json", {"summary": report.relative_to(ROOT).as_posix()})

        for row in pair_summary:
            if row["condition"] != "primary":
                continue
            low, high = row["ci_low"], row["ci_high"]
            interval = f"[{low:+.4f}, {high:+.4f}]" if low is not None else "unavailable"
            print(
                f"{row['model']} / {row['mode']}: {row['candidate']} advantage "
                f"{row['mean']:+.4f}, interval {interval}, n={row['paired_images']}"
            )
        print(f"Saved study report: {report.relative_to(ROOT)}")
        print(f"Saved paired chart: {(output / 'paired_differences.png').relative_to(ROOT)}")
        print("Phase 5, Parts 2 and 4 complete.")
        return 0
    except Exception as error:
        print(f"Faithfulness benchmark failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

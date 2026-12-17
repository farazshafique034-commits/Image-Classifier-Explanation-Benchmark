"""Measure the cost of checked map generation and full perturbation curves."""

from collections import defaultdict
from datetime import datetime, timezone
import sys
import time

import numpy as np
from PIL import ImageFilter

from ai375.config import ROOT, load_config, save_json, stable_hash, verify_prepared_samples
from ai375.data import load_rgb, model_crop
from ai375.device import verify_device
from ai375.evaluation.deletion import score_images
from ai375.evaluation.faithfulness import METHOD_PAIRS, normalized_crop, patch_levels
from ai375.evaluation.inference import memory_snapshot, synchronize
from ai375.explanations.attention import deit_attention_maps
from ai375.explanations.cam import grad_cam_pair
from ai375.models.classifiers import load_deit, load_resnet
from ai375.protocol import mask_patches
from run_attention_and_scoring import read_latest_summary
from run_timing_and_cam import load_pilot, read_csv, run_with_device, write_csv


RUNS = ROOT / "results" / "runs"
COST_ROOT = RUNS / "phase5_explanation_cost"


def measure_ms(device, operation):
    synchronize(device)
    start = time.perf_counter_ns()
    operation()
    synchronize(device)
    return (time.perf_counter_ns() - start) / 1_000_000


def trial_curve(model, source, replacement, ranking, counts, patch_size, target, device, batch_size):
    images = [
        mask_patches(source, replacement, patch_size, ranking[:count])
        for count in counts
    ]
    return score_images(model, images, target, device, batch_size=batch_size)


def profile_model(classifier, pilot, grids, evaluation, rgb_mean, batch_size, device):
    classifier.model.to(device).eval()
    snapshots = {"model_loaded": memory_snapshot(device)}
    records = []
    warm_groups = set()
    patch_size = evaluation["patch_size"]
    mean = np.asarray(classifier.mean, dtype=np.float32)
    std = np.asarray(classifier.std, dtype=np.float32)
    fill = (np.asarray(rgb_mean, dtype=np.float32) - mean) / std
    methods = METHOD_PAIRS[classifier.name]

    def record(operation, image_id, stage, method, mode):
        group = (stage, method, mode)
        if group not in warm_groups:
            operation()
            synchronize(device)
            warm_groups.add(group)
        records.append({
            "model": classifier.name, "device": device, "image_id": image_id,
            "stage": stage, "method": method, "mode": mode,
            "milliseconds": measure_ms(device, operation),
        })

    for image in pilot:
        image_id = image["image_id"]
        source = {
            method: grids[image_id, method] for method in methods
        }
        target = int(source[methods[0]]["target_index"])
        if any(
            int(entry["target_index"]) != target
            or entry["checkpoint"] != classifier.checkpoint
            or entry["relative_path"] != image["relative_path"]
            for entry in source.values()
        ):
            raise ValueError(f"Inconsistent pilot scoring provenance for {image_id}.")

        crop = model_crop(load_rgb(ROOT / image["relative_path"]))
        tensor = normalized_crop(crop, classifier)
        inputs = tensor.unsqueeze(0).to(device)
        original = tensor.permute(1, 2, 0).contiguous().numpy()
        constant = np.broadcast_to(fill, original.shape)
        blurred_crop = crop.filter(ImageFilter.GaussianBlur(evaluation["insertion_blur_radius_px"]))
        blurred = normalized_crop(blurred_crop, classifier).permute(1, 2, 0).contiguous().numpy()

        if classifier.name == "resnet50":
            def generate_maps():
                grad_cam_pair(classifier.model, inputs, target)
        else:
            def generate_maps():
                deit_attention_maps(classifier.model, inputs)

        record(generate_maps, image_id, "map_generation", " + ".join(methods), "both_maps")
        _, counts, _ = patch_levels(crop.width, patch_size, evaluation["mask_percentages"])

        for method, entry in source.items():
            if entry["status"] != "ok":
                continue
            with np.load(ROOT / entry["scoring_file"], allow_pickle=False) as bundle:
                ranking = bundle["ranked_patch_indices"]
            if not np.array_equal(np.sort(ranking), np.arange(counts[-1])):
                raise ValueError(f"Invalid {method} ranking for {image_id}.")

            for mode, start, end in (
                ("deletion", original, constant),
                ("insertion", blurred, original),
            ):
                def generate_curve():
                    return trial_curve(
                        classifier.model, start, end, ranking, counts,
                        patch_size, target, device, batch_size,
                    )

                record(generate_curve, image_id, "full_curve", method, mode)

    snapshots["profiling_finished"] = memory_snapshot(device)
    return records, snapshots


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        key = (row["model"], row["device"], row["stage"], row["method"], row["mode"])
        groups[key].append(row["milliseconds"])

    summaries = []
    for (model, device, stage, method, mode), values in sorted(groups.items()):
        summaries.append({
            "model": model, "device": device, "stage": stage, "method": method, "mode": mode,
            "samples": len(values), "median_ms": float(np.median(values)),
            "p90_ms": float(np.percentile(values, 90)),
        })
    return summaries


def main():
    try:
        config = load_config()
        samples, manifests = verify_prepared_samples(config)
        pilot, _, baseline_path = load_pilot(config, manifests)
        study, study_path = read_latest_summary(RUNS / "phase5_faithfulness")
        scoring, _ = read_latest_summary(RUNS / "phase4_scoring_grids")
        if (
            study["baseline_summary_sha256"] != stable_baseline_hash(baseline_path)
            or scoring["source_baseline"] != baseline_path
            or scoring["config_sha256"] != stable_hash(config)
            or scoring["pilot_manifest_sha256"] != manifests["pilot"]
        ):
            raise ValueError("The study, scoring grids, and baseline must belong to the same project run.")

        grid_rows = read_csv(ROOT / scoring["scoring_index"])
        grids = {(row["image_id"], row["method"]): row for row in grid_rows}
        device = verify_device()["verified"]
        all_records, memory = [], {}
        for name, loader in (("resnet50", load_resnet), ("deit_small", load_deit)):
            classifier = loader(config["models"][name]["checkpoint"])
            print(f"Profiling {name} on {len(pilot)} pilot images.", flush=True)
            (records, snapshots), fallback = run_with_device(
                lambda selected: profile_model(
                    classifier, pilot, grids, config["evaluation"],
                    samples["development_rgb_mean_0_to_1"], study["batch_size"], selected,
                ),
                device, True,
            )
            all_records.extend(records)
            memory[name] = {"device": records[0]["device"], "fallback_reason": fallback, **snapshots}
            classifier.model.cpu()
            del classifier

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = COST_ROOT / run_id
        directory.mkdir(parents=True)
        summaries = summarize(all_records)
        write_csv(directory / "measurements.csv", all_records)
        write_csv(directory / "timing_summary.csv", summaries)
        report_path = directory / "summary.json"
        save_json(report_path, {
            "config_sha256": stable_hash(config),
            "pilot_manifest_sha256": manifests["pilot"],
            "source_study": study_path.relative_to(ROOT).as_posix(),
            "source_baseline": baseline_path,
            "pilot_images": len(pilot),
            "curve_batch_size": study["batch_size"],
            "warmups_per_operation": 1,
            "timing_summary": summaries,
            "memory_snapshots": memory,
        })
        save_json(COST_ROOT / "latest.json", {"summary": report_path.relative_to(ROOT).as_posix()})

        for row in summaries:
            print(
                f"{row['model']} / {row['method']} / {row['mode']} [{row['device']}] "
                f"median {row['median_ms']:.2f} ms, p90 {row['p90_ms']:.2f} ms"
            )
        print(f"Saved cost report: {report_path.relative_to(ROOT)}")
        print("Phase 5, Part 5 complete.")
        return 0
    except Exception as error:
        print(f"Cost profiling failed: {error}", file=sys.stderr)
        return 1


def stable_baseline_hash(relative_path):
    from ai375.config import sha256_file
    return sha256_file(ROOT / relative_path)


if __name__ == "__main__":
    raise SystemExit(main())

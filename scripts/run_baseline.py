"""Generate classification predictions for the frozen Imagenette manifests."""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from timm.data.imagenet_info import ImageNetInfo

from ai375.config import ROOT, load_config, save_json, stable_hash, verify_prepared_samples
from ai375.device import verify_device
from ai375.models.classifiers import load_deit, load_resnet


BASELINE_DIR = ROOT / "results" / "runs" / "phase3_baseline"
CLASS_INDEX_PATH = ROOT / "data" / "raw" / "imagenet_class_index.json"


def load_labels():
    published = json.loads(CLASS_INDEX_PATH.read_text(encoding="utf-8"))
    synsets = [published[str(index)][0] for index in range(1000)]
    if synsets != list(ImageNetInfo("imagenet-1k").label_names()):
        raise ValueError("The downloaded class order differs from timm's ImageNet-1K class order.")
    labels = [published[str(index)][1].replace("_", " ") for index in range(1000)]
    print("ImageNet-1K synset order verified.", flush=True)
    return synsets, labels


def load_manifest(config, split, synsets):
    path = ROOT / config["data"]["manifest_dir"] / f"{split}.csv"
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    if not rows:
        raise ValueError(f"{path.name} has no images.")
    for row in rows:
        index = int(row["imagenet_index"])
        if not 0 <= index < len(synsets) or synsets[index] != row["synset"]:
            raise ValueError(f"Invalid label mapping for {row['image_id']}.")
    return rows


@torch.inference_mode()
def predict(classifier, rows, labels, split, device, batch_size):
    classifier.model.to(device).eval()
    predictions = []

    for start in range(0, len(rows), batch_size):
        group = rows[start:start + batch_size]
        inputs = torch.stack([
            classifier.input_tensor(ROOT / row["relative_path"]) for row in group
        ]).to(device)
        logits = classifier.model(inputs).float().cpu()
        if logits.shape != (len(group), 1000) or not torch.isfinite(logits).all():
            raise RuntimeError(f"{classifier.name} produced invalid logits.")

        probabilities = logits.softmax(dim=1)
        scores, indices = probabilities.topk(5, dim=1)
        for row, item_scores, item_indices in zip(group, scores.tolist(), indices.tolist(), strict=True):
            ground_truth = int(row["imagenet_index"])
            top1 = item_indices[0]
            predictions.append({
                "model": classifier.name,
                "checkpoint": classifier.checkpoint,
                "split": split,
                "image_id": row["image_id"],
                "relative_path": row["relative_path"],
                "rgb_sha256": row["rgb_sha256"],
                "ground_truth_index": ground_truth,
                "ground_truth_label": labels[ground_truth],
                "original_top1_index": top1,
                "original_top1_label": labels[top1],
                "original_top1_probability": item_scores[0],
                "top5_indices": json.dumps(item_indices),
                "top5_labels": json.dumps([labels[index] for index in item_indices]),
                "top5_probabilities": json.dumps(item_scores),
                "top1_correct": int(top1 == ground_truth),
                "top5_correct": int(ground_truth in item_indices),
                "device": device,
            })

    return predictions


def evaluate_split(classifier, rows, labels, split, device, batch_size, allow_fallback):
    try:
        return predict(classifier, rows, labels, split, device, batch_size), None
    except (RuntimeError, NotImplementedError) as error:
        if device == "cpu" or not allow_fallback:
            raise
        print(f"{classifier.name} / {split}: retrying the entire split on CPU: {error}", flush=True)
        return predict(classifier, rows, labels, split, "cpu", batch_size), str(error)


def save_predictions(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".predictions-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        with staged.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(path)


def summarize(rows: list[dict]) -> dict:
    count = len(rows)
    top1 = sum(row["top1_correct"] for row in rows)
    top5 = sum(row["top5_correct"] for row in rows)
    return {
        "images": count,
        "top1_correct": top1,
        "top5_correct": top5,
        "top1_accuracy": top1 / count,
        "top5_accuracy": top5 / count,
        "device": rows[0]["device"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--splits", nargs="+", choices=("pilot", "benchmark", "benchmark_fallback"),
        default=["pilot", "benchmark"],
    )
    options = parser.parse_args()
    if options.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    try:
        config = load_config()
        _, manifest_hashes = verify_prepared_samples(config)
        torch.manual_seed(config["seed"])

        device_check = verify_device(options.device)
        device = device_check["verified"]
        print(f"Verified baseline device: {device}", flush=True)
        synsets, labels = load_labels()
        manifests = {
            split: load_manifest(config, split, synsets)
            for split in dict.fromkeys(options.splits)
        }

        settings = {
            "phase": "3.1–3.2",
            "config_sha256": stable_hash(config),
            "models": config["models"],
            "manifest_sha256": {name: manifest_hashes[name] for name in manifests},
            "versions": {package: version(package) for package in ("torch", "torchvision", "timm")},
            "batch_size": options.batch_size,
            "device_check": device_check,
        }
        run_dir = BASELINE_DIR / stable_hash(settings)[:16]
        run_dir.mkdir(parents=True, exist_ok=True)
        summary = {**settings, "model_checks": {}, "results": {}}

        for name, loader in (("resnet50", load_resnet), ("deit_small", load_deit)):
            classifier = loader(config["models"][name]["checkpoint"])
            summary["model_checks"][name] = {
                **classifier.verification,
                "parameters": sum(parameter.numel() for parameter in classifier.model.parameters()),
                "normalization_mean": classifier.mean,
                "normalization_std": classifier.std,
            }
            summary["results"][name] = {}

            for split, manifest in manifests.items():
                print(f"Running {name} on {split}: {len(manifest)} images.", flush=True)
                rows, fallback = evaluate_split(
                    classifier, manifest, labels, split, device,
                    options.batch_size, options.device == "auto",
                )
                result = summarize(rows)
                path = run_dir / f"{name}_{split}_predictions.csv"
                save_predictions(path, rows)
                summary["results"][name][split] = {
                    **result,
                    "predictions_csv": path.relative_to(ROOT).as_posix(),
                    "fallback_reason": fallback,
                }
                print(
                    f"{name} / {split} [{result['device']}] "
                    f"Top-1 {result['top1_correct']}/{result['images']} "
                    f"({result['top1_accuracy']:.1%}), "
                    f"Top-5 {result['top5_correct']}/{result['images']} "
                    f"({result['top5_accuracy']:.1%})",
                    flush=True,
                )

            classifier.model.cpu()
            del classifier

        report = run_dir / "summary.json"
        save_json(report, summary)
        save_json(BASELINE_DIR / "latest.json", {"summary": report.relative_to(ROOT).as_posix()})
        print(f"Saved baseline summary: {report.relative_to(ROOT)}")
        print("Phase 3, Parts 1 and 2 complete.")
        return 0
    except Exception as error:
        print(f"Baseline run failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

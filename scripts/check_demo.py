"""Check local model weights, uploads, explanations, and demo evidence."""

import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import socket
import sys
from unittest.mock import patch
from urllib.parse import urlparse

import numpy as np
from PIL import Image
import torch
from torchvision.models import ResNet50_Weights

from ai375.config import ROOT, load_config, save_json, sha256_file, verify_prepared_samples
from ai375.data import load_rgb, model_crop
from ai375.device import verify_device
from ai375.evaluation.deletion import score_images
from ai375.evaluation.faithfulness import normalized_crop
from ai375.explanations.attention import deit_attention_maps
from ai375.explanations.cam import grad_cam_pair
from ai375.explanations.scoring import prepare_scoring_map
from ai375.models.classifiers import load_deit, load_resnet
from app.services.experiment_lab import circular_patches, evidence_png, make_fill, mark_regions, masked_image
from app.services.explain_views import colored_maps, png_bytes
from app.services.models import decode_model_crop
from app.services.results import MODEL_NAMES, latest_report


REPORT = ROOT / "results/runs/phase7_demo_preflight.json"
FIGURE = ROOT / "results/figures/presenter_golf_ball_case.png"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def deny_connection(*args, **kwargs):
    raise RuntimeError("A network connection was attempted during the offline model check.")


def verify_resnet_cache(checkpoint):
    url = ResNet50_Weights[checkpoint].url
    filename = urlparse(url).path.rsplit("/", 1)[-1]
    from pathlib import Path
    path = Path(torch.hub.get_dir()) / "checkpoints" / filename
    require(path.is_file(), f"Missing local ResNet checkpoint: {path}")
    digest = sha256_file(path)
    prefix = filename.rsplit("-", 1)[-1].split(".", 1)[0]
    require(digest.startswith(prefix), f"Cached ResNet checkpoint failed integrity verification: {path}")
    return digest


def model_case(classifier, crop, masked_a, masked_b, target, patch_size, device):
    classifier.model.to(device).eval()
    arrays = [
        normalized_crop(image, classifier).permute(1, 2, 0).contiguous().numpy()
        for image in (crop, masked_a, masked_b)
    ]
    original, score_a, score_b = score_images(
        classifier.model, arrays, target, device, batch_size=3,
    )
    inputs = normalized_crop(crop, classifier).unsqueeze(0).to(device)
    if classifier.name == "resnet50":
        outputs = grad_cam_pair(classifier.model, inputs, target)
        methods = ("grad_cam", "grad_cam_plus_plus")
        native_side = 7
    else:
        outputs = deit_attention_maps(classifier.model, inputs)
        methods = ("raw_attention", "attention_rollout")
        native_side = 14

    export_checks = {}
    for method in methods:
        grid = prepare_scoring_map(outputs[method], crop.width, patch_size)
        require(grid["native_map"].shape == (native_side, native_side), f"Wrong native grid for {method}")
        require(grid["status"] == "ok", f"The presenter map is flat for {method}")
        total = (crop.width // patch_size) ** 2
        require(
            np.array_equal(np.sort(grid["ranked_patch_indices"]), np.arange(total)),
            f"Invalid patch ranks for {method}",
        )
        _, transparent, _ = colored_maps(crop, grid["display_map"], "Magma", 0.65)
        with Image.open(BytesIO(png_bytes(transparent))) as exported:
            require(exported.mode == "RGBA" and exported.size == crop.size,
                    f"Invalid transparent PNG for {method}")
        export_checks[method] = {"native_grid": list(grid["native_map"].shape), "png_mode": "RGBA"}

    return {
        "model": MODEL_NAMES[classifier.name], "checkpoint": classifier.checkpoint, "device": device,
        "original_probability": original, "a_probability": score_a, "b_probability": score_b,
        "a_change_pp": 100 * (score_a - original), "b_change_pp": 100 * (score_b - original),
        "maps": export_checks,
    }


def main():
    report = {"status": "failed", "checked_at_utc": datetime.now(timezone.utc).isoformat()}
    try:
        config = load_config()
        samples, _ = verify_prepared_samples(config)
        study_path, _ = latest_report("phase5_faithfulness")
        report["study_sha256"] = sha256_file(study_path)
        report["resnet_checkpoint_sha256"] = verify_resnet_cache(config["models"]["resnet50"]["checkpoint"])

        path = ROOT / config["data"]["manifest_dir"] / "pilot.csv"
        with path.open(encoding="utf-8", newline="") as source:
            sample = next(row for row in csv.DictReader(source) if row["label"].lower() == "golf ball")
        image_path = ROOT / sample["relative_path"]
        original_image = load_rgb(image_path)
        pixels = f"{original_image.width}x{original_image.height}:".encode() + original_image.tobytes()
        require(hashlib.sha256(pixels).hexdigest() == sample["rgb_sha256"], "Presenter image changed.")

        crop = model_crop(original_image)
        uploaded_png_crop = decode_model_crop(png_bytes(original_image))
        require(np.array_equal(crop, uploaded_png_crop), "The upload route changed crop pixels.")
        try:
            decode_model_crop(b"invalid image input")
        except ValueError:
            pass
        else:
            raise RuntimeError("The upload decoder accepted invalid image bytes.")

        patch_size = config["evaluation"]["patch_size"]
        side = crop.width // patch_size
        a, b = circular_patches(8, 11, 3, side), circular_patches(11, 4, 3, side)
        require(len(a) == len(b) == 29 and not set(a).intersection(b), "Presenter masks differ in area or overlap.")
        fill = make_fill(
            crop, "development_mean_rgb", samples["development_rgb_mean_0_to_1"],
            config["evaluation"]["insertion_blur_radius_px"],
        )
        target = int(sample["imagenet_index"])
        masked_a, masked_b = masked_image(crop, fill, patch_size, a), masked_image(crop, fill, patch_size, b)
        selected_device = verify_device()["verified"]
        rows = []

        # The launcher also enables Hugging Face cache-only mode.
        with (
            patch.object(socket.socket, "connect", deny_connection),
            patch.object(socket.socket, "connect_ex", deny_connection),
            patch.object(socket, "getaddrinfo", deny_connection),
        ):
            for name, loader in (("resnet50", load_resnet), ("deit_small", load_deit)):
                classifier = loader(config["models"][name]["checkpoint"])
                try:
                    row = model_case(classifier, crop, masked_a, masked_b, target, patch_size, selected_device)
                except (RuntimeError, NotImplementedError) as error:
                    if selected_device == "cpu":
                        raise
                    row = model_case(classifier, crop, masked_a, masked_b, target, patch_size, "cpu")
                    row["fallback_reason"] = str(error)
                    print(f"{name}: {selected_device.upper()} check failed; CPU retry passed: {error}")
                row["patches_per_region"] = len(a)
                rows.append(row)
                classifier.model.cpu()
                del classifier
                print(f"PASS  Cached {name} · {row['device'].upper()} · two valid heatmap exports")

        annotated = mark_regions(crop, patch_size, a, b)
        FIGURE.parent.mkdir(parents=True, exist_ok=True)
        FIGURE.write_bytes(evidence_png(annotated, masked_a, masked_b, rows, "golf ball", "Development mean color"))

        report.update(
            status="passed", image_id=sample["image_id"], target_label="golf ball",
            patch_size_px=patch_size, patches_per_region=len(a),
            a_center=[8, 11], b_center=[11, 4], fill="development_mean_rgb",
            model_results=rows, presenter_figure=FIGURE.relative_to(ROOT).as_posix(),
            checks=[
                "Local checkpoints loaded with outbound Python connections blocked",
                "Fresh PNG crop matched sample preprocessing and invalid bytes were rejected",
                "Four heatmaps passed grid, ranking, and transparent PNG checks",
                "Both classifiers scored equal-area A/B masks for the fixed golf-ball class",
            ],
        )
    except Exception as error:
        report["error"] = str(error)
        save_json(REPORT, report)
        print(f"Demo preflight failed: {error}", file=sys.stderr)
        return 1

    save_json(REPORT, report)
    print("PASS  Image decoding, four maps, and the equal-area A/B case")
    print(f"Saved offline preflight report: {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

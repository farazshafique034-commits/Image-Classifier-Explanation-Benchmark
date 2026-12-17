"""Export a versioned, offline Grad-CAM viewer for the four ResNet-50 stages."""

import base64
import csv
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from uuid import uuid4

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import torch
from torchvision.models import ResNet50_Weights, resnet50

from ai375.config import ROOT, load_config, stable_hash
from ai375.data import load_rgb, model_crop
from ai375.device import available_devices
from ai375.evaluation.faithfulness import normalized_crop
from app.services.models import get_model


MODEL = "resnet50"
STAGES = ("layer1", "layer2", "layer3", "layer4")


def load_pilot(config):
    manifest = ROOT / config["data"]["manifest_dir"] / "pilot.csv"
    with manifest.open(encoding="utf-8", newline="") as source:
        sample = next(
            (row for row in csv.DictReader(source) if row["label"].strip().lower() == "golf ball"),
            None,
        )
    if sample is None:
        raise ValueError("The pilot manifest has no golf-ball image.")

    path = ROOT / sample["relative_path"]
    return sample, model_crop(load_rgb(path)).convert("RGB"), sha256(path.read_bytes()).hexdigest()


def find_stages(model):
    candidates = [
        module for module in model.modules()
        if all(isinstance(getattr(module, name, None), torch.nn.Module) for name in STAGES)
    ]
    if len(candidates) > 1:
        raise ValueError("More than one module exposes the four ResNet stages.")
    if candidates:
        return tuple(getattr(candidates[0], name) for name in STAGES)
    return None


def cached_reference(checkpoint, device):
    """Use the matching cached TorchVision weights if the project model hides its stages."""
    weight_name = checkpoint.rsplit(".", 1)[-1]
    try:
        weights = ResNet50_Weights[weight_name]
    except KeyError as error:
        raise ValueError(f"Could not resolve a TorchVision weight enum for {checkpoint}.") from error

    filename = Path(urlparse(weights.url).path).name
    path = Path(torch.hub.get_dir()) / "checkpoints" / filename
    if not path.is_file():
        raise FileNotFoundError(f"The matching cached ResNet checkpoint is missing: {path}")

    model = resnet50(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval().to(device)


def calculate_stage_maps(crop, checkpoint, target, device):
    resource = get_model(MODEL, checkpoint, device)
    with resource.lock, torch.inference_mode(False), torch.enable_grad():
        project_model = resource.classifier.model
        if project_model.training:
            raise ValueError("The project classifier must be in evaluation mode.")

        image = normalized_crop(crop, resource.classifier).unsqueeze(0).to(device)
        with torch.no_grad():
            baseline = project_model(image).detach().float().cpu()
        if baseline.ndim != 2 or baseline.shape[0] != 1 or not 0 <= target < baseline.shape[1]:
            raise ValueError("The fixed ImageNet target is outside the model output.")
        if not torch.isfinite(baseline).all():
            raise ValueError("The classifier returned nonfinite logits.")

        model = project_model
        stages = find_stages(model)
        source = "Project classifier"
        if stages is None:
            model = cached_reference(checkpoint, device)
            stages = find_stages(model)
            source = "TorchVision reference matched to project logits"
        if stages is None:
            raise ValueError("Could not resolve layer1 through layer4.")

        features = {}
        handles = []

        def collect(name):
            def hook(_module, _inputs, output):
                features[name] = output
            return hook

        try:
            for name, stage in zip(STAGES, stages, strict=True):
                handles.append(stage.register_forward_hook(collect(name)))

            logits = model(image.detach().clone().requires_grad_(True))
            observed = logits.detach().float().cpu()
            delta = float((observed - baseline).abs().max().item())
            if not torch.allclose(observed, baseline, rtol=2e-4, atol=5e-4):
                raise RuntimeError(f"Stage forward differs from project logits by up to {delta:.6g}.")
            if int(observed.argmax().item()) != int(baseline.argmax().item()):
                raise RuntimeError("The stage forward and project classifier disagree on top-1.")
            if set(features) != set(STAGES):
                raise ValueError("The forward pass did not return all four stage features.")

            ordered = tuple(features[name] for name in STAGES)
            if any(feature.ndim != 4 or feature.shape[0] != 1 for feature in ordered):
                raise ValueError("Expected one four-dimensional feature tensor per stage.")
            gradients = torch.autograd.grad(logits[0, target], ordered)

            maps = {}
            for name, feature, gradient in zip(STAGES, ordered, gradients, strict=True):
                weights = gradient.detach().float().mean(dim=(-2, -1), keepdim=True)
                raw = (weights * feature.detach().float()).sum(dim=1).relu()[0]
                maps[name] = raw.cpu().numpy().copy()
                if not np.isfinite(maps[name]).all():
                    raise ValueError(f"{name} produced nonfinite Grad-CAM values.")
        finally:
            for handle in handles:
                handle.remove()

    sizes = [maps[name].shape for name in STAGES]
    expected = [(crop.height // stride, crop.width // stride) for stride in (4, 8, 16, 32)]
    if sizes != expected:
        raise ValueError(f"Unexpected native stage shapes {sizes}. Expected {expected}.")
    return maps, delta, source, int(baseline.argmax().item())


def make_viewer(crop, maps, summary):
    figure = go.Figure()

    for level, name in enumerate(STAGES, start=1):
        raw = maps[name]
        peak = float(raw.max())
        relative = raw / peak if peak > 0 else np.zeros_like(raw)
        rows, columns = raw.shape
        figure.add_trace(go.Surface(
            name=name,
            x=(np.arange(columns) + 0.5) * crop.width / columns,
            y=(np.arange(rows) + 0.5) * crop.height / rows,
            z=np.full_like(raw, level),
            surfacecolor=relative,
            customdata=np.stack((raw, relative), axis=-1),
            colorscale="Inferno", cmin=0, cmax=1,
            showscale=(level == len(STAGES)),
            colorbar={"title": {"text": "Relative saliency"}, "thickness": 12},
            hovertemplate=(
                f"{name} · {rows} × {columns}<br>"
                "Crop x %{x:.1f} px · y %{y:.1f} px<br>"
                "Raw CAM %{customdata[0]:.5g}<br>"
                "Relative saliency %{customdata[1]:.3f}<extra></extra>"
            ),
        ))

    buttons = [{
        "label": "All stages", "method": "restyle",
        "args": [{"visible": [True] * len(STAGES),
                  "showscale": [False, False, False, True]}],
    }]
    for index, name in enumerate(STAGES):
        selection = [item == index for item in range(len(STAGES))]
        buttons.append({
            "label": name, "method": "restyle",
            "args": [{"visible": selection, "showscale": selection}],
        })

    figure.update_layout(
        height=660, paper_bgcolor="#0b1321", font={"color": "#eaf1fa"},
        margin={"l": 5, "r": 12, "t": 54, "b": 5},
        uirevision="resnet-stage-viewer",
        updatemenus=[{
            "buttons": buttons, "x": 0.02, "y": 1.01,
            "xanchor": "left", "bgcolor": "#182742", "font": {"color": "#eaf1fa"},
        }],
        scene={
            "xaxis": {"title": "Crop x (pixels)", "range": [0, crop.width]},
            "yaxis": {"title": "Crop y (pixels)", "range": [crop.height, 0]},
            "zaxis": {"title": "ResNet stage", "range": [0.6, 4.4],
                      "tickvals": [1, 2, 3, 4], "ticktext": list(STAGES)},
            "aspectmode": "manual", "aspectratio": {"x": 1, "y": 1, "z": 1.15},
            "camera": {"eye": {"x": 1.65, "y": 1.65, "z": 0.82}},
        },
    )
    chart = pio.to_html(
        figure, full_html=False, include_plotlyjs=True,
        config={"displaylogo": False, "responsive": True, "scrollZoom": False},
    )

    buffer = BytesIO()
    crop.save(buffer, format="PNG")
    image = base64.b64encode(buffer.getvalue()).decode("ascii")
    stage_rows = "".join(
        f"<li><strong>{name}</strong> · {maps[name].shape[0]} × {maps[name].shape[1]}"
        f"{' · zero positive response' if not maps[name].any() else ''}</li>"
        for name in STAGES
    )
    label = escape(summary["target_label"])
    checkpoint = escape(summary["checkpoint"])
    device = escape(summary["device"].upper())
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ResNet-50 CAM Stage Stack</title>
<style>
body {{margin:0;background:#0b1321;color:#eaf1fa;font:16px system-ui,sans-serif}}
main {{max-width:1320px;margin:auto;padding:16px}}
.layout {{display:grid;grid-template-columns:240px minmax(0,1fr);gap:18px}}
aside {{background:#132036;padding:16px;border-radius:12px}}
img {{display:block;width:100%;max-width:224px;border-radius:6px}}
li {{margin:7px 0}}
@media(max-width:760px) {{.layout {{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<main>
<h1>ResNet-50 CAM stage stack</h1>
<p>Fixed target · {label} · {checkpoint} · {device}</p>
<div class="layout">
<aside>
<img src="data:image/png;base64,{image}" alt="Exact golf-ball model crop">
<p>Native feature-map grids</p>
<ul>{stage_rows}</ul>
<p>Plane height identifies the stage. Color shows relative positive saliency within each stage.</p>
</aside>
<section aria-label="Interactive ResNet Grad-CAM stage chart">{chart}</section>
</div>
</main>
</body>
</html>
"""


def main():
    config = load_config()
    sample, crop, digest = load_pilot(config)
    checkpoint = config["models"][MODEL]["checkpoint"]
    target = int(sample["imagenet_index"])
    ready = available_devices()
    device = next(name for name in ("cuda", "mps", "cpu") if ready.get(name))
    fallback = None

    print(f"Computing four Grad-CAM maps for {sample['label']} on {device}.", flush=True)
    try:
        maps, delta, source, top1 = calculate_stage_maps(crop, checkpoint, target, device)
    except (RuntimeError, NotImplementedError) as error:
        if device == "cpu":
            raise
        fallback = str(error)
        device = "cpu"
        print(f"Retrying the same fixed target on CPU. {fallback}", flush=True)
        maps, delta, source, top1 = calculate_stage_maps(crop, checkpoint, target, device)

    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    parent = ROOT / "results" / "runs" / "phase10_resnet_cam_stack"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / run_id
    summary = {
        "created_at_utc": now.isoformat(),
        "image_id": sample["image_id"],
        "image_sha256": digest,
        "model": MODEL,
        "checkpoint": checkpoint,
        "device": device,
        "stage_model_source": source,
        "fallback_reason": fallback,
        "target_index": target,
        "target_label": sample["label"],
        "target_source": "pilot ImageNet class",
        "original_top1_index": top1,
        "maximum_logit_difference": delta,
        "display_normalization": "each stage divided by its own positive maximum",
        "stages": {
            name: {"native_shape": list(values.shape), "raw_max": float(values.max())}
            for name, values in maps.items()
        },
        "configuration_sha256": stable_hash(config),
        "versions": {name: version(name) for name in ("torch", "torchvision", "plotly")},
    }

    with TemporaryDirectory(prefix=".staging-", dir=parent) as directory:
        staging = Path(directory)
        np.savez_compressed(staging / "stage_maps.npz", **maps)
        (staging / "resnet_cam_stack.html").write_text(make_viewer(crop, maps, summary), encoding="utf-8")
        (staging / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        staging.rename(destination)

    for name, values in maps.items():
        print(f"{name}: {values.shape[0]} × {values.shape[1]} · raw peak {values.max():.6g}")
    print(f"Maximum logit difference: {delta:.6g}")
    print(f"Saved run: {destination.relative_to(ROOT)}")
    subprocess.run(["open", str(destination / "resnet_cam_stack.html")], check=True)


if __name__ == "__main__":
    main()

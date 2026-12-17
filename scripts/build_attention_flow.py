"""Extract DeiT-Small attention for one pilot image and export an offline viewer."""

import base64
import csv
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import torch

from ai375.config import ROOT, load_config, stable_hash
from ai375.data import load_rgb, model_crop
from ai375.device import available_devices
from ai375.evaluation.faithfulness import normalized_crop
from app.services.models import get_model


MODEL = "deit_small"


def load_pilot(config):
    path = ROOT / config["data"]["manifest_dir"] / "pilot.csv"
    with path.open(encoding="utf-8", newline="") as source:
        sample = next(
            (row for row in csv.DictReader(source) if row["label"].strip().lower() == "golf ball"),
            None,
        )
    if sample is None:
        raise ValueError("The pilot manifest has no golf-ball image.")
    image_path = ROOT / sample["relative_path"]
    crop = model_crop(load_rgb(image_path)).convert("RGB")
    return sample, crop, sha256(image_path.read_bytes()).hexdigest()


def capture_attention(crop, checkpoint, device):
    resource = get_model(MODEL, checkpoint, device)
    with resource.lock, torch.no_grad():
        model = resource.classifier.model
        if model.training:
            raise ValueError("Attention capture requires an inference-mode classifier.")
        if getattr(model, "num_prefix_tokens", 0) != 1:
            raise ValueError("This viewer expects a model with exactly one class token.")

        grid = tuple(int(size) for size in model.patch_embed.grid_size)
        layers = [block.attn for block in model.blocks]
        if not layers or any(not hasattr(layer, "fused_attn") or not hasattr(layer, "attn_drop")
                             for layer in layers):
            raise ValueError("The installed DeiT attention modules do not match the capture API.")

        image = normalized_crop(crop, resource.classifier).unsqueeze(0).to(device)
        baseline = model(image).detach().float().cpu()
        original_flags = [layer.fused_attn for layer in layers]
        captured = {}
        handles = []

        def record(block_index):
            def hook(_module, inputs):
                captured[block_index] = inputs[0].detach().float().cpu().numpy()[0].copy()
            return hook

        try:
            for block_index, layer in enumerate(layers):
                layer.fused_attn = False
                handles.append(layer.attn_drop.register_forward_pre_hook(record(block_index)))
            explicit = model(image).detach().float().cpu()
        finally:
            for handle in handles:
                handle.remove()
            for layer, original in zip(layers, original_flags, strict=True):
                layer.fused_attn = original

    max_delta = float((baseline - explicit).abs().max().item())
    if not torch.allclose(baseline, explicit, rtol=2e-4, atol=5e-4):
        raise RuntimeError(f"Attention capture changed the logits beyond tolerance ({max_delta:.6g}).")
    if int(baseline.argmax().item()) != int(explicit.argmax().item()):
        raise RuntimeError("Attention capture changed the top prediction.")
    if len(captured) != len(layers):
        raise ValueError("One or more blocks did not report an attention tensor.")

    weights = np.stack([captured[index] for index in range(len(layers))])
    token_count = 1 + grid[0] * grid[1]
    if weights.ndim != 4 or weights.shape[-2:] != (token_count, token_count):
        raise ValueError(f"Unexpected attention tensor shape {weights.shape} for grid {grid}.")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Attention must contain finite, nonnegative weights.")

    row_error = float(np.max(np.abs(weights.sum(axis=-1, dtype=np.float64) - 1.0)))
    if row_error > 5e-4:
        raise ValueError(f"Attention row sums differ from one by up to {row_error:.6g}.")

    return weights, grid, max_delta, row_error, int(baseline.argmax().item())


def rollout_class_rows(weights):
    """Compose head-mean attention with row-normalized identity residuals."""
    token_count = weights.shape[-1]
    identity = np.eye(token_count, dtype=np.float64)
    combined = identity.copy()
    rows = []
    for attention in weights:
        layer = attention.mean(axis=0, dtype=np.float64) + identity
        layer /= layer.sum(axis=-1, keepdims=True)
        combined = layer @ combined
        rows.append(combined[0].copy())
    return np.stack(rows)


VIEWER_JS = r"""
const plot = document.getElementById("{plot_id}");
const info = document.createElement("section");
info.style.cssText =
    "max-width:1100px;margin:16px auto;color:#e6eef7;font:16px system-ui;padding:0 18px";
document.body.style.cssText = "background:#0b1321;margin:0";
plot.parentNode.insertBefore(info, plot);

const heading = document.createElement("h1");
heading.textContent = "DeiT-Small attention flow";
info.appendChild(heading);

const caption = document.createElement("p");
caption.textContent =
    "Golf-ball pilot · Class-independent for a fixed input and network. " +
    "The vertical axis is the transformer block. Edge weight is shown on hover.";
info.appendChild(caption);

const crop = document.createElement("img");
crop.alt = "Exact golf-ball model crop";
crop.src = "data:image/png;base64," + evidence.crop;
crop.style.cssText = "width:92px;height:92px;object-fit:contain;display:block;margin:8px 0";
info.appendChild(crop);

function select(label, choices, selected) {
    const field = document.createElement("label");
    field.style.cssText = "display:inline-flex;gap:8px;align-items:center;margin:5px 18px 5px 0";
    field.append(label);
    const input = document.createElement("select");
    input.style.cssText = "background:#17253c;color:#edf4ff;padding:6px;border:1px solid #70839a";
    for (const [value, text] of choices) {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = text;
        input.appendChild(option);
    }
    input.value = selected;
    field.appendChild(input);
    info.appendChild(field);
    return input;
}

const mode = select("Connection", [["raw", "Direct class-token attention"],
    ["rollout", "Cumulative rollout"]], "raw");
const block = select("Block", evidence.raw.map((_, index) => [index, index + 1]),
    evidence.raw.length - 1);
const head = select("Head", [["mean", "Head mean"]].concat(
    evidence.raw[0].map((_, index) => [index, index + 1])), "mean");
const top = select("Patches", [[5, 5], [10, 10], [20, 20]], 10);
const detail = document.createElement("p");
info.appendChild(detail);

function redraw() {
    const layer = Number(block.value);
    const useRollout = mode.value === "rollout";
    head.disabled = useRollout;
    const heads = evidence.raw[layer];
    let weights;
    if (useRollout) {
        weights = evidence.rollout[layer];
    } else if (head.value === "mean") {
        weights = heads[0].map((_, patch) =>
            heads.reduce((sum, values) => sum + values[patch], 0) / heads.length);
    } else {
        weights = heads[Number(head.value)];
    }

    const sourceBlock = useRollout ? 0 : layer;
    const selected = weights.map((weight, index) => ({weight, index}))
        .sort((left, right) => right.weight - left.weight || left.index - right.index)
        .slice(0, Number(top.value));

    const lattice = {x: [], y: [], z: []};
    for (let level = 0; level <= evidence.raw.length; level++) {
        for (let patch = 0; patch < weights.length; patch++) {
            lattice.x.push(patch % evidence.columns + 1);
            lattice.y.push(Math.floor(patch / evidence.columns) + 1);
            lattice.z.push(level);
        }
    }

    const lines = {x: [], y: [], z: []};
    const highlights = {x: [], y: [], z: [], text: []};
    for (const patch of selected) {
        const column = patch.index % evidence.columns + 1;
        const row = Math.floor(patch.index / evidence.columns) + 1;
        lines.x.push(column, 0, null);
        lines.y.push(row, 0, null);
        lines.z.push(sourceBlock, layer + 1, null);
        highlights.x.push(column);
        highlights.y.push(row);
        highlights.z.push(sourceBlock);
        highlights.text.push(`Row ${row}, column ${column}<br>Weight ${patch.weight.toPrecision(5)}`);
    }

    detail.textContent = useRollout
        ? `Head-mean rollout from input patches to block ${layer + 1}, including identity residuals.`
        : `Block ${layer + 1} class-token query to patch keys from the preceding plane.`;

    const layout = {
        height: 640, uirevision: "attention-flow", showlegend: false,
        margin: {l: 8, r: 8, b: 8, t: 8},
        paper_bgcolor: "#0b1321", font: {color: "#e6eef7"},
        scene: {
            xaxis: {title: "Crop column", range: [-0.5, evidence.columns + 0.5]},
            yaxis: {title: "Crop row", range: [evidence.rows + 0.5, -0.5]},
            zaxis: {title: "Transformer block", range: [0, evidence.raw.length + 0.5]},
            camera: {eye: {x: 1.6, y: 1.5, z: 1.1}}
        }
    };

    Plotly.react(plot, [
        {...lattice, type: "scatter3d", mode: "markers", hoverinfo: "skip",
            marker: {size: 1.8, color: "#7f9abb", opacity: 0.25}},
        {...lines, type: "scatter3d", mode: "lines", hoverinfo: "skip",
            line: {color: "#48ddcc", width: 3}},
        {...highlights, type: "scatter3d", mode: "markers",
            hovertemplate: "%{text}<extra></extra>", marker: {size: 5, color: "#48ddcc"}},
        {x: [0], y: [0], z: [layer + 1], type: "scatter3d", mode: "markers",
            hovertemplate: "Class token at block %{z}<extra></extra>",
            marker: {size: 8, color: "#f9b459"}}
    ], layout, {responsive: true, displaylogo: false});
}

for (const input of [mode, block, head, top]) input.addEventListener("change", redraw);
redraw();
"""


def build_viewer(crop, raw, rollout, grid):
    buffer = BytesIO()
    crop.save(buffer, format="PNG")
    evidence = {
        "raw": raw[:, :, 1:].tolist(),
        "rollout": rollout[:, 1:].tolist(),
        "rows": grid[0],
        "columns": grid[1],
        "crop": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }
    return pio.to_html(
        go.Figure(), include_plotlyjs=True, full_html=True, auto_play=False,
        post_script="const evidence = " + json.dumps(evidence, allow_nan=False) + ";\n" + VIEWER_JS,
    )


def main():
    config = load_config()
    sample, crop, image_hash = load_pilot(config)
    checkpoint = config["models"][MODEL]["checkpoint"]
    devices = available_devices()
    device = next(name for name in ("cuda", "mps", "cpu") if devices.get(name))
    fallback = None

    print(f"Capturing {checkpoint} attention on {device}.", flush=True)
    try:
        weights, grid, max_delta, row_error, prediction = capture_attention(crop, checkpoint, device)
    except (RuntimeError, NotImplementedError) as error:
        if device == "cpu":
            raise
        fallback = str(error)
        device = "cpu"
        print(f"Retrying the complete capture on CPU. {fallback}", flush=True)
        weights, grid, max_delta, row_error, prediction = capture_attention(crop, checkpoint, device)

    raw = weights[:, :, 0, :]
    rollout = rollout_class_rows(weights)
    if not np.allclose(rollout.sum(axis=-1), 1.0, atol=1e-8):
        raise ValueError("Rollout did not preserve row normalization.")

    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + uuid4().hex[:8]
    parent = ROOT / "results" / "runs" / "phase10_attention_flow"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / run_id

    with TemporaryDirectory(prefix=".staging-", dir=parent) as directory:
        staging = Path(directory)
        np.savez_compressed(
            staging / "attention_flow.npz", raw_class_rows=raw, rollout_class_rows=rollout,
        )
        (staging / "attention_flow.html").write_text(
            build_viewer(crop, raw, rollout, grid), encoding="utf-8",
        )
        (staging / "summary.json").write_text(json.dumps({
            "created_at_utc": now.isoformat(),
            "image_id": sample["image_id"],
            "image_sha256": image_hash,
            "model": MODEL,
            "checkpoint": checkpoint,
            "device": device,
            "fallback_reason": fallback,
            "top_prediction_index": prediction,
            "blocks": weights.shape[0],
            "heads": weights.shape[1],
            "patch_grid": grid,
            "maximum_logit_difference": max_delta,
            "maximum_attention_row_sum_error": row_error,
            "configuration_sha256": stable_hash(config),
            "versions": {name: version(name) for name in ("timm", "torch", "plotly")},
            "array_file": "attention_flow.npz",
            "viewer_file": "attention_flow.html",
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staging.rename(destination)

    viewer = destination / "attention_flow.html"
    print(f"Captured {weights.shape[0]} blocks, {weights.shape[1]} heads on {device}.")
    print(f"Maximum logit difference: {max_delta:.6g}")
    print(f"Saved summary: {(destination / 'summary.json').relative_to(ROOT)}")
    import subprocess
    subprocess.run(["open", str(viewer)], check=True)


if __name__ == "__main__":
    main()

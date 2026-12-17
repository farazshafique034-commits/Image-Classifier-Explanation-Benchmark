"""Cached model resources and session-local predictions for Explain."""

from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from threading import RLock

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import torch

from ai375.config import ROOT
from ai375.data import model_crop
from ai375.device import available_devices
from ai375.evaluation.faithfulness import normalized_crop
from ai375.explanations.attention import deit_attention_maps
from ai375.explanations.cam import grad_cam_pair
from ai375.explanations.scoring import prepare_scoring_map
from ai375.models.classifiers import load_deit, load_resnet


METHODS = {
    "resnet50": ("grad_cam", "grad_cam_plus_plus"),
    "deit_small": ("raw_attention", "attention_rollout"),
}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000


@dataclass
class ModelResource:
    classifier: object
    device: str
    lock: object = field(default_factory=RLock)


@st.cache_resource(show_spinner=False)
def get_model(name: str, checkpoint: str, device: str) -> ModelResource:
    loader = {"resnet50": load_resnet, "deit_small": load_deit}[name]
    classifier = loader(checkpoint)
    classifier.model.to(device).eval()
    return ModelResource(classifier, device)


@st.cache_data(show_spinner=False)
def read_label_file(contents: bytes) -> tuple[str, ...]:
    import json
    labels = json.loads(contents)
    if set(labels) != {str(index) for index in range(1000)}:
        raise ValueError("The ImageNet label index is incomplete.")
    return tuple(labels[str(index)][1].replace("_", " ") for index in range(1000))


def imagenet_labels() -> tuple[str, ...]:
    return read_label_file((ROOT / "data/raw/imagenet_class_index.json").read_bytes())


def decode_model_crop(contents: bytes) -> Image.Image:
    if not contents or len(contents) > MAX_UPLOAD_BYTES:
        raise ValueError("Choose a JPEG, PNG, or WebP image under 15 MiB.")
    try:
        with Image.open(BytesIO(contents)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Supported image types are JPEG, PNG, and WebP.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Choose an image with at most 24 megapixels.")
            rgb = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ValueError("The image could not be decoded. Try a fresh image export.") from error
    return model_crop(rgb)


def _preferred_device(requested: str) -> str:
    devices = available_devices()
    if requested == "auto":
        return next(device for device, available in devices.items() if available)
    if devices.get(requested):
        return requested
    raise ValueError(f"{requested.upper()} is unavailable in this PyTorch environment.")


def _score_case(case: dict, device: str) -> np.ndarray:
    resource = get_model(case["model"], case["checkpoint"], device)
    with resource.lock, torch.no_grad():
        tensor = normalized_crop(case["crop"], resource.classifier)
        inputs = tensor.unsqueeze(0).to(device)
        logits = resource.classifier.model(inputs).detach().float().cpu()
    if logits.shape != (1, 1000) or not torch.isfinite(logits).all():
        raise RuntimeError("The classifier returned invalid logits.")
    return logits[0].softmax(dim=0).numpy()


def _switch_to_cpu(case: dict, error: Exception) -> None:
    if case["requested"] != "auto" or case["device"] == "cpu":
        raise error
    failed_device = case["device"]
    probabilities = _score_case(case, "cpu")
    case.update(
        device="cpu",
        probabilities=probabilities,
        fallback_message=f"{failed_device.upper()} failed during model work. This image was rescored on CPU.",
        fallback_detail=str(error),
        maps={},
    )


def session_case(contents: bytes, name: str, checkpoint: str, requested: str) -> dict:
    image_hash = sha256(contents).hexdigest()
    key = (image_hash, name, checkpoint, requested)
    saved = st.session_state.get("explain_case")
    if saved is not None and saved["key"] == key:
        return saved

    case = {
        "key": key, "image_hash": image_hash, "model": name, "checkpoint": checkpoint,
        "requested": requested, "device": _preferred_device(requested),
        "crop": decode_model_crop(contents), "maps": {}, "fallback_message": "",
    }
    try:
        case["probabilities"] = _score_case(case, case["device"])
    except (RuntimeError, NotImplementedError) as error:
        _switch_to_cpu(case, error)

    st.session_state["explain_case"] = case
    return case


def _native_maps(case: dict, target: int) -> dict:
    resource = get_model(case["model"], case["checkpoint"], case["device"])
    with resource.lock:
        tensor = normalized_crop(case["crop"], resource.classifier)
        inputs = tensor.unsqueeze(0).to(resource.device)
        if case["model"] == "resnet50":
            output = grad_cam_pair(resource.classifier.model, inputs, target)
        else:
            output = deit_attention_maps(resource.classifier.model, inputs)
    return output


def explain_case(case: dict, target: int, method: str, patch_size: int) -> dict:
    if method not in METHODS[case["model"]] or not 0 <= target < 1000:
        raise ValueError("The selected model, explanation method, or target is invalid.")

    # Both CNN methods share a gradient pass. Both DeiT maps share an attention pass.
    class_key = target if case["model"] == "resnet50" else None
    cache_key = (class_key, patch_size)
    if cache_key not in case["maps"]:
        try:
            output = _native_maps(case, target)
        except (RuntimeError, NotImplementedError) as error:
            _switch_to_cpu(case, error)
            output = _native_maps(case, target)

        prepared = {
            name: prepare_scoring_map(output[name], case["crop"].width, patch_size)
            for name in METHODS[case["model"]]
        }
        if len(case["maps"]) >= 8:
            case["maps"].pop(next(iter(case["maps"])))
        case["maps"][cache_key] = prepared
    return case["maps"][cache_key][method]

"""Load the project checkpoints and expose consistent input preprocessing."""

from dataclasses import dataclass
from pathlib import Path

import timm
import torch
from timm.data import resolve_model_data_config
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms import functional as TF

from ai375.data import CROP_SIZE, load_rgb, model_crop
from ai375.models.resnet import ResNet50


@dataclass
class Classifier:
    name: str
    checkpoint: str
    model: torch.nn.Module
    mean: tuple[float, ...]
    std: tuple[float, ...]
    verification: dict

    def input_tensor(self, image_path: Path) -> torch.Tensor:
        """Create the normalized CHW input from the shared RGB crop."""
        crop = model_crop(load_rgb(image_path))
        pixels = TF.pil_to_tensor(crop).float().div_(255.0)
        return TF.normalize(pixels, self.mean, self.std)


def load_resnet(checkpoint: str) -> Classifier:
    print(f"Loading ResNet-50 weights: {checkpoint}", flush=True)
    weights = ResNet50_Weights[checkpoint]
    reference = resnet50(weights=weights).cpu().eval()

    model = ResNet50(num_classes=1000).cpu().eval()
    model.load_state_dict(reference.state_dict(), strict=True)

    # Use two fixed inputs and compare all 1,000 logits on CPU.
    ramp = torch.linspace(-1.0, 1.0, 3 * CROP_SIZE * CROP_SIZE)
    ramp = ramp.reshape(3, CROP_SIZE, CROP_SIZE)
    fixture = torch.stack((ramp, ramp.flip(-1)))
    with torch.inference_mode():
        expected = reference(fixture)
        actual = model(fixture)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    maximum_error = float((actual - expected).abs().max().item())
    print(f"ResNet reference check passed. Max logit difference: {maximum_error:.8g}", flush=True)

    preprocessing = weights.transforms()
    return Classifier(
        "resnet50", checkpoint, model,
        tuple(preprocessing.mean), tuple(preprocessing.std),
        {
            "strict_weight_load": True,
            "reference_logits_match": True,
            "device": "cpu",
            "fixture_images": fixture.shape[0],
            "logits_per_image": actual.shape[1],
            "max_abs_logit_difference": maximum_error,
            "rtol": 1e-5,
            "atol": 1e-6,
        },
    )


def load_deit(checkpoint: str) -> Classifier:
    print(f"Loading DeiT-Small weights: {checkpoint}", flush=True)
    model = timm.create_model(checkpoint, pretrained=True).cpu().eval()
    settings = resolve_model_data_config(model)
    if tuple(settings["input_size"]) != (3, CROP_SIZE, CROP_SIZE):
        raise ValueError(f"Unexpected DeiT input size: {settings['input_size']}")

    patch_size = tuple(model.patch_embed.patch_size)
    if patch_size != (16, 16) or model.num_prefix_tokens != 1 or model.num_classes != 1000:
        raise ValueError("The loaded DeiT checkpoint does not match the project's architecture.")

    return Classifier(
        "deit_small", checkpoint, model,
        tuple(settings["mean"]), tuple(settings["std"]),
        {
            "class_count": model.num_classes,
            "patch_size": list(patch_size),
            "image_patch_count": model.patch_embed.num_patches,
            "prefix_tokens": model.num_prefix_tokens,
        },
    )

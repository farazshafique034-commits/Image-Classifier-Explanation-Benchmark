"""Verify the PyTorch environment and save the Phase 2, Part 1 report."""

import argparse
from datetime import datetime, timezone
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys

import torch
from torch.nn import functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "results" / "runs" / "phase2_part1_environment.json"

# Distribution names can differ from their Python import names.
PROJECT_PACKAGES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "timm": "timm",
    "numpy": "numpy",
    "pandas": "pandas",
    "Pillow": "PIL",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "streamlit": "streamlit",
    "plotly": "plotly",
    "pytest": "pytest",
}


def available_devices() -> dict[str, bool]:
    """Return PyTorch device availability in the preferred order."""
    return {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }


def verify_packages() -> dict[str, str]:
    """Import the project dependencies and collect their exact versions."""
    installed = {}
    for package, module in PROJECT_PACKAGES.items():
        try:
            import_module(module)
            installed[package] = version(package)
        except Exception as error:
            raise RuntimeError(f"Package check failed for {package}: {error}") from error
    return installed


def convolution_check(device: str) -> dict:
    """Compare a small convolution and input gradient with known values."""
    with torch.enable_grad():
        image = torch.tensor(
            [[[[1.0, 2.0], [3.0, 4.0]]]],
            dtype=torch.float32,
            device=device,
            requires_grad=True,
        )
        kernel = torch.tensor(
            [[[[1.0, 0.0], [0.0, 2.0]]]],
            dtype=torch.float32,
            device=device,
        )
        score = F.conv2d(image, kernel).relu().sum()
        (gradient,) = torch.autograd.grad(score, image)

    score_cpu = score.detach().cpu()
    gradient_cpu = gradient.detach().cpu().reshape(2, 2)

    # The score is 1 × 1 + 4 × 2 = 9. ReLU leaves this positive score intact.
    torch.testing.assert_close(score_cpu, torch.tensor(9.0))
    torch.testing.assert_close(
        gradient_cpu,
        torch.tensor([[1.0, 0.0], [0.0, 2.0]]),
    )

    return {
        "forward_score": score_cpu.item(),
        "input_gradient": gradient_cpu.tolist(),
    }


def verify_device(requested: str = "auto") -> dict:
    """Verify the requested device or try CUDA, MPS, and CPU in that order."""
    available = available_devices()
    if requested == "auto":
        candidates = [name for name, ready in available.items() if ready]
    elif available.get(requested):
        candidates = [requested]
    else:
        raise RuntimeError(f"Requested device is unavailable: {requested}")

    preferred = candidates[0]
    failures = {}
    for device in candidates:
        try:
            measurement = convolution_check(device)
        except (RuntimeError, NotImplementedError, AssertionError) as error:
            failures[device] = str(error)
            print(f"{device.upper()} check failed: {error}", file=sys.stderr)
            continue

        return {
            "requested": requested,
            "available": available,
            "preferred": preferred,
            "verified": device,
            "fallback_reason": failures.get(preferred),
            "failed_checks": failures,
            **measurement,
        }

    raise RuntimeError("No requested device passed the convolution and gradient check.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    arguments = parser.parse_args()

    try:
        packages = verify_packages()
        device = verify_device(arguments.device)
        report = {
            "phase": "2.1",
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "virtual_environment_active": sys.prefix != sys.base_prefix,
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "mps_operator_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
            "packages": packages,
            "device": device,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except (RuntimeError, OSError) as error:
        print(f"Phase 2, Part 1 failed: {error}", file=sys.stderr)
        return 1

    print(f"Python: {report['python_version']} ({sys.executable})")
    print(f"Verified device: {device['verified']}")
    print(f"Forward score: {device['forward_score']}")
    print(f"Input gradient: {device['input_gradient']}")
    print(f"Saved report: {REPORT_PATH.relative_to(PROJECT_ROOT)}")
    print("Phase 2, Part 1 complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

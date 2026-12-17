"""Read saved experiment evidence for the Streamlit pages."""

from dataclasses import dataclass
import json
from pathlib import Path

from ai375.config import ROOT, sha256_file


RUNS = ROOT / "results" / "runs"

MODEL_NAMES = {"resnet50": "ResNet-50", "deit_small": "DeiT-Small"}
METHOD_NAMES = {
    "grad_cam": "Grad-CAM", "grad_cam_plus_plus": "Grad-CAM++",
    "raw_attention": "Raw attention", "attention_rollout": "Attention rollout",
}


@dataclass(frozen=True)
class Evidence:
    study: dict
    baseline: dict
    costs: dict
    study_path: Path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_project_path(relative):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("A saved result refers to a file outside the project.")
    return path


def latest_report(directory):
    pointer = read_json(RUNS / directory / "latest.json")
    path = resolve_project_path(pointer["summary"])
    return path, read_json(path)


def load_evidence():
    study_path, study = latest_report("phase5_faithfulness")
    _, costs = latest_report("phase5_explanation_cost")
    baseline_path = resolve_project_path(costs["source_baseline"])
    if (
        costs["config_sha256"] != study["config_sha256"]
        or costs["source_study"] != study_path.relative_to(ROOT).as_posix()
        or sha256_file(baseline_path) != study["baseline_summary_sha256"]
    ):
        raise ValueError("The saved study, baseline, and costs belong to different runs.")
    return Evidence(study, read_json(baseline_path), costs, study_path)

"""Read the audited run artifacts used by Home."""

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re


BASELINE_SUMMARY = Path("results/runs/phase3_baseline/5a0558b68579ada4/summary.json")
BENCHMARK_RUN = Path("results/runs/phase5_faithfulness/20261217T065555636374Z")
PAIRED_SUMMARY = BENCHMARK_RUN / "paired_summary.csv"
PAIRED_FIGURE = BENCHMARK_RUN / "paired_differences.png"
FILL_SUMMARY = BENCHMARK_RUN / "fill_sensitivity.csv"
PHASE5_LOG = Path("results/logs/phase5_parts2_4.log")
PILOT_GALLERY = Path(
    "results/runs/phase4_cnn/20261217T064044163831Z/cnn_pilot_gallery.png"
)
COST_SUMMARY = Path(
    "results/runs/phase5_explanation_cost/20261217T070005113324Z/timing_summary.csv"
)

MODEL_LABELS = {"resnet50": "ResNet-50", "deit_small": "DeiT-Small"}
METHOD_PAIRS = {
    "resnet50": ("grad_cam_plus_plus", "grad_cam"),
    "deit_small": ("attention_rollout", "raw_attention"),
}

COUNT_FIELDS = (
    "n", "n_pairs", "n_images", "num_images", "n_samples", "samples",
    "images", "count", "total", "image_count", "sample_count",
)


@dataclass(frozen=True)
class Accuracy:
    images: int
    top1: float


@dataclass(frozen=True)
class Contrast:
    model: str
    curve: str
    candidate: str
    reference: str
    mean: float
    lower: float
    upper: float
    images: int


def token(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold().replace("+", "plus"))


def field(row: dict, *names: str) -> object | None:
    keys = {token(key): value for key, value in row.items()}
    for name in names:
        value = keys.get(token(name))
        if value is not None and value != "":
            return value
    return None


def number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def count(row: dict) -> int | None:
    value = number(field(row, *COUNT_FIELDS))
    return int(value) if value is not None and value > 0 and value.is_integer() else None


def model_id(value: object) -> str | None:
    text = token(value)
    if text.startswith("resnet50"):
        return "resnet50"
    if text.startswith("deitsmall"):
        return "deit_small"
    return None


def read_csv(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, UnicodeError, csv.Error):
        return []


def dictionary_records(data: object, labels: tuple[str, ...] = ()):
    if isinstance(data, list):
        for item in data:
            yield from dictionary_records(item, labels)
    elif isinstance(data, dict):
        context = labels + tuple(
            str(data[key]) for key in ("model", "model_id", "model_key", "split", "subset")
            if isinstance(data.get(key), str)
        )
        yield data, context
        for key, value in data.items():
            if isinstance(value, (dict, list)):
                yield from dictionary_records(value, (*context, key))


def saved_accuracy(root: Path) -> dict[str, Accuracy]:
    try:
        summary = json.loads((root / BASELINE_SUMMARY).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

    matches: dict[str, set[Accuracy]] = {}
    for row, context in dictionary_records(summary):
        labels = {token(label) for label in context}
        if not labels.intersection({"benchmark", "heldoutbenchmark", "benchmark50"}):
            continue
        identifiers = {value for label in context if (value := model_id(label))}
        if len(identifiers) != 1:
            continue

        n = count(row)
        correct = number(field(row, "top1_correct", "correct_top1", "top1_hits", "num_top1_correct"))
        rate = number(field(row, "top1_accuracy", "top1_acc", "top1_rate", "top1", "acc1"))
        percent = number(field(row, "top1_percent", "top1_pct", "top1_accuracy_pct"))
        if n is None:
            continue
        if correct is not None and correct.is_integer() and 0 <= correct <= n:
            rate = correct / n
        elif percent is not None:
            rate = percent / 100
        elif rate is not None and 1 < rate <= 100:
            rate /= 100

        if rate is not None and 0 <= rate <= 1:
            matches.setdefault(identifiers.pop(), set()).add(Accuracy(n, rate))

    return {key: next(iter(values)) for key, values in matches.items() if len(values) == 1}


def make_contrast(model, curve, estimate, low, high, n) -> Contrast | None:
    if model not in METHOD_PAIRS or curve not in {"deletion", "insertion"}:
        return None
    values = [number(value) for value in (estimate, low, high)]
    if any(value is None or not -1 <= value <= 1 for value in values) or n is None:
        return None
    mean, lower, upper = values
    if lower > upper:
        return None
    candidate, reference = METHOD_PAIRS[model]
    return Contrast(model, curve, candidate, reference, mean, lower, upper, n)


def saved_contrasts(root: Path) -> tuple[list[Contrast], Path]:
    rows: dict[tuple[str, str], set[Contrast]] = {}
    for row in read_csv(root / PAIRED_SUMMARY):
        if "fillswap" in token(field(row, "scope", "subset", "analysis", "group")):
            continue
        model = model_id(field(row, "model", "model_id", "model_key"))
        curve = token(field(row, "mode", "curve", "metric", "test", "experiment"))
        curve = {"deletionauc": "deletion", "insertionauc": "insertion"}.get(curve, curve)
        if model not in METHOD_PAIRS:
            continue

        expected_candidate, expected_reference = METHOD_PAIRS[model]
        candidate = field(row, "candidate", "candidate_method", "method_b")
        reference = field(row, "reference", "reference_method", "method_a")
        if candidate is not None and token(candidate) != token(expected_candidate):
            continue
        if reference is not None and token(reference) != token(expected_reference):
            continue

        contrast = make_contrast(
            model,
            curve,
            field(row, "mean_advantage", "mean_candidate_advantage", "mean_difference", "mean_diff", "mean_delta", "mean", "estimate"),
            field(row, "ci_low", "ci_lower", "lower_ci", "bootstrap_low", "low", "lower"),
            field(row, "ci_high", "ci_upper", "upper_ci", "bootstrap_high", "high", "upper"),
            count(row),
        )
        if contrast is not None:
            rows.setdefault((contrast.model, contrast.curve), set()).add(contrast)

    contrasts = [next(iter(group)) for group in rows.values() if len(group) == 1]
    if contrasts:
        return contrasts, PAIRED_SUMMARY

    try:
        log = (root / PHASE5_LOG).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return [], PAIRED_SUMMARY

    binding = f"Saved study report: {BENCHMARK_RUN.as_posix()}/summary.json"
    if binding not in log:
        return [], PAIRED_SUMMARY

    pattern = re.compile(
        r"^(resnet50|deit_small)\s*/\s*(deletion|insertion):\s+(\S+)"
        r"\s+advantage\s+([+\-\d.]+), interval\s+\[([+\-\d.]+),\s*([+\-\d.]+)\], n=(\d+)\s*$",
        re.MULTILINE,
    )
    for model, curve, candidate, mean, low, high, n in pattern.findall(log.split(binding, 1)[0]):
        if token(candidate) != token(METHOD_PAIRS[model][0]):
            continue
        contrast = make_contrast(model, curve, mean, low, high, int(n) or None)
        if contrast is not None:
            rows.setdefault((model, curve), set()).add(contrast)
    return [next(iter(group)) for group in rows.values() if len(group) == 1], PHASE5_LOG


def saved_fill_count(root: Path) -> int | None:
    rows = read_csv(root / FILL_SUMMARY)
    image_ids = {
        str(image_id) for row in rows
        if (image_id := field(row, "image_id", "sample_id")) is not None
    }
    if image_ids:
        return len(image_ids)
    counts = {n for row in rows if (n := count(row)) is not None}
    return next(iter(counts)) if len(counts) == 1 else None

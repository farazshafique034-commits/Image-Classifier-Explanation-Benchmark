"""Session-scoped ImageNet target policy for live exploration."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite


AUTO = "Automatic (top prediction)"
ALTERNATIVE = "Choose from top five"
ADVANCED = "Search all ImageNet classes"
INHERITED = "Use target from Explain"
UPLOAD_NOTICE = (
    "ImageNet scope has not been checked. These scores rank the model's fixed "
    "ImageNet labels, even when your image shows something outside that vocabulary."
)
MEDICAL_NOTICE = (
    "These classifiers do not recognize medical findings. Any map shows the "
    "model's response to an ImageNet label. Do not use it for diagnosis or care."
)


@dataclass(frozen=True)
class Target:
    index: int
    mode: str


def ranked_classes(probabilities, excluded=()):
    """Rank by probability, breaking ties with the lower ImageNet index."""
    scores = [float(value) for value in probabilities]
    if not scores or any(not isfinite(value) or not 0 <= value <= 1 for value in scores):
        raise ValueError("The classifier did not return usable class probabilities.")
    excluded = set(excluded)
    return tuple(sorted(
        (index for index in range(len(scores)) if index not in excluded),
        key=lambda index: (-scores[index], index),
    ))


def selection_namespace(state, name, identity):
    """Give widgets a fresh key on every context change, even for A → B → A."""
    key = f"iceb_widget_context_{name}"
    previous, version = state.get(key, (None, 0))
    if previous != identity:
        version += 1
        state[key] = (identity, version)
    return f"iceb_{name}_{version}"


def discard_explanation(state):
    """Withdraw the live case and its region selections without deleting saved runs."""
    for key in (
        "active_explanation",
        "explain_ab_draft",
        "ai375_pending_lab_patch_pair",
        "ai375_applied_lab_patch_pair",
    ):
        state.pop(key, None)


def published_explanation(state):
    """Read only a completed Explain result with a matching prediction snapshot."""
    active = state.get("active_explanation")
    record = state.get("_vel_explain_case")
    if not isinstance(active, Mapping) or not isinstance(record, tuple) or len(record) != 2:
        return None
    case = record[1]
    if not isinstance(case, Mapping) or "key" not in case or active.get("case_key") != case["key"]:
        return None
    case_fields = ("image_hash", "model", "checkpoint", "device")
    if any(field not in case or active.get(field) != case[field] for field in case_fields):
        return None
    if not {"prepared", "target_index", "target_label", "method", "crop"} <= active.keys():
        return None
    return active, case


def publish_explanation(state, active):
    fields = ("case_key", "device", "target_index", "method", "patch_size", "input_context", "source_kind")
    previous = state.get("active_explanation") or {}
    if any(previous.get(field) != active.get(field) for field in fields):
        discard_explanation(state)
    state["active_explanation"] = active


def choose_target(ui, labels, scores, key, *, title="Target", excluded=(), imported=None):
    """Share one target policy between Explain and Compare.

    The Radio determines intent; only explicit alternate modes show a class picker.
    """
    ranked = ranked_classes(scores, excluded)
    if len(labels) != len(scores) or not ranked:
        raise ValueError("No valid target class is available.")
    automatic_label = "Automatic (best remaining)" if excluded else AUTO
    alternative_label = "Choose from five eligible labels" if excluded else ALTERNATIVE
    modes = [automatic_label, alternative_label, ADVANCED]
    if imported is not None and imported in ranked:
        modes.insert(0, INHERITED)
    mode = ui.radio(f"{title} mode", modes, key=f"{key}_mode")
    if mode == automatic_label:
        return Target(ranked[0], AUTO)
    if mode == INHERITED:
        return Target(imported, INHERITED)
    options = ranked[:5] if mode == alternative_label else tuple(sorted(ranked))
    target = ui.selectbox(
        f"{title} class",
        options,
        index=options.index(ranked[0]),
        format_func=lambda index: f"{labels[index]} · {scores[index]:.2%} · #{index}",
        key=f"{key}_{'top5' if mode == alternative_label else 'all'}",
    )
    return Target(int(target), ALTERNATIVE if mode == alternative_label else ADVANCED)


def upload_context(ui, key, *, source_kind):
    """Ask only for declared context. No OOD decision is inferred from the scores."""
    if source_kind != "Upload":
        return "Benchmark sample", True
    ui.caption(UPLOAD_NOTICE)
    ui.caption(MEDICAL_NOTICE)
    context = ui.selectbox(
        "Image context (optional)",
        ("Unspecified", "Ordinary photograph", "Unfamiliar or abstract", "Medical image"),
        key=f"{key}_input_context",
    )
    if context == "Medical image":
        ui.warning(MEDICAL_NOTICE)
        accepted = ui.checkbox(
            "Continue for experimental ImageNet analysis",
            key=f"{key}_medical_ack",
        )
        return context, accepted
    return context, True


def show_inherited_scope(ui, active):
    if active.get("source_kind") == "Upload":
        ui.caption(f"Declared image context: {active.get('input_context', 'Unspecified')}.")
        ui.caption(UPLOAD_NOTICE)
        ui.caption(MEDICAL_NOTICE)

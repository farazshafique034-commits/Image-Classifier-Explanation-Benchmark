"""Check Explain's session reuse and display-only image operations."""

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path

from PIL import Image
import pytest


@pytest.fixture(scope="module")
def page():
    default = Path(__file__).resolve().parents[1] / "app/pages/1_Explain.py"
    source = Path(os.environ.get("AI375_EXPLAIN_TEST_PAGE", str(default)))
    spec = spec_from_file_location("ai375_explain_workbench_test_page", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_case_reused_until_input_changes(page, monkeypatch):
    calls = []

    def make_case(contents, model, checkpoint, device):
        calls.append((contents, model, checkpoint, device))
        return {"key": contents, "device": device}

    monkeypatch.setattr(page, "session_case", make_case)
    state = {}
    first = page.get_case(state, b"image-a", "resnet50", "checkpoint", "auto")
    assert page.get_case(state, b"image-a", "resnet50", "checkpoint", "auto") is first
    assert len(calls) == 1

    page.get_case(state, b"image-b", "resnet50", "checkpoint", "auto")
    assert len(calls) == 2


def test_explanation_reused_for_same_case_target_and_method(page, monkeypatch):
    calls = []

    def make_map(case, target, method, patch_size):
        calls.append((target, method, patch_size))
        return {"target": target}

    monkeypatch.setattr(page, "explain_case", make_map)
    prepared = {"target": 4}
    case = {"key": "image-a", "device": "cpu"}
    state = {"active_explanation": {
        "case_key": "image-a", "device": "cpu", "target_index": 4,
        "method": "grad_cam", "patch_size": 16, "prepared": prepared,
    }}

    assert page.get_explanation(state, case, 4, "grad_cam", 16) is prepared
    assert calls == []
    assert page.get_explanation(state, case, 8, "grad_cam", 16) == {"target": 8}
    assert calls == [(8, "grad_cam", 16)]


def test_grayscale_preserves_alpha_and_source(page):
    source = Image.new("RGBA", (2, 2), (255, 0, 0, 90))
    gray = page.grayscale_preview(source)
    red, green, blue, alpha = gray.getpixel((0, 0))

    assert red == green == blue
    assert alpha == 90
    assert source.getpixel((0, 0)) == (255, 0, 0, 90)


def test_safe_picker_marks_the_one_based_patch(page):
    source = Image.new("RGB", (8, 8), (0, 0, 0))
    marked = page.marked_crop(source, side=2, selected=(2, 1))

    assert marked.size == source.size
    assert marked.getpixel((0, 4)) == (34, 211, 238)
    assert marked.getpixel((4, 0)) == (0, 0, 0)
    assert source.getpixel((0, 4)) == (0, 0, 0)

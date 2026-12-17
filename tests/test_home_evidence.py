"""Check that Home reads measurements and respects Safe mode."""

from app.services import design_system as design
from app.services import home_evidence as evidence


def test_reads_saved_benchmark_and_paired_contrast(tmp_path):
    baseline = tmp_path / evidence.BASELINE_SUMMARY
    baseline.parent.mkdir(parents=True)
    baseline.write_text(
        '{"resnet50":{"pilot":{"n":2,"top1_correct":2},'
        '"benchmark":{"n":10,"top1_correct":7}}}',
        encoding="utf-8",
    )
    paired = tmp_path / evidence.PAIRED_SUMMARY
    paired.parent.mkdir(parents=True)
    paired.write_text(
        "model,mode,candidate,reference,n,mean_advantage,ci_low,ci_high\n"
        "deit_small,deletion,attention_rollout,raw_attention,10,-0.04,-0.08,-0.01\n",
        encoding="utf-8",
    )
    accuracy = evidence.saved_accuracy(tmp_path)
    contrasts, source = evidence.saved_contrasts(tmp_path)
    assert accuracy["resnet50"] == evidence.Accuracy(10, 0.7)
    assert source == evidence.PAIRED_SUMMARY
    assert contrasts[0].mean == -0.04
    assert contrasts[0].images == 10


def test_missing_artifacts_produce_empty_evidence(tmp_path):
    assert evidence.saved_accuracy(tmp_path) == {}
    assert evidence.saved_contrasts(tmp_path)[0] == []
    assert evidence.saved_fill_count(tmp_path) is None


def test_safe_mode_disables_stylesheet(monkeypatch):
    monkeypatch.setenv("AI375_SAFE_MODE", "1")
    rendered = []
    monkeypatch.setattr(design.st, "html", rendered.append)
    design.inject_css()
    assert rendered == []

"""Load presentation evidence for the active benchmark and package downloads."""

from io import BytesIO
import zipfile

from ai375.config import ROOT, sha256_file
from app.services.results import read_json, resolve_project_path


DEMO_REPORT = ROOT / "results/runs/phase7_demo_preflight.json"
AUDIT_REPORT = ROOT / "results/runs/phase7_saved_evidence_audit.json"


def current_report(path, evidence):
    if not path.is_file():
        return None
    report = read_json(path)
    if report.get("status") == "passed" and report.get("study_sha256") == sha256_file(evidence.study_path):
        return report
    return None


def evidence_zip(evidence):
    study_dir = evidence.study_path.parent
    files = {
        f"benchmark/{name}": study_dir / name
        for name in (
            "summary.json", "curves.csv", "image_auc.csv", "paired_method_differences.csv",
            "paired_summary.csv", "control_summary.csv", "fill_sensitivity.csv", "paired_differences.png",
        )
        if (study_dir / name).is_file()
    }
    files["baseline/summary.json"] = resolve_project_path(evidence.costs["source_baseline"])

    if current_report(AUDIT_REPORT, evidence):
        files["verification/saved_evidence_audit.json"] = AUDIT_REPORT
    demo = current_report(DEMO_REPORT, evidence)
    if demo:
        files["verification/demo_preflight.json"] = DEMO_REPORT
        files["demo/golf_ball_case.png"] = resolve_project_path(demo["presenter_figure"])

    output = BytesIO()
    with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, arcname=name)
    return output.getvalue()

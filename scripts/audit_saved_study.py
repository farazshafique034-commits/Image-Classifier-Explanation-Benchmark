"""Verify saved study data before the dashboard is opened."""

from datetime import datetime, timezone
import sys

from ai375.config import ROOT, save_json, sha256_file
from ai375.evaluation.faithfulness import verify_curve_protocol
from app.services.benchmark import AUDIT_PATH, audit_curves, audit_pairs, study_tables
from app.services.results import latest_report


def main():
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "status": "failed"}
    try:
        evidence, tables, predictions, manifest, config = study_tables()
        report["study_sha256"] = sha256_file(evidence.study_path)
        verify_curve_protocol()
        metrics, cases = audit_curves(evidence, tables, predictions, manifest, config)
        pairs, matched_fills = audit_pairs(evidence, tables, config, metrics, cases)
        resnet = evidence.baseline["model_checks"]["resnet50"]
        if not (resnet["strict_weight_load"] and resnet["reference_logits_match"]):
            raise ValueError("Saved ResNet reference verification did not pass.")

        _, deit = latest_report("phase4_deit")
        if deit["config_sha256"] != evidence.study["config_sha256"]:
            raise ValueError("The saved DeiT pilot explanation check uses another configuration.")

        report.update(
            status="passed",
            checks=[
                "Frozen manifests and baseline prediction IDs",
                "Fixed target classes, patch levels, and shared curve endpoints",
                "Random and center-first control coverage",
                "AUC and within-image control margins",
                "Paired method differences and stratified bootstrap intervals",
                "Matched substitution-fill comparisons",
                "Toy perturbation direction and model reference evidence",
            ],
            curve_points=len(tables["curves"]),
            method_auc_rows=len(metrics),
            paired_rows=pairs,
            matched_fill_rows=matched_fills,
            resnet_max_logit_difference=resnet["max_abs_logit_difference"],
            deit_max_attention_logit_difference=deit["max_explicit_attention_logit_difference"],
        )
    except Exception as error:
        report["error"] = str(error)
        save_json(AUDIT_PATH, report)
        print(f"Evidence audit failed: {error}", file=sys.stderr)
        return 1

    save_json(AUDIT_PATH, report)
    for check in report["checks"]:
        print(f"PASS  {check}")
    print(f"Audited {report['curve_points']:,} curve points and {pairs} paired rows.")
    print(f"Saved audit: {AUDIT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

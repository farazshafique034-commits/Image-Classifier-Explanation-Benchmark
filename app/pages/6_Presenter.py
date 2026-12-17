"""A compact presentation view backed by the saved evidence."""

from pathlib import Path as _ICEBPath

import pandas as pd
import streamlit as st

from app.services.presentation import AUDIT_REPORT, DEMO_REPORT, current_report, evidence_zip
from app.services.results import METHOD_NAMES, load_evidence, resolve_project_path


st.set_page_config(page_title='Presenter | Image Classifier Explanation Benchmark (ICEB)', layout="wide")
st.title("Presenter")

try:
    evidence = load_evidence()
    demo = current_report(DEMO_REPORT, evidence)
    audit = current_report(AUDIT_REPORT, evidence)
except (OSError, ValueError, KeyError) as error:
    st.error(f"Could not read saved presenter evidence. {error}")
    st.stop()

step = st.radio(
    "Show", ("Region experiment", "Benchmark finding", "Verification"),
    horizontal=True,
)

if step == "Region experiment":
    if demo:
        st.image(str(resolve_project_path(demo["presenter_figure"])),
                 caption="Same fixed target and equal-area masks on the golf-ball sample.")
        st.caption(f"{demo['patches_per_region']} patches per region · Development mean color")
    else:
        st.info("Run the local demo preflight to prepare the saved golf-ball example.")
    st.page_link((_ICEBPath(__file__).resolve().parents[1] / "pages/3_Experiment_Lab.py"), label="Open the live Experiment Lab")

elif step == "Benchmark finding":
    study = evidence.study
    primary = study["primary_contrast"]
    comparison = next(
        row for row in study["paired_summary"]
        if row["model"] == primary["model"] and row["mode"] == "deletion"
        and row["condition"] == "primary"
    )
    candidate = METHOD_NAMES[comparison["candidate"]]
    reference = METHOD_NAMES[comparison["reference"]]
    st.metric(f"{candidate} advantage over {reference}", f"{comparison['mean']:+.4f} AUC")
    level = study["evaluation"]["confidence_level"]
    low, high = comparison["ci_low"], comparison["ci_high"]
    if low is not None and high is not None:
        st.write(f"{level:.0%} paired interval **[{low:+.4f}, {high:+.4f}]** on **{comparison['paired_images']} images**.")
    st.caption(f"Positive values favor {candidate}. Negative values favor {reference}.")
    st.image(str(evidence.study_path.with_name("paired_differences.png")),
             caption="Image-level effects and paired intervals.")
    st.page_link((_ICEBPath(__file__).resolve().parents[1] / "pages/4_Benchmark_Dashboard.py"), label="Open the full benchmark")

else:
    if audit and demo:
        st.success(f"Evidence audit passed. Verified {audit['curve_points']:,} saved curve points.")
        st.dataframe(pd.DataFrame({"Offline preflight checks": demo["checks"]}), hide_index=True)
        st.caption(f"Preflight time (UTC) {demo['checked_at_utc']}")
    else:
        st.info("A current audit and demo preflight are required for this verification view.")
    st.page_link((_ICEBPath(__file__).resolve().parents[1] / "pages/5_Failures_and_Sanity_Checks.py"), label="Review failure cases")

st.download_button("Download evidence bundle", evidence_zip(evidence),
                   file_name="AI375_Project19_evidence.zip", mime="application/zip")
st.caption(f"Benchmark run {evidence.study_path.parent.name}")

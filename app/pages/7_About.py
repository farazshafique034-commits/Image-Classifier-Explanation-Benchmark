"""Project scope, controlled evaluation, and research sources."""

import streamlit as st

from app.services.results import load_evidence


st.set_page_config(page_title='About | Image Classifier Explanation Benchmark (ICEB)', layout="wide")
st.title("About this project")
st.write("Evaluating Visual Explanations for Image Classification Using Grad-CAM and Transformer Attention")
st.caption("AI375 Computer Vision · Project 19")

try:
    evidence = load_evidence()
except (OSError, ValueError, KeyError) as error:
    st.error(f"Could not load project provenance. {error}")
    st.stop()

study, baseline = evidence.study, evidence.baseline
st.subheader("What was evaluated")
st.write(
    f"The {study['split'].replace('_', ' ')} contains {study['study_images']} Imagenette images. "
    "A separate pilot was used to develop and verify the workflow. The evaluation holds each "
    "classifier's original predicted class fixed while removing or restoring ranked patches."
)
st.write(
    "ResNet-50 uses Grad-CAM and Grad-CAM++. DeiT-Small uses last-layer attention and attention "
    "rollout. Method comparisons pair images within each classifier. Random and center-first "
    "orders provide controls."
)

st.subheader("How to interpret the results")
st.write(
    "Lower deletion AUC and higher insertion AUC are favorable under the selected masking test. "
    "The fill-swap experiment shows how conclusions can change under a different replacement. "
    "The 3D view shows relative saliency over the model crop."
)

with st.expander("Run provenance"):
    st.json({
        "study_run": evidence.study_path.parent.name,
        "configuration_sha256": study["config_sha256"],
        "manifest_sha256": study["manifest_sha256"],
        "checkpoints": baseline["models"],
        "benchmark_devices": study["devices"],
    })

st.markdown(
    "[Grad-CAM · Selvaraju et al.](https://openaccess.thecvf.com/content_ICCV_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)\n\n"
    "[Attention Rollout · Abnar and Zuidema](https://aclanthology.org/2020.acl-main.385/)\n\n"
    "[Attribution evaluation and masking artifacts · Rong et al.](https://proceedings.mlr.press/v162/rong22a.html)"
)

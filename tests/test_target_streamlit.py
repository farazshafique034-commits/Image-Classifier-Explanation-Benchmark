"""Exercise real Streamlit widget reruns with fixed scores and no model downloads."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from app.services.target_selection import ADVANCED, ALTERNATIVE, AUTO


APP = """
import streamlit as st
from app.services.target_selection import choose_target, selection_namespace, upload_context

image = st.selectbox("Fixture image", ("Photo", "Scan", "Abstract"))
model = st.selectbox("Fixture classifier", ("ResNet", "DeiT"))
key = selection_namespace(st.session_state, "fixture", (image, model))
_, allowed = upload_context(st, key, source_kind="Upload")
if not allowed:
    st.stop()
labels = tuple(f"class {i}" for i in range(6))
scores = [0.01] * len(labels)
top = {("Photo", "ResNet"): 0, ("Photo", "DeiT"): 1, ("Scan", "ResNet"): 2,
       ("Scan", "DeiT"): 3, ("Abstract", "ResNet"): 4, ("Abstract", "DeiT"): 5}[image, model]
scores[top] = 0.95
result = choose_target(st, labels, scores, key, title="Explanation target")
st.metric("Resolved target", labels[result.index])
"""


def pick(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_new_images_and_classifiers_restart_automatic_target_selection():
    app = AppTest.from_string(APP).run()
    assert not app.exception
    assert app.metric[0].value == "class 0"
    pick(app.radio, "Explanation target mode").set_value(ADVANCED).run()
    pick(app.selectbox, "Explanation target class").select_index(5).run()
    assert app.metric[0].value == "class 5"
    pick(app.selectbox, "Fixture image").set_value("Scan").run()
    assert not app.exception
    assert pick(app.radio, "Explanation target mode").value == AUTO
    assert app.metric[0].value == "class 2"
    pick(app.selectbox, "Fixture classifier").set_value("DeiT").run()
    assert app.metric[0].value == "class 3"
    pick(app.selectbox, "Fixture image").set_value("Abstract").run()
    assert app.metric[0].value == "class 5"
    pick(app.selectbox, "Fixture image").set_value("Photo").run()
    pick(app.selectbox, "Fixture classifier").set_value("ResNet").run()
    assert pick(app.radio, "Explanation target mode").value == AUTO
    assert app.metric[0].value == "class 0"
    pick(app.radio, "Explanation target mode").set_value(ALTERNATIVE).run()
    assert len(pick(app.selectbox, "Explanation target class").options) == 5


def test_declared_medical_context_waits_for_acknowledgement():
    app = AppTest.from_string(APP).run()
    pick(app.selectbox, "Fixture image").set_value("Scan").run()
    pick(app.selectbox, "Image context (optional)").set_value("Medical image").run()
    assert not app.exception
    assert app.warning
    assert not app.metric
    pick(app.checkbox, "Continue for experimental ImageNet analysis").set_value(True).run()
    assert app.metric[0].value == "class 2"
    pick(app.selectbox, "Fixture image").set_value("Abstract").run()
    assert pick(app.selectbox, "Image context (optional)").value == "Unspecified"
    assert app.metric[0].value == "class 4"

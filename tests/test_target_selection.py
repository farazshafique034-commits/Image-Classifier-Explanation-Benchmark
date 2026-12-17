"""Live-target regression checks using deterministic scores, without model downloads."""

import unittest

from app.services.target_selection import (
    ADVANCED,
    ALTERNATIVE,
    AUTO,
    INHERITED,
    MEDICAL_NOTICE,
    UPLOAD_NOTICE,
    choose_target,
    discard_explanation,
    publish_explanation,
    published_explanation,
    ranked_classes,
    selection_namespace,
    show_inherited_scope,
    upload_context,
)


LABELS = tuple(f"label {i}" for i in range(7))
SCORES = (.02, .15, .46, .03, .1, .23, .01)


class WidgetStub:
    def __init__(self, *, mode=None, choice=None, context="Unspecified", accepted=False):
        self.mode = mode
        self.choice = choice
        self.context = context
        self.accepted = accepted
        self.selectboxes = []
        self.messages = []

    def radio(self, label, options, **kwargs):
        selected = self.mode or options[0]
        assert selected in options
        return selected

    def selectbox(self, label, options, index=0, **kwargs):
        self.selectboxes.append(tuple(options))
        if label.startswith("Image context"):
            return self.context
        selected = options[index] if self.choice is None else self.choice
        assert selected in options
        return selected

    def caption(self, message):
        self.messages.append(message)

    warning = caption

    def checkbox(self, label, **kwargs):
        return self.accepted


def state_with_case():
    case = {"key": ("A", "resnet50", "checkpoint", "auto"), "image_hash": "A",
            "model": "resnet50", "checkpoint": "checkpoint", "device": "mps"}
    active = {**case, "case_key": case["key"], "prepared": {}, "target_index": 2,
              "target_label": "label 2", "method": "grad_cam", "crop": object(),
              "patch_size": 16, "source_kind": "Upload", "input_context": "Unspecified"}
    return {"_vel_explain_case": (case["key"], case), "active_explanation": active}


class TargetSelectionTests(unittest.TestCase):
    def test_automatic_uses_top_prediction_without_class_dropdown(self):
        ui = WidgetStub()
        self.assertEqual(choose_target(ui, LABELS, SCORES, "explain").index, 2)
        self.assertEqual(ui.selectboxes, [])

    def test_alternatives_and_advanced(self):
        ui = WidgetStub(mode=ALTERNATIVE, choice=5)
        self.assertEqual(choose_target(ui, LABELS, SCORES, "explain").index, 5)
        self.assertEqual(ui.selectboxes, [(2, 5, 1, 4, 3)])
        ui = WidgetStub(mode=ADVANCED, choice=6)
        self.assertEqual(choose_target(ui, LABELS, SCORES, "explain").index, 6)
        self.assertEqual(ui.selectboxes, [tuple(range(len(LABELS)))])

    def test_right_target_is_distinct_and_inherited_target_is_explicit(self):
        self.assertEqual(choose_target(WidgetStub(), LABELS, SCORES, "right", excluded=(2,)).index, 5)
        imported = choose_target(WidgetStub(), LABELS, SCORES, "compare", imported=6)
        self.assertEqual((imported.index, imported.mode), (6, INHERITED))
        self.assertEqual(choose_target(WidgetStub(mode=AUTO), LABELS, SCORES, "compare", imported=6).index, 2)

    def test_consecutive_inputs_model_device_changes_and_return(self):
        cases = [("A", "resnet50", "cpu"), ("B", "resnet50", "cpu"),
                 ("B", "deit_small", "cpu"), ("B", "deit_small", "mps"),
                 ("A", "resnet50", "cpu")]
        state = {}
        keys = [selection_namespace(state, "explain", case) for case in cases]
        self.assertEqual(len(set(keys)), len(cases))
        self.assertEqual(keys[-1], selection_namespace(state, "explain", cases[-1]))
        self.assertEqual(choose_target(WidgetStub(), LABELS, tuple(reversed(SCORES)), keys[-1]).index, 4)

    def test_tie_and_invalid_distribution(self):
        self.assertEqual(ranked_classes((.5, .5, 0)), (0, 1, 2))
        with self.assertRaisesRegex(ValueError, "probabilities"):
            ranked_classes((float("nan"), .5))

    def test_upload_scope_for_ordinary_unfamiliar_and_medical(self):
        for context in ("Unspecified", "Ordinary photograph", "Unfamiliar or abstract"):
            with self.subTest(context=context):
                ui = WidgetStub(context=context)
                self.assertEqual(upload_context(ui, "input", source_kind="Upload"), (context, True))
                self.assertIn(UPLOAD_NOTICE, ui.messages)
        for accepted in (False, True):
            ui = WidgetStub(context="Medical image", accepted=accepted)
            self.assertEqual(upload_context(ui, "input", source_kind="Upload"), ("Medical image", accepted))
            self.assertIn(MEDICAL_NOTICE, ui.messages)
        ui = WidgetStub()
        self.assertEqual(upload_context(ui, "input", source_kind="Pilot sample"), ("Benchmark sample", True))
        self.assertEqual(ui.messages, [])

    def test_handoff_rejects_snapshot_after_device_or_image_changes(self):
        state = state_with_case()
        self.assertIsNotNone(published_explanation(state))
        state["_vel_explain_case"][1]["device"] = "cpu"
        self.assertIsNone(published_explanation(state))
        state = state_with_case()
        state["_vel_explain_case"][1]["key"] = ("B", "deit_small", "checkpoint", "auto")
        self.assertIsNone(published_explanation(state))

    def test_map_change_and_target_change_invalidate_region_pair(self):
        for update in ({"method": "grad_cam_plus_plus"}, {"target_index": 3}):
            with self.subTest(update=update):
                state = state_with_case()
                state["explain_ab_draft"] = {"a": (1, 1)}
                state["ai375_pending_lab_patch_pair"] = {"id": "pending"}
                state["ai375_applied_lab_patch_pair"] = {"id": "applied"}
                publish_explanation(state, {**state["active_explanation"], **update})
                self.assertIsNotNone(published_explanation(state))
                self.assertNotIn("explain_ab_draft", state)
                self.assertNotIn("ai375_pending_lab_patch_pair", state)
                self.assertNotIn("ai375_applied_lab_patch_pair", state)

    def test_unmodified_display_preserves_pair_but_clearing_upload_retires_case(self):
        state = state_with_case()
        state["ai375_pending_lab_patch_pair"] = {"id": "pending"}
        state["recorded_run"] = "unchanged"
        publish_explanation(state, dict(state["active_explanation"]))
        self.assertIn("ai375_pending_lab_patch_pair", state)
        discard_explanation(state)
        self.assertIsNone(published_explanation(state))
        self.assertNotIn("ai375_pending_lab_patch_pair", state)
        self.assertEqual(state["recorded_run"], "unchanged")

    def test_import_scope_carries_label_and_keeps_no_ood_claim(self):
        ui = WidgetStub()
        show_inherited_scope(ui, {"source_kind": "Upload", "input_context": "Medical image"})
        self.assertTrue(any("Medical image" in message for message in ui.messages))
        self.assertIn(UPLOAD_NOTICE, ui.messages)
        self.assertIn(MEDICAL_NOTICE, ui.messages)


if __name__ == "__main__":
    unittest.main()

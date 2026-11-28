"""Adapter tests: substitute only this UI's resource factory, never backend code."""
from __future__ import annotations

import threading
import unittest
from unittest.mock import Mock, patch

from src.app import backend


class BackendAdapterTests(unittest.TestCase):
    def tearDown(self):
        backend.get_backend.clear()

    def test_preserves_image_original_frame_fps_and_result(self):
        frame = object()
        original = {"frame": 13, "timestamp_s": 0.500501,
                    "bikes": [{"verdict": "review", "violation": False}],
                    "unassigned_riders": [{"role": "driver", "helmet": False}]}
        pipeline = Mock()
        pipeline.analyze.return_value = original
        with patch.object(backend, "_create_backend_resources", return_value=pipeline):
            adapter = backend.Backend()
        returned = adapter.analyze(frame, frame_index=13, fps=23.976)
        self.assertIs(returned, original)
        pipeline.analyze.assert_called_once_with(
            frame, frame_index=13, fps=23.976, conf=0.25
        )

    def test_inference_errors_propagate_without_fake_success(self):
        pipeline = Mock()
        pipeline.analyze.side_effect = RuntimeError("inference failed")
        with patch.object(backend, "_create_backend_resources", return_value=pipeline):
            adapter = backend.Backend()
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            adapter.analyze(object())

    def test_initialization_errors_are_actionable_and_keep_cause(self):
        cause = ImportError("incompatible binary")
        with patch.object(backend, "_create_backend_resources", side_effect=cause):
            with self.assertRaisesRegex(backend.BackendUnavailable, "TV1–TV3") as raised:
                backend.Backend()
        self.assertIs(raised.exception.__cause__, cause)

    def test_models_are_cached_across_calls(self):
        with patch.object(backend, "_create_backend_resources", return_value=Mock()) as factory:
            first = backend.get_backend()
            second = backend.get_backend()
        self.assertIs(first, second)
        self.assertEqual(factory.call_count, 1)

    def test_shared_prediction_is_serialized(self):
        entered = threading.Event()
        release = threading.Event()
        events = []

        def analyze(frame, **kwargs):
            events.append((frame, "start"))
            if frame == "first":
                entered.set()
                if not release.wait(timeout=3):
                    raise TimeoutError("Test did not release first call")
            events.append((frame, "end"))
            return {"frame": kwargs["frame_index"]}

        pipeline = Mock()
        pipeline.analyze.side_effect = analyze
        with patch.object(backend, "_create_backend_resources", return_value=pipeline):
            adapter = backend.Backend()
        first = threading.Thread(target=adapter.analyze, args=("first",))
        second = threading.Thread(target=adapter.analyze, args=("second",))
        first.start()
        self.assertTrue(entered.wait(timeout=3))
        second.start()
        release.set()
        first.join(timeout=3)
        second.join(timeout=3)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(events, [("first", "start"), ("first", "end"),
                                  ("second", "start"), ("second", "end")])

    def test_diagnostics_do_not_import_ml_packages(self):
        with patch.object(backend.importlib.util, "find_spec", return_value=object()) as find_spec:
            problems = backend.backend_diagnostics()
        self.assertEqual(problems, [])
        self.assertEqual({call.args[0] for call in find_spec.call_args_list}, set(backend._DEPENDENCIES))
        # The requirements handoff warning is independent of import checks:
        # it disappears once TV1–TV3 provide the referenced file.
        requirements = backend.CODE_ROOT / "requirements-experimental-v20.txt"
        warnings = backend.backend_handoff_warnings()
        self.assertEqual(bool(warnings), not requirements.is_file())


if __name__ == "__main__":
    unittest.main()

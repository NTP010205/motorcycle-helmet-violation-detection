from __future__ import annotations

import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.detector.detect import DEFAULT_CLASSES, FIVE_CLASS_NAMES, HelmetDetector, configure_detector


class FakeModel:
    def __init__(self, detections: bool = True, mutate: bool = False, class_id: int = 0):
        self.detections = detections
        self.mutate = mutate
        self.class_id = class_id
        self.calls = 0

    def predict(self, *, source, **kwargs):
        self.calls += 1
        if self.mutate:
            source[:] = 255
        if self.detections:
            boxes = SimpleNamespace(
                xyxy=np.array([[10.0, 5.0, 30.0, 25.0]], dtype=np.float32),
                conf=np.array([0.93], dtype=np.float32),
                cls=np.array([float(self.class_id)], dtype=np.float32),
            )
        else:
            boxes = SimpleNamespace(
                xyxy=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
            )
        return [SimpleNamespace(boxes=boxes)]


class DetectorApiTests(unittest.TestCase):
    def test_output_contract_and_input_is_not_modified(self) -> None:
        model = FakeModel(mutate=True)
        detector = HelmetDetector(model=model, class_names={0: "motorbike"})
        frame = np.zeros((40, 50, 3), dtype=np.uint8)
        before = frame.copy()
        detections = detector.detect(frame)
        self.assertTrue(np.array_equal(frame, before))
        self.assertEqual(model.calls, 1)
        self.assertEqual(detections[0]["label"], "motorbike")
        self.assertIsInstance(detections[0]["conf"], float)
        self.assertEqual(set(detections[0]), {"label", "conf", "x1", "y1", "x2", "y2"})

    def test_no_detection_returns_empty_list(self) -> None:
        detector = HelmetDetector(model=FakeModel(detections=False), class_names={0: "motorbike"})
        self.assertEqual(detector.detect(np.zeros((10, 10, 3), dtype=np.uint8)), [])

    def test_five_class_roboflow_contract(self) -> None:
        detector = HelmetDetector(model=FakeModel(class_id=4), class_names=FIVE_CLASS_NAMES)
        result = detector.detect(np.zeros((40, 50, 3), dtype=np.uint8))
        self.assertEqual(result[0]["label"], "rider_no_helmet")

    def test_default_class_config_is_portable_outside_project_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            self.assertTrue(DEFAULT_CLASSES.is_absolute())
            self.assertTrue(DEFAULT_CLASSES.is_file())

    def test_configure_detector_accepts_explicit_five_class_contract(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            placeholder = Path(directory) / "future_checkpoint.pt"
            placeholder.touch()
            detector = configure_detector(
                placeholder,
                class_names=FIVE_CLASS_NAMES,
                device="cpu",
            )
            self.assertEqual(detector.class_names, FIVE_CLASS_NAMES)
            self.assertEqual(detector.device, "cpu")

    def test_invalid_input_has_clear_error(self) -> None:
        detector = HelmetDetector(model=FakeModel(), class_names={0: "motorbike"})
        with self.assertRaisesRegex(ValueError, "shape"):
            detector.detect(np.zeros((10, 10), dtype=np.uint8))

    def test_missing_weight_does_not_fall_back_to_coco(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "det_v1.pt"
            with self.assertRaisesRegex(FileNotFoundError, "COCO-pretrained"):
                HelmetDetector(weights=missing, class_names={0: "motorbike"})


if __name__ == "__main__":
    unittest.main()

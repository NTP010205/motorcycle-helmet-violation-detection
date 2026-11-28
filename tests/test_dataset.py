from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.data_prep.build_dataset import build_dataset
from src.data_prep.common import DataValidationError
from src.data_prep.validate_dataset import validate_dataset, validate_yolo_line


PROJECT_CLASSES = Path(__file__).parents[1] / "configs" / "classes.yaml"


class DatasetTests(unittest.TestCase):
    def test_label_validation(self) -> None:
        class_id, values = validate_yolo_line("0 0.5 0.5 1.0 1.0", 7)
        self.assertEqual(class_id, 0)
        self.assertEqual(values, (0.5, 0.5, 1.0, 1.0))
        for line in ("7 0.5 0.5 0.1 0.1", "0 0.5 0.5 0 0.1", "0 nan 0.5 0.1 0.1"):
            with self.assertRaises(DataValidationError):
                validate_yolo_line(line, 7)

    def test_build_and_validate_with_empty_image_label(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = root / "frames"
            labels = root / "labels"
            output = root / "yolo"
            frames.mkdir()
            labels.mkdir()
            image = np.zeros((32, 48, 3), dtype=np.uint8)
            for video_id in (1, 2, 3):
                stem = f"video_{video_id:03d}_frame_000001"
                self.assertTrue(cv2.imwrite(str(frames / f"{stem}.jpg"), image))
            (labels / "video_001_frame_000001.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            split_path = root / "splits.json"
            split_path.write_text(
                json.dumps({"status": "READY", "train": [1], "val": [2], "test": [3]}),
                encoding="utf-8",
            )
            report = build_dataset(
                frames,
                labels,
                split_path,
                output,
                PROJECT_CLASSES,
                profile_name="aicity_2023_7",
                mode="copy",
            )
            validation = validate_dataset(output, split_manifest=split_path)
        self.assertEqual(report["image_counts"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(report["empty_label_counts"], {"train": 0, "val": 1, "test": 1})
        self.assertEqual(validation["status"], "OK")


if __name__ == "__main__":
    unittest.main()


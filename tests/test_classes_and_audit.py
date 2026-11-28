from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.data_prep.common import DataValidationError, load_class_profile
from src.data_prep.inspect_dataset import audit_dataset


PROJECT_CLASSES = Path(__file__).parents[1] / "configs" / "classes.yaml"


class ClassMappingTests(unittest.TestCase):
    def test_profiles_map_original_id_to_yolo_id(self) -> None:
        profile = load_class_profile(PROJECT_CLASSES, "aicity_2023_7")
        self.assertEqual(profile.yolo_id(1), 0)
        self.assertEqual(profile.yolo_id(7), 6)
        with self.assertRaises(DataValidationError):
            profile.yolo_id(8)

    def test_unverified_config_does_not_silently_select_profile(self) -> None:
        with self.assertRaisesRegex(DataValidationError, "No active class profile"):
            load_class_profile(PROJECT_CLASSES)

    def test_unverified_roboflow_profile_is_disabled(self) -> None:
        with self.assertRaisesRegex(DataValidationError, "disabled"):
            load_class_profile(PROJECT_CLASSES, "roboflow_helmet_v4_final_5")

    def test_empty_declared_classes_are_distinct_from_unknown_classes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            videos = root / "videos"
            videos.mkdir()
            (videos / "clip10.mp4").write_bytes(b"fixture")
            (videos / "clip2.mp4").write_bytes(b"fixture")
            annotations = root / "labels.csv"
            annotations.write_text("1,1,0,0,10,10,1\n", encoding="utf-8")
            report = audit_dataset(
                videos,
                annotations,
                class_config=PROJECT_CLASSES,
                profile_name="aicity_2023_7",
                probe=False,
            )
        self.assertEqual(report["videos"][0]["filename"], "clip2.mp4")
        self.assertEqual(report["videos"][1]["filename"], "clip10.mp4")
        self.assertEqual(report["empty_classes"], [2, 3, 4, 5, 6, 7])
        self.assertEqual(report["unknown_classes"], [])


if __name__ == "__main__":
    unittest.main()


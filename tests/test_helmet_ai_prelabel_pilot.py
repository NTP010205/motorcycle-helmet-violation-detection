from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from src.data_prep.audit_helmet_cvat_pilot import EXPECTED_CLASSES, parse_yolo_label
from src.data_prep.helmet_ai_prelabel_pilot import (
    compare_label_sets,
    discover_cvat_versions,
    head_roi_from_person,
    pixel_iou,
)


def record(text: str) -> dict[str, object]:
    boxes, issues = parse_yolo_label(
        text,
        label_member="labels/train/sample.txt",
        classes=EXPECTED_CLASSES,
    )
    assert not issues
    return {"member": "labels/train/sample.txt", "raw_text": text, "boxes": boxes, "issues": []}


class HelmetAiPrelabelPilotTests(unittest.TestCase):
    def test_version_discovery_uses_filename_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = [
                "task_2679773_annotations_2026_10_18_20_08_30_ultralytics.zip",
                "task_2679773_annotations_2026_10_18_19_26_05_ultralytics.zip",
            ]
            for name in names:
                with zipfile.ZipFile(root / name, "w"):
                    pass
            old, new = discover_cvat_versions(root)
            self.assertIn("19_26_05", old.name)
            self.assertIn("20_08_30", new.name)

    def test_comparison_distinguishes_reorder_from_content_change(self) -> None:
        first = "0 0.5 0.5 0.2 0.2\n3 0.2 0.2 0.1 0.1\n"
        reordered = "3 0.2 0.2 0.1 0.1\n0 0.5 0.5 0.2 0.2\n"
        summaries, events = compare_label_sets(
            {"labels": {"sample": record(first)}},
            {"labels": {"sample": record(reordered)}},
        )
        self.assertEqual(summaries[0]["change_status"], "REORDER_ONLY")
        self.assertEqual(events, [])

    def test_comparison_reports_added_and_class_changed_bbox(self) -> None:
        old = "2 0.2 0.2 0.1 0.1\n"
        new = "1 0.2 0.2 0.1 0.1\n0 0.5 0.5 0.2 0.2\n"
        summaries, events = compare_label_sets(
            {"labels": {"sample": record(old)}},
            {"labels": {"sample": record(new)}},
        )
        self.assertEqual(summaries[0]["class_changed_count"], 1)
        self.assertEqual(summaries[0]["added_bbox_count"], 1)
        self.assertEqual({event["change_type"] for event in events}, {"CLASS_CHANGED", "ADDED_BBOX"})
        self.assertTrue(all(event["review_status"] == "REVIEW_REQUIRED" for event in events))

    def test_pixel_iou_and_head_roi_are_deterministic(self) -> None:
        self.assertAlmostEqual(pixel_iou((0, 0, 10, 10), (5, 5, 15, 15)), 25 / 175)
        self.assertEqual(head_roi_from_person((10, 20, 110, 220)), (28, 20, 92, 80))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from src.data_prep.audit_helmet_cvat_pilot import (
    EXPECTED_CLASSES,
    box_iou,
    discover_single_annotation_zip,
    overlap_issues,
    parse_data_yaml,
    parse_yolo_label,
)


class HelmetCvatPilotAuditTests(unittest.TestCase):
    def test_data_yaml_accepts_mapping_and_matches_expected_schema(self) -> None:
        payload = b"names:\n  0: motorcycle\n  1: pillion_helmet\n  2: pillion_no_helmet\n  3: rider_helmet\n  4: rider_no_helmet\n"
        _, classes = parse_data_yaml(payload)
        self.assertEqual(classes, EXPECTED_CLASSES)

    def test_data_yaml_accepts_list_schema(self) -> None:
        _, classes = parse_data_yaml(b"names: [motorcycle, pillion_helmet]\n")
        self.assertEqual(classes, {0: "motorcycle", 1: "pillion_helmet"})

    def test_valid_yolo_row_converts_to_corners(self) -> None:
        boxes, issues = parse_yolo_label(
            "1 0.5 0.4 0.2 0.1\n",
            label_member="labels/train/sample.txt",
            classes=EXPECTED_CLASSES,
        )
        self.assertEqual(issues, [])
        self.assertAlmostEqual(boxes[0].xmin, 0.4)
        self.assertAlmostEqual(boxes[0].ymax, 0.45)

    def test_out_of_bounds_box_is_reported_without_modification(self) -> None:
        boxes, issues = parse_yolo_label(
            "0 0.99 0.5 0.1 0.2\n",
            label_member="labels/train/sample.txt",
            classes=EXPECTED_CLASSES,
        )
        self.assertEqual(len(boxes), 1)
        self.assertIn("BOX_OUT_OF_IMAGE", {issue["type"] for issue in issues})
        self.assertGreater(boxes[0].xmax, 1)

    def test_unknown_class_and_malformed_rows_are_not_accepted(self) -> None:
        boxes, issues = parse_yolo_label(
            "5 0.5 0.5 0.1 0.1\n1 0.5 0.5\n",
            label_member="labels/train/sample.txt",
            classes=EXPECTED_CLASSES,
        )
        self.assertEqual(boxes, [])
        self.assertEqual({issue["type"] for issue in issues}, {"UNKNOWN_CLASS_ID", "INVALID_FIELD_COUNT"})

    def test_duplicate_detection_uses_iou_and_line_numbers(self) -> None:
        boxes, issues = parse_yolo_label(
            "3 0.5 0.5 0.1 0.1\n3 0.5 0.5 0.1 0.1\n",
            label_member="labels/train/sample.txt",
            classes=EXPECTED_CLASSES,
        )
        self.assertEqual(issues, [])
        self.assertAlmostEqual(box_iou(boxes[0], boxes[1]), 1.0)
        duplicates = overlap_issues(boxes)
        self.assertEqual(duplicates[0]["type"], "LIKELY_DUPLICATE")
        self.assertEqual(duplicates[0]["line_numbers"], [1, 2])

    def test_discovery_refuses_ambiguous_archives(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with zipfile.ZipFile(root / "one.zip", "w"):
                pass
            self.assertEqual(discover_single_annotation_zip(root).name, "one.zip")
            with zipfile.ZipFile(root / "two.zip", "w"):
                pass
            with self.assertRaises(ValueError):
                discover_single_annotation_zip(root)


if __name__ == "__main__":
    unittest.main()

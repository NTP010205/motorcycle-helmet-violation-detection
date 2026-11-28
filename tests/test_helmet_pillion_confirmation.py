from __future__ import annotations

import csv
import hashlib
import unittest
from collections import Counter
from pathlib import Path

from src.data_prep.helmet_ai_prelabel_pilot import EXPECTED_CLASSES, load_cvat_export


ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "data/raw/helmet_cvat_pilot/task_2679773_annotations_2026_10_18_20_26_41_ultralytics yolo detection 1.0.zip"
MANIFEST = ROOT / "reports/helmet_pilot_confirmation/pillion_helmet_review.csv"
SELECTION = ROOT / "reports/helmet_pilot_selection.csv"


class HelmetPillionConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.export = load_cvat_export(EXPORT)
        with MANIFEST.open(encoding="utf-8", newline="") as handle:
            cls.rows = list(csv.DictReader(handle))
        with SELECTION.open(encoding="utf-8-sig", newline="") as handle:
            cls.selection = {row["clip_id"]: row for row in csv.DictReader(handle)}

    def test_latest_export_snapshot(self) -> None:
        counts = Counter(
            box.class_id
            for record in self.export["labels"].values()
            for box in record["boxes"]
        )
        self.assertEqual(self.export["classes"], EXPECTED_CLASSES)
        self.assertEqual(len(self.export["train_entries"]), 18)
        self.assertEqual(len(self.export["labels"]), 10)
        self.assertEqual(sum(counts.values()), 80)
        self.assertEqual(dict(counts), {0: 29, 1: 2, 2: 23, 3: 17, 4: 9})
        self.assertEqual(
            hashlib.sha256(EXPORT.read_bytes()).hexdigest(),
            "32da1bdff84c6e9e1d584d83d3f08ced297a06b7616465b3198df87b3de266f4",
        )

    def test_manifest_matches_unique_class_one_boxes(self) -> None:
        self.assertEqual(len(self.rows), 2)
        for row in self.rows:
            stem = Path(row["image_filename"]).stem
            boxes = [box for box in self.export["labels"][stem]["boxes"] if box.class_id == 1]
            self.assertEqual(len(boxes), 1, row["image_filename"])
            box = boxes[0]
            expected_xywh = " ".join(
                f"{value:.6f}" for value in (box.x_center, box.y_center, box.width, box.height)
            )
            self.assertEqual(row["bbox_xywh"], expected_xywh)
            self.assertTrue(0 <= box.x_center - box.width / 2 < box.x_center + box.width / 2 <= 1)
            self.assertTrue(0 <= box.y_center - box.height / 2 < box.y_center + box.height / 2 <= 1)

    def test_review_status_and_track_provenance(self) -> None:
        by_image = {row["image_filename"]: row for row in self.rows}
        self.assertEqual(by_image["Yangon_II_27__f035.jpg"]["review_status"], "USER_CONFIRMED")
        self.assertEqual(by_image["Yangon_II_29__f001.jpg"]["review_status"], "NEEDS_REVIEW")
        self.assertEqual(by_image["Yangon_II_27__f035.jpg"]["motorcycle_track_id"], self.selection["Yangon_II_27"]["track_id"])
        self.assertEqual(by_image["Yangon_II_29__f001.jpg"]["motorcycle_track_id"], self.selection["Yangon_II_29"]["track_id"])
        self.assertTrue(all(row["reviewed_by"] == "Nguyễn Thành Phát" for row in self.rows))
        self.assertTrue(all(row["review_source"] == "USER_VISUAL_CONFIRMATION" for row in self.rows))


if __name__ == "__main__":
    unittest.main()

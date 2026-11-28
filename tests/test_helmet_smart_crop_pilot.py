from __future__ import annotations

import csv
import hashlib
import json
import unittest
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/helmet_smart_crop_pilot"
EXPORT = ROOT / "data/raw/helmet_multisite_cvat_exports/task_2680548_annotations_2026_10_19_06_50_07_ultralytics yolo detection 1.0.zip"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class HelmetSmartCropPilotTests(unittest.TestCase):
    def test_export_snapshot_and_class_distribution(self) -> None:
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(EXPORT.read_bytes()).hexdigest(), summary["export_sha256"])
        self.assertEqual(summary["task_id"], 2680548)
        self.assertEqual(summary["annotated_images"], 24)
        self.assertEqual(summary["total_bbox"], 59)
        self.assertEqual(summary["class_distribution"], {"0": 34, "1": 9, "2": 0, "3": 12, "4": 4})
        self.assertEqual(summary["initial_motorcycle_bbox"], 24)
        self.assertEqual(summary["cvat_added_bbox"], 35)
        self.assertEqual(summary["cvat_added_distribution"], {"0": 10, "1": 9, "2": 0, "3": 12, "4": 4})
        self.assertEqual(len(summary["images_with_head_labels"]), 6)

    def test_selection_is_limited_to_four_review_required_images(self) -> None:
        image_status = read_csv(OUT / "cvat_export_image_status.csv")
        selected = [row for row in image_status if row["pilot_selection"] == "SELECTED"]
        self.assertEqual(len(image_status), 24)
        self.assertEqual(len(selected), 4)
        self.assertTrue(all(row["has_head_labels"] == "YES" for row in selected))
        self.assertTrue(all(int(row["class_0_motorcycle"]) == 3 for row in selected))
        self.assertTrue(all(row["completion_status"] == "REVIEW_REQUIRED" for row in image_status))
        self.assertEqual(len([row for row in image_status if row["has_head_labels"] == "YES"]), 6)

    def test_every_selected_export_bbox_is_accounted_for(self) -> None:
        audit = read_csv(OUT / "bbox_audit.csv")
        manifests = read_csv(OUT / "crop_manifest.csv")
        self.assertEqual(len(manifests), 4)
        self.assertEqual(len(audit), 31)
        audit_counts = Counter(row["image_name"] for row in audit)
        self.assertEqual(
            audit_counts,
            Counter({row["image_name"]: int(row["source_bbox_count"]) for row in manifests}),
        )
        relation_counts = Counter(row["crop_relation"] for row in audit)
        self.assertEqual(
            relation_counts,
            {"KEPT_FULL": 16, "PARTIAL_OBJECT_REVIEW": 2, "OUTSIDE_CROP_SOURCE_ONLY": 13},
        )
        partial = [row for row in audit if row["crop_relation"] == "PARTIAL_OBJECT_REVIEW"]
        self.assertTrue(all(row["review_status"] == "PARTIAL_OBJECT_REVIEW" for row in partial))
        self.assertTrue(all(row["training_eligible"] == "NO" for row in audit))
        self.assertTrue(all(row["class_id"] in {"0", "1", "2", "3", "4"} for row in audit))

    def test_transformed_boxes_stay_inside_crop_and_roundtrip(self) -> None:
        audit = read_csv(OUT / "bbox_audit.csv")
        manifests = {row["image_name"]: row for row in read_csv(OUT / "crop_manifest.csv")}
        for row in audit:
            if row["crop_relation"] == "OUTSIDE_CROP_SOURCE_ONLY":
                self.assertTrue(all(not row[field] for field in (
                    "crop_x1", "crop_y1", "crop_x2", "crop_y2",
                    "crop_yolo_x_center", "crop_yolo_y_center", "crop_yolo_width", "crop_yolo_height",
                )))
                continue
            manifest = manifests[row["image_name"]]
            crop_width, crop_height = int(manifest["crop_width"]), int(manifest["crop_height"])
            x1, y1, x2, y2 = (float(row[field]) for field in ("crop_x1", "crop_y1", "crop_x2", "crop_y2"))
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, crop_width)
            self.assertLessEqual(y2, crop_height)
            self.assertGreater(x2, x1)
            self.assertGreater(y2, y1)
            xc, yc, width, height = (
                float(row[field]) for field in
                ("crop_yolo_x_center", "crop_yolo_y_center", "crop_yolo_width", "crop_yolo_height")
            )
            self.assertTrue(all(0 < value <= 1 for value in (xc, yc, width, height)))
            roundtrip = (
                (xc - width / 2) * crop_width,
                (yc - height / 2) * crop_height,
                (xc + width / 2) * crop_width,
                (yc + height / 2) * crop_height,
            )
            for actual, expected in zip(roundtrip, (x1, y1, x2, y2)):
                self.assertAlmostEqual(actual, expected, delta=0.001)

    def test_visual_artifacts_are_unique_and_sources_are_unchanged(self) -> None:
        manifests = read_csv(OUT / "crop_manifest.csv")
        for field in ("overview_boxed_path", "crop_clean_path", "crop_boxed_path"):
            paths = [row[field] for row in manifests]
            self.assertEqual(len(paths), len(set(paths)))
            self.assertTrue(all((OUT / path).is_file() and (OUT / path).stat().st_size > 0 for path in paths))
        html = (OUT / "index.html").read_text(encoding="utf-8")
        self.assertEqual(html.count('class="case"'), 4)
        for row in manifests:
            self.assertIn(row["image_name"], html)
            self.assertEqual(row["missing_annotation_status"], "INCOMPLETE_ANNOTATION")
            self.assertEqual(row["completion_status"], "REVIEW_REQUIRED")
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["source_images_unchanged"])
        self.assertTrue(summary["protected_zips_unchanged"])
        self.assertFalse(summary["training_dataset_created"])

        with zipfile.ZipFile(EXPORT) as archive:
            self.assertIn("data.yaml", archive.namelist())
            self.assertIn("train.txt", archive.namelist())


if __name__ == "__main__":
    unittest.main()

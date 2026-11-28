from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import unittest
import zipfile

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/helmet_smart_crop_final"
IMAGE_ZIP = OUT / "helmet_smart_crop_24_images.zip"
ANNOTATION_ZIP = OUT / "helmet_smart_crop_24_annotations_yolo.zip"
EXPORT = ROOT / "data/raw/helmet_multisite_cvat_exports/task_2680548_annotations_2026_10_19_06_50_07_ultralytics yolo detection 1.0.zip"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class HelmetSmartCropFinalTests(unittest.TestCase):
    def test_01_exactly_twenty_four_user_approved_unique_crops(self) -> None:
        approved = read_csv(OUT / "approved_24_manifest.csv")
        v14 = read_csv(OUT / "v14_approval_manifest.csv")
        self.assertEqual(len(approved), 24)
        self.assertEqual(len({row["image_name"] for row in approved}), 24)
        self.assertTrue(all(row["reviewer_decision"] == "APPROVED" for row in approved))
        self.assertTrue(all(row["annotation_status"] == "INCOMPLETE_ANNOTATION" for row in approved))
        self.assertEqual(len(v14), 4)
        corrected = next(row for row in v14 if row["image_name"] == "Bago_urban_45__f052.jpg")
        self.assertEqual(corrected["crop_version"], "V15_CORRECTED")
        self.assertIn("zero partial", corrected["notes"].lower())

    def test_02_crop_manifest_has_traceability_and_valid_checksums(self) -> None:
        rows = read_csv(OUT / "crop_manifest.csv")
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({row["crop_image_name"] for row in rows}), 24)
        for row in rows:
            crop_path = OUT / row["crop_path"]
            self.assertEqual(hashlib.sha256(crop_path.read_bytes()).hexdigest(), row["crop_sha256"])
            source = ROOT / row["source_image_path"]
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), row["source_sha256"])
            self.assertEqual(int(row["crop_x2"]) - int(row["crop_x1"]), int(row["crop_width"]))
            self.assertEqual(int(row["crop_y2"]) - int(row["crop_y1"]), int(row["crop_height"]))
            self.assertEqual(row["crop_status"], "CROP_APPROVED")
            self.assertEqual(row["geometry_status"], "GEOMETRY_VALID")
            self.assertEqual(row["annotation_status"], "INCOMPLETE_ANNOTATION")
            self.assertEqual(row["training_status"], "NOT_TRAINING_READY")

    def test_03_image_zip_contains_clean_decodable_crops(self) -> None:
        manifest = {row["crop_image_name"]: row for row in read_csv(OUT / "crop_manifest.csv")}
        with zipfile.ZipFile(IMAGE_ZIP) as archive:
            self.assertEqual(set(archive.namelist()), set(manifest))
            self.assertEqual(len(archive.namelist()), 24)
            for name in archive.namelist():
                payload = archive.read(name)
                self.assertEqual(hashlib.sha256(payload).hexdigest(), manifest[name]["crop_sha256"])
                image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(image)
                self.assertEqual(image.shape[1], int(manifest[name]["crop_width"]))
                self.assertEqual(image.shape[0], int(manifest[name]["crop_height"]))

    def test_04_annotation_zip_matches_cvat_ultralytics_structure(self) -> None:
        expected_mapping = (
            "0: motorcycle", "1: pillion_helmet", "2: pillion_no_helmet",
            "3: rider_helmet", "4: rider_no_helmet",
        )
        with zipfile.ZipFile(ANNOTATION_ZIP) as archive:
            names = set(archive.namelist())
            labels = {name for name in names if name.startswith("labels/train/") and name.endswith(".txt")}
            self.assertEqual(len(labels), 24)
            self.assertEqual(names, {"data.yaml", "train.txt", *labels})
            data_yaml = archive.read("data.yaml").decode("utf-8")
            self.assertTrue(all(item in data_yaml for item in expected_mapping))
            train = [line for line in archive.read("train.txt").decode("utf-8").splitlines() if line]
            self.assertEqual(len(train), 24)
            self.assertTrue(all(line.startswith("data/images/train/") and line.endswith(".png") for line in train))
            self.assertEqual({Path(line).stem for line in train}, {Path(name).stem for name in labels})

    def test_05_no_partial_and_outside_boxes_are_audited_not_exported(self) -> None:
        audit = read_csv(OUT / "bbox_audit.csv")
        counts = Counter(row["crop_relation"] for row in audit)
        self.assertEqual(len(audit), 59)
        self.assertEqual(counts, {"FULLY_INSIDE": 44, "OUTSIDE": 15})
        self.assertFalse(any(row["crop_relation"] == "PARTIAL" for row in audit))
        self.assertTrue(all(
            row["package_action"] == "EXCLUDE_OUTSIDE_AUDITED"
            for row in audit if row["crop_relation"] == "OUTSIDE"
        ))
        f040 = [row for row in audit if row["image_name"] == "Bago_urban_58__f040.jpg"]
        self.assertEqual(sum(row["crop_relation"] == "OUTSIDE" for row in f040), 4)
        f052 = [row for row in audit if row["image_name"] == "Bago_urban_45__f052.jpg"]
        self.assertEqual(len(f052), 8)
        self.assertTrue(all(row["crop_relation"] == "FULLY_INSIDE" for row in f052))

    def test_06_converted_coordinates_and_class_distribution_are_valid(self) -> None:
        expected = Counter({0: 27, 1: 8, 2: 0, 3: 7, 4: 2})
        actual = Counter()
        with zipfile.ZipFile(ANNOTATION_ZIP) as archive:
            for member in sorted(name for name in archive.namelist() if name.startswith("labels/train/")):
                for line in archive.read(member).decode("utf-8").splitlines():
                    tokens = line.split()
                    self.assertEqual(len(tokens), 5)
                    class_id = int(tokens[0])
                    coords = [float(value) for value in tokens[1:]]
                    self.assertIn(class_id, range(5))
                    self.assertTrue(all(0 < value <= 1 for value in coords))
                    self.assertGreater(coords[2], 0)
                    self.assertGreater(coords[3], 0)
                    actual[class_id] += 1
        for class_id in range(5):
            self.assertEqual(actual[class_id], expected[class_id])

    def test_07_every_fully_inside_manual_bbox_is_preserved(self) -> None:
        audit = read_csv(OUT / "bbox_audit.csv")
        included = [row for row in audit if row["crop_relation"] == "FULLY_INSIDE"]
        self.assertEqual(len(included), 44)
        by_image: dict[str, list[dict[str, str]]] = {}
        for row in included:
            by_image.setdefault(Path(row["crop_image_name"]).stem, []).append(row)
        with zipfile.ZipFile(ANNOTATION_ZIP) as archive:
            for stem, rows in by_image.items():
                lines = archive.read(f"labels/train/{stem}.txt").decode("utf-8").splitlines()
                self.assertEqual(len(lines), len(rows))
                for line, row in zip(lines, rows):
                    tokens = line.split()
                    self.assertEqual(tokens[0], row["class_id"])
                    expected = [float(row[field]) for field in (
                        "crop_yolo_x_center", "crop_yolo_y_center", "crop_yolo_width", "crop_yolo_height",
                    )]
                    for actual, wanted in zip(map(float, tokens[1:]), expected):
                        self.assertAlmostEqual(actual, wanted, delta=1e-8)

    def test_08_semantic_risks_remain_pending_and_no_training_ready_state_exists(self) -> None:
        risks = read_csv(OUT / "semantic_review_required.csv")
        audit = read_csv(OUT / "bbox_audit.csv")
        self.assertEqual(len(risks), 7)
        self.assertTrue(all(row["reviewer_decision"] == "PENDING" for row in risks))
        self.assertTrue(all(row["class_id"] in {"1", "2", "3", "4"} for row in risks))
        self.assertTrue(all(row["training_ready"] == "NO" for row in audit))
        self.assertFalse(any("TRAINING_READY" == value for row in read_csv(OUT / "crop_manifest.csv") for value in row.values()))

    def test_09_original_export_and_source_jpegs_are_unchanged(self) -> None:
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        pilot_summary = json.loads((ROOT / "reports/helmet_smart_crop_pilot/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(EXPORT.read_bytes()).hexdigest(), pilot_summary["export_sha256"])
        self.assertTrue(summary["source_images_unchanged"])
        self.assertTrue(summary["protected_inputs_unchanged"])
        self.assertTrue(summary["task_2680548_unchanged"])
        self.assertEqual(summary["training_ready_images"], 0)

    def test_10_preview_guide_and_status_are_complete(self) -> None:
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["package_status"], "GO_FOR_CVAT_ANNOTATION_ONLY")
        self.assertEqual(summary["project_status"], "FROZEN / NO-GO FOR TRAINING")
        self.assertEqual(summary["images_missing_head_bbox"], 18)
        html = (OUT / "index.html").read_text(encoding="utf-8")
        self.assertEqual(html.count('class="case"'), 24)
        guide = (OUT / "CVAT_IMPORT_GUIDE.md").read_text(encoding="utf-8")
        self.assertIn("TV1_HELMET_SmartCrop_24_Images", guide)
        self.assertIn("Ultralytics YOLO Detection 1.0", guide)
        self.assertIn("Không import vào Task gốc `2680548`", guide)


if __name__ == "__main__":
    unittest.main()

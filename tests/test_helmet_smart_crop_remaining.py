from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/helmet_smart_crop_remaining"
V13_MANIFEST = ROOT / "reports/helmet_multisite_cvat/image_manifest.csv"
V14_SUMMARY = ROOT / "reports/helmet_smart_crop_pilot/summary.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class HelmetSmartCropRemainingTests(unittest.TestCase):
    def test_expected_twenty_images_and_all_boxes_are_accounted(self) -> None:
        manifests = read_csv(OUT / "crop_manifest.csv")
        audit = read_csv(OUT / "bbox_audit.csv")
        pilot = set(json.loads(V14_SUMMARY.read_text(encoding="utf-8"))["selected_pilot_images"])
        self.assertEqual(len(manifests), 20)
        self.assertEqual(len({row["image_name"] for row in manifests}), 20)
        self.assertFalse({row["image_name"] for row in manifests} & pilot)
        self.assertEqual(len(audit), 28)
        self.assertEqual(
            Counter(row["image_name"] for row in audit),
            Counter({row["image_name"]: int(row["source_bbox_count"]) for row in manifests}),
        )
        self.assertEqual(Counter(row["crop_relation"] for row in audit), {"FULLY_INSIDE": 24, "OUTSIDE": 4})

    def test_transformed_fully_inside_boxes_roundtrip(self) -> None:
        manifests = {row["image_name"]: row for row in read_csv(OUT / "crop_manifest.csv")}
        for row in read_csv(OUT / "bbox_audit.csv"):
            self.assertIn(row["crop_relation"], {"FULLY_INSIDE", "PARTIAL", "OUTSIDE"})
            self.assertEqual(row["training_eligible"], "NO")
            self.assertEqual(row["annotation_completeness"], "INCOMPLETE_ANNOTATION")
            if row["crop_relation"] == "OUTSIDE":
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
            xc, yc, width, height = (float(row[field]) for field in (
                "crop_yolo_x_center", "crop_yolo_y_center", "crop_yolo_width", "crop_yolo_height",
            ))
            self.assertTrue(all(0 < value <= 1 for value in (xc, yc, width, height)))
            roundtrip = (
                (xc - width / 2) * crop_width, (yc - height / 2) * crop_height,
                (xc + width / 2) * crop_width, (yc + height / 2) * crop_height,
            )
            for actual, expected in zip(roundtrip, (x1, y1, x2, y2)):
                self.assertAlmostEqual(actual, expected, delta=0.001)

    def test_v14_two_partial_boxes_are_resolved_without_changing_source(self) -> None:
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        resolution = summary["v14_partial_resolution"]
        self.assertEqual(resolution["image_name"], "Bago_urban_45__f052.jpg")
        self.assertEqual(resolution["original_partial_bbox"], 2)
        self.assertEqual(resolution["partial"], 0)
        self.assertEqual(resolution["fully_inside"], 8)
        self.assertEqual(resolution["outside"], 0)
        self.assertEqual(resolution["expanded_annotation_lines"], [5, 6])
        self.assertEqual(resolution["status"], "RESOLVED_GEOMETRICALLY_REVIEW_REQUIRED")
        self.assertTrue(summary["source_images_unchanged"])
        self.assertTrue(summary["protected_inputs_unchanged"])
        self.assertFalse(summary["training_dataset_created"])
        self.assertFalse(summary["cvat_crop_package_created"])

    def test_every_image_remains_review_required(self) -> None:
        review = read_csv(OUT / "manual_review_required.csv")
        manifests = read_csv(OUT / "crop_manifest.csv")
        self.assertEqual(len(review), 20)
        self.assertEqual({row["image_name"] for row in review}, {row["image_name"] for row in manifests})
        self.assertTrue(all("INCOMPLETE_ANNOTATION" in row["review_reasons"] for row in review))
        self.assertTrue(all(row["cvat_crop_task_candidate"] == "AWAITING_USER_REVIEW" for row in review))
        decisions = {row["reviewer_decision"].strip() for row in review}
        self.assertTrue(decisions <= {"", "APPROVED"})
        self.assertEqual(
            sum(row["reviewer_decision"].strip() in {"", "APPROVED"} for row in review),
            20,
        )
        self.assertEqual(sum(row["head_labels_present"] == "YES" for row in review), 2)
        self.assertEqual(sum(row["review_priority"] == "HIGH" for row in review), 2)
        self.assertTrue(all(row["annotation_status"] == "INCOMPLETE_ANNOTATION" for row in manifests))
        self.assertTrue(all(row["completion_status"] == "REVIEW_REQUIRED" for row in manifests))

    def test_visual_files_and_source_checksums(self) -> None:
        source_rows = {row["image_name"]: row for row in read_csv(V13_MANIFEST)}
        manifests = read_csv(OUT / "crop_manifest.csv")
        for row in manifests:
            for field in ("overview_boxed_path", "crop_clean_path", "crop_boxed_path"):
                path = OUT / row[field]
                self.assertTrue(path.is_file() and path.stat().st_size > 0)
            source = ROOT / row["source_image_path"]
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), row["source_sha256"])
            self.assertEqual(row["source_sha256"], source_rows[row["image_name"]]["source_sha256"])
        html = (OUT / "index.html").read_text(encoding="utf-8")
        self.assertEqual(html.count('class="case"'), 20)
        self.assertIn("Xử lý 2 bbox PARTIAL của V14", html)
        self.assertFalse(any(path.suffix.lower() == ".zip" for path in OUT.rglob("*")))

    def test_cvat_plan_preserves_mapping_and_requires_approval(self) -> None:
        plan = (OUT / "cvat_task_plan.md").read_text(encoding="utf-8")
        for item in (
            "0 motorcycle", "1 pillion_helmet", "2 pillion_no_helmet",
            "3 rider_helmet", "4 rider_no_helmet",
        ):
            self.assertIn(item, plan)
        self.assertIn("chưa tạo gói", plan.lower())
        self.assertIn("không thay đổi Task 2680548", plan)


if __name__ == "__main__":
    unittest.main()

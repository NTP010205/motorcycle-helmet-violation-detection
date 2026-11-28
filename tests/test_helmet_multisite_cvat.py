from __future__ import annotations

import csv
import hashlib
import json
import unittest
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "reports/helmet_multisite_pilot"
OUT = ROOT / "reports/helmet_multisite_cvat"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class HelmetMultisiteCvatTests(unittest.TestCase):
    def test_all_twelve_tracks_are_user_confirmed_but_not_fully_annotated(self) -> None:
        review = read_csv(PILOT / "targeted_crop_review/manual_track_review.csv")
        self.assertEqual(len(review), 12)
        decision_fields = (
            "passenger_present",
            "pillion_helmet_visible",
            "head_bbox_feasible",
            "motorcycle_bbox_correct",
        )
        self.assertTrue(all(row[field] == "YES" for row in review for field in decision_fields))

        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["multisite_user_confirmed_tracks"], 12)
        self.assertEqual(summary["multisite_images"], 24)
        self.assertEqual(len(summary["multisite_sites"]), 4)
        self.assertEqual(summary["prior_user_confirmed_tracks"], 1)
        self.assertEqual(summary["total_user_confirmed_tracks"], 13)
        self.assertEqual(summary["total_user_confirmed_sites"], 5)
        self.assertEqual(summary["annotation_status"], "MOTORCYCLE_INITIALIZED_ONLY_HEAD_CLASSES_PENDING")
        self.assertEqual(summary["head_class_labels_created"], 0)
        self.assertEqual(summary["project_status"], "FROZEN / NO-GO FOR TRAINING")

    def test_image_zip_contains_exact_original_bytes(self) -> None:
        manifest = read_csv(OUT / "image_manifest.csv")
        self.assertEqual(len(manifest), 24)
        expected_names = {row["image_name"] for row in manifest}
        self.assertEqual(len(expected_names), 24)
        with zipfile.ZipFile(OUT / "helmet_multisite_24_images.zip") as archive:
            self.assertEqual(set(archive.namelist()), expected_names)
            self.assertTrue(all(Path(name).name == name and name.lower().endswith(".jpg") for name in archive.namelist()))
            for row in manifest:
                source = ROOT / row["source_image_path"]
                source_payload = source.read_bytes()
                packaged_payload = archive.read(row["image_name"])
                self.assertEqual(packaged_payload, source_payload)
                digest = hashlib.sha256(source_payload).hexdigest()
                self.assertEqual(row["source_sha256"], digest)
                self.assertEqual(row["packaged_sha256"], digest)
                self.assertEqual(int(row["source_bytes"]), len(source_payload))

    def test_motorcycle_initialization_has_exact_schema_and_geometry(self) -> None:
        manifest = read_csv(OUT / "image_manifest.csv")
        by_stem = {Path(row["image_name"]).stem: row for row in manifest}
        label_members = {f"labels/train/{stem}.txt" for stem in by_stem}
        expected_members = {"data.yaml", "train.txt", *label_members}
        with zipfile.ZipFile(OUT / "helmet_multisite_motorcycle_init_yolo.zip") as archive:
            self.assertEqual(set(archive.namelist()), expected_members)
            data_yaml = archive.read("data.yaml").decode("utf-8")
            self.assertIn("0: motorcycle", data_yaml)
            self.assertIn("1: pillion_helmet", data_yaml)
            self.assertIn("2: pillion_no_helmet", data_yaml)
            self.assertIn("3: rider_helmet", data_yaml)
            self.assertIn("4: rider_no_helmet", data_yaml)
            train_lines = archive.read("train.txt").decode("utf-8").splitlines()
            self.assertEqual(
                set(train_lines),
                {f"data/images/train/{row['image_name']}" for row in manifest},
            )
            for member in label_members:
                tokens = archive.read(member).decode("utf-8").split()
                self.assertEqual(len(tokens), 5)
                self.assertEqual(tokens[0], "0")
                values = [float(value) for value in tokens[1:]]
                self.assertTrue(all(0 < value <= 1 for value in values))
                row = by_stem[Path(member).stem]
                image_width = int(row["image_width"])
                image_height = int(row["image_height"])
                x_center, y_center, width, height = values
                roundtrip = (
                    (x_center - width / 2) * image_width,
                    (y_center - height / 2) * image_height,
                    width * image_width,
                    height * image_height,
                )
                expected = tuple(float(row[field]) for field in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
                for actual, target in zip(roundtrip, expected):
                    self.assertAlmostEqual(actual, target, delta=0.001)

    def test_manifest_preserves_provenance_and_training_gate(self) -> None:
        manifest = read_csv(OUT / "image_manifest.csv")
        self.assertEqual(len({(row["site"], row["track_id"]) for row in manifest}), 12)
        self.assertEqual(len({row["site"] for row in manifest}), 4)
        self.assertTrue(all(row["user_content_status"] == "USER_CONFIRMED" for row in manifest))
        self.assertTrue(
            all(row["annotation_status"] == "MOTORCYCLE_INITIALIZED_ONLY_HEAD_CLASSES_PENDING" for row in manifest)
        )
        self.assertTrue(all(row["yolo_class_id"] == "0" and row["yolo_class_name"] == "motorcycle" for row in manifest))
        self.assertTrue(all(row["license"] == "CC BY 4.0" for row in manifest))
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["bbox_out_of_bounds"], 0)
        self.assertEqual(summary["duplicate_filenames"], 0)
        self.assertTrue(summary["source_images_unchanged"])
        self.assertTrue(summary["protected_inputs_unchanged"])
        self.assertTrue(summary["split_status"].startswith("NOT_ASSIGNED"))


if __name__ == "__main__":
    unittest.main()

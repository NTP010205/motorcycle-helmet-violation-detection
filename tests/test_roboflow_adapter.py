from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.data_prep.common import DataValidationError
from src.data_prep.roboflow_dataset import (
    apply_corrections_to_label_text,
    audit_roboflow_dataset,
    clip_yolo_bbox,
    load_correction_manifest,
    load_roboflow_yaml,
    normalize_with_verified_mapping,
    parse_yolo_label_line,
    remap_label_text,
    remap_label_text_with_clipping,
    validate_explicit_mapping,
)


RAW_NAMES = [
    "0",
    "1",
    "2",
    "3",
    "4",
    "motorcycle",
    "pillion_helmet",
    "pillion_no_helmet",
    "rider_helmet",
    "rider_no_helmet",
]


def create_dataset(root: Path) -> None:
    config = {
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 10,
        "names": RAW_NAMES,
    }
    (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    source_image = root / "source.jpg"
    if not cv2.imwrite(str(source_image), image):
        raise RuntimeError("Could not create test image")
    for split, class_id in (("train", 0), ("valid", 5), ("test", 0)):
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        shutil.copy2(source_image, image_dir / "same.rf.abc.jpg")
        (label_dir / "same.rf.abc.txt").write_text(
            f"{class_id} 0.5 0.5 0.5 0.5\n", encoding="utf-8"
        )
    source_image.unlink()


class RoboflowAdapterTests(unittest.TestCase):
    def test_parse_data_yaml_and_resolve_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            create_dataset(root)
            config = load_roboflow_yaml(root / "data.yaml")
        self.assertEqual(config["nc"], 10)
        self.assertEqual(config["names"][5], "motorcycle")
        self.assertTrue(all(item["exists"] for item in config["configured_paths"].values()))

    def test_audit_detects_case_b_and_cross_split_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            create_dataset(root)
            report = audit_roboflow_dataset(root)
        self.assertEqual(report["mapping_decision"]["case"], "B")
        self.assertEqual(report["totals"]["images"], 3)
        self.assertEqual(report["totals"]["bboxes"], 3)
        self.assertEqual(report["leakage_checks"]["exact_filename_cross_split_group_count"], 1)
        self.assertEqual(report["leakage_checks"]["exact_content_cross_split_group_count"], 1)

    def test_unexpected_class_and_invalid_bbox_are_rejected(self) -> None:
        with self.assertRaisesRegex(DataValidationError, "outside"):
            parse_yolo_label_line("10 0.5 0.5 0.2 0.2", class_count=10)
        with self.assertRaisesRegex(DataValidationError, "boundary"):
            parse_yolo_label_line("0 0.95 0.5 0.2 0.2", class_count=10)

    def test_mapping_requires_manual_verification_and_complete_coverage(self) -> None:
        config = {
            "mapping_verified": False,
            "raw_to_final": {0: 0, 5: 0},
            "final_names": {0: "motorcycle"},
            "allow_many_to_one": True,
            "reason": "visual review",
        }
        with self.assertRaisesRegex(DataValidationError, "mapping_verified"):
            validate_explicit_mapping(config, {0, 5})
        config["mapping_verified"] = True
        validate_explicit_mapping(config, {0, 5})
        with self.assertRaisesRegex(DataValidationError, "cover every observed class"):
            validate_explicit_mapping(config, {0, 1, 5})

    def test_safe_remap_changes_only_class_token_and_counts_rows(self) -> None:
        source = "5 0.5 0.5 0.2 0.3\n9 0.4 0.4 0.1 0.1\n"
        output, counts = remap_label_text(source, {5: 0, 9: 4}, raw_class_count=10)
        self.assertEqual(output, "0 0.5 0.5 0.2 0.3\n4 0.4 0.4 0.1 0.1\n")
        self.assertEqual(dict(counts), {5: 1, 9: 1})

    def test_controlled_clipping_uses_corners_and_logs_area_loss(self) -> None:
        clipping = clip_yolo_bbox((0.95, 0.5, 0.2, 0.2))
        self.assertAlmostEqual(clipping["clipped_yolo"][0], 0.925)
        self.assertAlmostEqual(clipping["clipped_yolo"][2], 0.15)
        self.assertAlmostEqual(clipping["area_removed_fraction"], 0.25)
        self.assertFalse(clipping["dropped_empty"])

        output, counts, events, written = remap_label_text_with_clipping(
            "5 0.95 0.5 0.2 0.2\n",
            {5: 0},
            raw_class_count=10,
            source_file="sample.txt",
            image_size=(100, 50),
            area_loss_manual_review_threshold=0.1,
        )
        self.assertEqual(output, "0 0.925 0.5 0.15 0.2\n")
        self.assertEqual(dict(counts), {5: 1})
        self.assertEqual(written, 1)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0]["requires_manual_review"])
        self.assertAlmostEqual(events[0]["clipped_corners_pixels"]["x2"], 100.0)

    def test_correction_manifest_applies_only_exact_approved_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "corrections.yaml"
            manifest_path.write_text(
                yaml.safe_dump(
                    {
                        "raw_dataset_unchanged": True,
                        "entries": [
                            {
                                "split": "train",
                                "label_filename": "sample.txt",
                                "annotation_line": 2,
                                "original_annotation": "8 0.5 0.5 0.2 0.2",
                                "old_class": 8,
                                "new_class": 9,
                                "action": "RELABEL_CLASS",
                                "reason": "bare rider head",
                                "approval_status": "APPROVED_FOR_PROCESSED",
                            }
                        ],
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            manifest = load_correction_manifest(manifest_path, raw_class_count=10)
            corrected, events = apply_corrections_to_label_text(
                "5 0.5 0.5 0.8 0.8\n8 0.5 0.5 0.2 0.2\n",
                manifest["approved_entries_by_file"][("train", "sample.txt")],
                raw_class_count=10,
                split="train",
                source_file="sample.txt",
            )
        self.assertEqual(corrected, "5 0.5 0.5 0.8 0.8\n9 0.5 0.5 0.2 0.2\n")
        self.assertEqual(events[0]["old_class"], 8)
        self.assertEqual(events[0]["new_class"], 9)

    def test_unresolved_correction_blocks_normalization_stage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "corrections.yaml"
            manifest_path.write_text(
                yaml.safe_dump(
                    {
                        "raw_dataset_unchanged": True,
                        "policy": {"unresolved_entries_block_normalization": True},
                        "entries": [
                            {
                                "split": "train",
                                "label_filename": "sample.txt",
                                "annotation_line": 1,
                                "old_class": 8,
                                "new_class": None,
                                "action": "NEEDS_REVIEW",
                                "reason": "role unclear",
                                "approval_status": "NEEDS_REVIEW",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DataValidationError, "unresolved annotation"):
                load_correction_manifest(manifest_path, raw_class_count=10)

    def test_normalization_is_locked_before_any_output_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            create_dataset(root)
            mapping_path = Path(directory) / "mapping.yaml"
            mapping_path.write_text(
                yaml.safe_dump(
                    {
                        "mapping_verified": False,
                        "raw_to_final": {0: 0, 5: 0},
                        "final_names": {0: "motorcycle"},
                        "allow_many_to_one": True,
                        "reason": "not approved",
                    }
                ),
                encoding="utf-8",
            )
            output = Path(directory) / "normalized"
            with self.assertRaisesRegex(DataValidationError, "locked"):
                normalize_with_verified_mapping(root, output, mapping_path)
            self.assertFalse(output.exists())

    def test_normalization_clips_only_processed_copy_and_writes_audit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "raw"
            root.mkdir()
            create_dataset(root)
            raw_label = root / "train" / "labels" / "same.rf.abc.txt"
            raw_label.write_text("0 0.95 0.5 0.2 0.2\n", encoding="utf-8")

            mapping_path = base / "mapping.yaml"
            mapping_path.write_text(
                yaml.safe_dump(
                    {
                        "mapping_verified": True,
                        "raw_to_final": {0: 0, 5: 0},
                        "final_names": {0: "motorcycle"},
                        "allow_many_to_one": True,
                        "reason": "synthetic verified mapping",
                    }
                ),
                encoding="utf-8",
            )
            notes_path = base / "notes.yaml"
            notes_path.write_text(
                yaml.safe_dump(
                    {
                        "bbox_events": {
                            "same.rf.abc.txt:1": {
                                "status": "VISUALLY_ACCEPTABLE_FOR_CLIPPING",
                                "note": "synthetic boundary case",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            policy_path = base / "bbox_policy.yaml"
            policy_path.write_text(
                yaml.safe_dump(
                    {
                        "policy_verified": True,
                        "mode": "clip_to_image",
                        "empty_box_action": "drop_and_log",
                        "manual_review_area_loss_threshold": 0.3,
                        "manual_review_approved": False,
                        "semantic_review_notes": "notes.yaml",
                        "semantic_review_approved": False,
                    }
                ),
                encoding="utf-8",
            )

            output = base / "normalized"
            report = normalize_with_verified_mapping(root, output, mapping_path, policy_path)
            processed = (output / "labels" / "train" / "same.rf.abc.txt").read_text(encoding="utf-8")
            audit = json.loads((output / "bbox_clipping_audit.json").read_text(encoding="utf-8"))

            self.assertEqual(raw_label.read_text(encoding="utf-8"), "0 0.95 0.5 0.2 0.2\n")
            self.assertEqual(processed, "0 0.925 0.5 0.15 0.2\n")
            self.assertEqual(report["bbox_policy"]["clipped_annotation_count"], 1)
            self.assertEqual(len(audit["events"]), 1)
            self.assertEqual(audit["events"][0]["semantic_review_status"], "VISUALLY_ACCEPTABLE_FOR_CLIPPING")

    def test_normalization_relabels_only_processed_copy_and_writes_correction_audit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "raw"
            root.mkdir()
            create_dataset(root)
            raw_label = root / "train" / "labels" / "same.rf.abc.txt"

            mapping_path = base / "mapping.yaml"
            mapping_path.write_text(
                yaml.safe_dump(
                    {
                        "mapping_verified": True,
                        "raw_to_final": {0: 0, 5: 0, 9: 1},
                        "final_names": {0: "motorcycle", 1: "rider_no_helmet"},
                        "allow_many_to_one": True,
                        "reason": "synthetic verified mapping",
                    }
                ),
                encoding="utf-8",
            )
            corrections_path = base / "corrections.yaml"
            corrections_path.write_text(
                yaml.safe_dump(
                    {
                        "raw_dataset_unchanged": True,
                        "entries": [
                            {
                                "split": "train",
                                "label_filename": "same.rf.abc.txt",
                                "annotation_line": 1,
                                "original_annotation": "0 0.5 0.5 0.5 0.5",
                                "old_class": 0,
                                "new_class": 9,
                                "action": "RELABEL_CLASS",
                                "reason": "synthetic semantic correction",
                                "approval_status": "APPROVED_FOR_PROCESSED",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            output = base / "normalized"
            report = normalize_with_verified_mapping(
                root,
                output,
                mapping_path,
                correction_manifest_path=corrections_path,
            )
            processed = (output / "labels" / "train" / "same.rf.abc.txt").read_text(encoding="utf-8")
            audit = json.loads((output / "annotation_correction_audit.json").read_text(encoding="utf-8"))

            self.assertEqual(raw_label.read_text(encoding="utf-8"), "0 0.5 0.5 0.5 0.5\n")
            self.assertEqual(processed, "1 0.5 0.5 0.5 0.5\n")
            self.assertEqual(report["corrections"]["applied_count"], 1)
            self.assertEqual(audit["events"][0]["old_class"], 0)
            self.assertEqual(audit["events"][0]["new_class"], 9)


if __name__ == "__main__":
    unittest.main()

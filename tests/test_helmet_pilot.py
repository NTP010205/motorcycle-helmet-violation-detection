from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.data_prep.helmet_pilot import (
    HTTPRangeReader,
    build_selection,
    build_annotation_tasks,
    image_member_identity,
    parse_combined_label,
    rear_pillion_helmet_positions,
    validate_selection,
    validate_yolo_rows,
    write_annotation_manifest_template,
)


class HelmetPilotTests(unittest.TestCase):
    def test_combined_label_distinguishes_driver_p0_and_rear_pillions(self) -> None:
        states = parse_combined_label("DNoHelmetP0HelmetP1HelmetP2NoHelmet")
        self.assertEqual([state.position for state in states], ["D", "P0", "P1", "P2"])
        self.assertEqual(rear_pillion_helmet_positions("DNoHelmetP0HelmetP1HelmetP2NoHelmet"), ("P1",))

    def test_combined_label_rejects_invalid_or_duplicate_positions(self) -> None:
        for label in ("P1Helmet", "DHelmetP1HelmetP1NoHelmet", "DHelmetP2HelmetP1Helmet", "DHat"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                parse_combined_label(label)

    def test_http_range_reader_is_seekable_for_zipfile(self) -> None:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("clip/frame_1.jpg", b"image-one")
            archive.writestr("clip/frame_2.jpg", b"image-two")
        payload = buffer.getvalue()
        reader = HTTPRangeReader(
            "unused",
            size=len(payload),
            fetcher=lambda start, end: payload[start : end + 1],
        )
        with zipfile.ZipFile(reader) as archive:
            self.assertEqual(archive.namelist(), ["clip/frame_1.jpg", "clip/frame_2.jpg"])
            self.assertEqual(archive.read("clip/frame_2.jpg"), b"image-two")

    def test_yolo_manifest_accepts_only_five_class_schema(self) -> None:
        valid = [{"class_id": "1", "class_name": "pillion_helmet", "x_center": "0.5", "y_center": "0.4", "width": "0.2", "height": "0.1"}]
        validate_yolo_rows(valid)
        invalid = [dict(valid[0], class_id="5")]
        with self.assertRaises(ValueError):
            validate_yolo_rows(invalid)

    def test_clip_frame_member_mapping_is_explicit(self) -> None:
        self.assertEqual(image_member_identity("part_7/Yangon_II_15/01.jpg"), ("Yangon_II_15", 1))
        self.assertEqual(image_member_identity("part_1/Mandalay_2_68/02.jpg"), ("Mandalay_2_68", 2))
        self.assertEqual(image_member_identity("part_7/Yangon_II_15/100.jpg"), ("Yangon_II_15", 100))
        with self.assertRaises(ValueError):
            image_member_identity("part_7/Yangon_II_15/frame_1.jpg")
        with self.assertRaises(ValueError):
            image_member_identity("part_8/Yangon_II_15/01.jpg")

    def test_selection_deduplicates_tracks_and_excludes_p0_from_pillions(self) -> None:
        inventory = {("clip_1", 1): "part_7/clip_1/01.jpg"}
        tracks = {
            ("clip_1", "track-a"): [
                {"track_id": "track-a", "frame_id": "1", "x": "1", "y": "2", "w": "30", "h": "40", "label": "DNoHelmetP0HelmetP1Helmet"}
            ],
            ("clip_1", "track-b"): [
                {"track_id": "track-b", "frame_id": "1", "x": "1", "y": "2", "w": "30", "h": "40", "label": "DHelmetP0Helmet"}
            ],
        }
        rows = build_selection(inventory, tracks, {"clip_1": "training"})
        validate_selection(rows)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["track_id"], "track-a")
        self.assertEqual(rows[0]["pillion_helmet_positions"], "P1")
        self.assertEqual(rows[0]["has_p0"], "TRUE")

    def test_duplicate_track_selection_is_rejected(self) -> None:
        row = {"clip_id": "clip", "track_id": "track", "combined_label": "DHelmetP1Helmet", "has_p0": "FALSE"}
        with self.assertRaises(ValueError):
            validate_selection([row, dict(row)])

    def test_annotation_task_export_and_empty_manifest_schema(self) -> None:
        row = {
            "source_archive": "image/part_7.zip",
            "clip_id": "Yangon_II_15",
            "track_id": "track",
            "combined_label": "DHelmetP1Helmet",
            "selected_frame_ids": "1",
            "image_members": "part_7/Yangon_II_15/01.jpg",
            "source_motorcycle_bboxes": "1:10:20:30:40",
            "driver_helmet_status": "Helmet",
            "pillion_helmet_positions": "P1",
        }
        tasks = build_annotation_tasks([row])
        self.assertEqual(tasks[0]["image_name"], "Yangon_II_15__f001.jpg")
        self.assertEqual(tasks[0]["source_motorcycle_bbox_width"], "30")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "manifest.csv"
            write_annotation_manifest_template(output)
            header = output.read_text(encoding="utf-8-sig").splitlines()[0]
            self.assertIn("class_id", header)
            self.assertIn("reviewer_decision", header)


if __name__ == "__main__":
    unittest.main()

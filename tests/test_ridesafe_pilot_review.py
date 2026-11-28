from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.data_prep.review_ridesafe_pilot import (
    Box,
    _rider_visual_status,
    build_group_review_rows,
    build_review_rows,
    parse_cvat_xml,
    parse_frame_step,
    run_detailed_review,
    run_review,
    summarize_group_review,
    validate_plan,
    verify_cvat_mapping,
)


XML = """<annotations><version>1.1</version><meta><job>
<size>4</size><mode>interpolation</mode><start_frame>0</start_frame>
<stop_frame>15</stop_frame><frame_filter>step=5</frame_filter></job>
<original_size><width>160</width><height>96</height></original_size></meta>
<track id="10" label="motorcycle"><box frame="10" keyframe="1" outside="0" xtl="10" ytl="30" xbr="140" ybr="90"><attribute name="motor_track_id">99</attribute></box></track>
<track id="11" label="rider"><box frame="10" keyframe="1" outside="0" xtl="20" ytl="10" xbr="70" ybr="80"><attribute name="association_id">99</attribute></box></track>
<track id="12" label="rider"><box frame="10" keyframe="1" outside="0" xtl="75" ytl="10" xbr="120" ybr="80"><attribute name="association_id">99</attribute></box></track>
<track id="13" label="helmet"><box frame="10" keyframe="1" outside="0" xtl="25" ytl="10" xbr="40" ybr="25" /></track>
</annotations>"""


def plan_row() -> dict[str, str]:
    return {
        "video_id": "sample",
        "sequence_id": "S01",
        "sequence_frame_ids": "10",
        "review_frame_id": "10",
        "candidate_track_group": "sample|10|11-12",
        "motorcycle_track_id": "10",
        "motor_track_id": "99",
        "rider_track_ids": "11;12",
    }


class RideSafePilotReviewTests(unittest.TestCase):
    def test_frame_filter_and_xml_mapping(self) -> None:
        self.assertEqual(parse_frame_step("step=5"), 5)
        self.assertIsNone(parse_frame_step("unknown"))
        with tempfile.TemporaryDirectory() as directory:
            xml_path = Path(directory) / "sample.xml"
            xml_path.write_text(XML, encoding="utf-8")
            metadata, boxes, diagnostics = parse_cvat_xml(xml_path, {10})
            self.assertEqual(metadata.filtered_size, 4)
            self.assertEqual(len(boxes[10]), 4)
            self.assertEqual(
                verify_cvat_mapping(metadata, diagnostics),
                "VERIFIED_DIRECT_SOURCE_FRAME_INDEX",
            )

    def test_plan_stays_unknown(self) -> None:
        plan = plan_row()
        candidate = {
            "video_key": "sample",
            "original_frame_index": "10",
            "candidate_track_group": "sample|10|11-12",
            "all_required_boxes_manual_keyframes": "True",
            "driver_pillion_role": "UNKNOWN_CANDIDATE_ONLY",
            "helmet_to_rider_link": "UNKNOWN_NO_DIRECT_ATTRIBUTE",
        }
        validate_plan([plan], [candidate])
        review = build_review_rows([plan])
        self.assertEqual(len(review), 2)
        self.assertTrue(all(row["role"] == "UNKNOWN" for row in review))
        self.assertTrue(
            all(row["helmet_status"] == "UNKNOWN_UNLINKED" for row in review)
        )

    def test_visual_review_outputs_context_frames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video_dir = root / "videos"
            xml_dir = root / "xml"
            output_dir = root / "out"
            video_dir.mkdir()
            xml_dir.mkdir()
            (xml_dir / "sample.xml").write_text(XML, encoding="utf-8")
            writer = cv2.VideoWriter(
                str(video_dir / "sample.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (160, 96),
            )
            self.assertTrue(writer.isOpened())
            for frame_id in range(20):
                image = np.full((96, 160, 3), frame_id * 5, dtype=np.uint8)
                writer.write(image)
            writer.release()

            reports = run_review(
                video_dir, xml_dir, [plan_row()], output_dir, context_steps=1
            )
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["mapping_status"], "VERIFIED_DIRECT_SOURCE_FRAME_INDEX")
            images = reports[0]["sequences"][0]["images"]
            self.assertEqual([item["frame_id"] for item in images], [5, 10, 15])
            self.assertTrue(all((output_dir / item["relative_path"]).is_file() for item in images))

    def test_detailed_review_creates_clean_boxed_and_group_views(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video_dir = root / "videos"
            xml_dir = root / "xml"
            output_dir = root / "detailed"
            video_dir.mkdir()
            xml_dir.mkdir()
            (xml_dir / "sample.xml").write_text(XML, encoding="utf-8")
            writer = cv2.VideoWriter(
                str(video_dir / "sample.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (160, 96),
            )
            self.assertTrue(writer.isOpened())
            for frame_id in range(20):
                writer.write(np.full((96, 160, 3), frame_id * 5, dtype=np.uint8))
            writer.release()

            reports, quality = run_detailed_review(
                video_dir, xml_dir, [plan_row()], output_dir, context_steps=0
            )
            self.assertEqual(reports[0]["independent_track_group_count"], 1)
            image = reports[0]["groups"][0]["sequences"][0]["images"][0]
            for field in (
                "full_clean",
                "full_boxed",
                "group_clean",
                "group_boxed",
                "heads_clean",
                "heads_boxed",
            ):
                self.assertTrue((output_dir / image[field]).is_file(), field)
            self.assertEqual(image["full_dimensions"], [160, 96])
            review_rows = build_group_review_rows([plan_row()], quality)
            self.assertEqual(len(review_rows), 2)
            summary = summarize_group_review(review_rows, sequence_count=1)
            self.assertEqual(summary["independent_track_group_count"], 1)
            self.assertEqual(summary["confirmed_pillion_helmet_track_group_count"], 0)
            review_rows[1].update(
                role="PILLION",
                helmet_status="HELMET",
                reviewer_decision="CONFIRMED",
            )
            summary = summarize_group_review(review_rows, sequence_count=1)
            self.assertEqual(summary["confirmed_pillion_helmet_track_group_count"], 1)

    def test_small_or_occluded_head_is_insufficient(self) -> None:
        small = Box(0, 1, "rider", 0, 0, 10, 30, "1", "0", {})
        occluded = Box(0, 2, "rider", 0, 0, 50, 100, "1", "1", {})
        self.assertEqual(_rider_visual_status(small)[0], "INSUFFICIENT_VISUAL_EVIDENCE")
        self.assertEqual(
            _rider_visual_status(occluded)[0], "INSUFFICIENT_VISUAL_EVIDENCE"
        )


if __name__ == "__main__":
    unittest.main()

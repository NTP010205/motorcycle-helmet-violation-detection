from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.data_prep.audit_ridesafe_xml import (
    audit_ridesafe_xml_directory,
    parse_ridesafe_xml,
    write_audit_outputs,
)


XML = """<annotations>
  <meta><job><size>3</size><mode>interpolation</mode><start_frame>0</start_frame>
    <stop_frame>4</stop_frame><frame_filter>step=2</frame_filter></job>
    <original_size><width>100</width><height>80</height></original_size></meta>
  <track id="10" label="motorcycle">
    <box frame="0" keyframe="1" outside="0" xtl="10" ytl="10" xbr="60" ybr="70"><attribute name="motor_track_id">42</attribute></box>
    <box frame="2" keyframe="0" outside="0" xtl="12" ytl="10" xbr="62" ybr="70"><attribute name="motor_track_id">42</attribute></box>
    <box frame="4" keyframe="1" outside="1" xtl="12" ytl="10" xbr="62" ybr="70"><attribute name="motor_track_id">42</attribute></box>
  </track>
  <track id="20" label="rider">
    <box frame="0" keyframe="1" outside="0" xtl="20" ytl="10" xbr="35" ybr="55"><attribute name="association_id">42</attribute></box>
    <box frame="2" keyframe="0" outside="0" xtl="22" ytl="10" xbr="37" ybr="55"><attribute name="association_id">42</attribute></box>
  </track>
  <track id="21" label="rider">
    <box frame="0" keyframe="1" outside="0" xtl="36" ytl="10" xbr="50" ybr="55"><attribute name="association_id">42</attribute></box>
  </track>
  <track id="22" label="rider">
    <box frame="0" keyframe="1" outside="0" xtl="65" ytl="10" xbr="75" ybr="55"><attribute name="association_id">-1</attribute></box>
  </track>
  <track id="30" label="helmet">
    <box frame="0" keyframe="1" outside="0" xtl="22" ytl="10" xbr="28" ybr="18" />
  </track>
  <track id="31" label="no_helmet">
    <box frame="2" keyframe="1" outside="0" xtl="24" ytl="10" xbr="30" ybr="18" />
  </track>
</annotations>"""


class RideSafeXmlAuditTests(unittest.TestCase):
    def test_parser_separates_tracks_frames_and_interpolation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.xml"
            path.write_text(XML, encoding="utf-8")
            parsed = parse_ridesafe_xml(path)
        self.assertEqual(parsed.metadata["job_size_filtered_frames"], 3)
        self.assertEqual(parsed.metadata["original_frame_span_count"], 5)
        self.assertEqual(parsed.metadata["frame_step"], 2)
        self.assertEqual(parsed.label_tracks["rider"], 3)
        self.assertEqual(parsed.label_valid["rider"], 4)
        self.assertEqual(parsed.label_interpolated["rider"], 1)
        self.assertEqual(len(parsed.frames), 2)
        self.assertEqual(len(parsed.frames[0]["rider"]), 3)

    def test_exact_association_builds_candidate_but_not_role(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sample.xml").write_text(XML, encoding="utf-8")
            audit, classes, associations, candidates = audit_ridesafe_xml_directory(root)
        class_by_name = {item["label"]: item for item in classes}
        self.assertEqual(audit["frames"]["with_multiple_riders"], 1)
        self.assertEqual(audit["association"]["rider_valid_boxes_association_nonnegative"], 3)
        self.assertEqual(audit["association"]["rider_valid_boxes_exact_same_frame_motor_match"], 3)
        self.assertEqual(audit["association"]["rider_valid_boxes_association_minus1"], 1)
        self.assertEqual(audit["association"]["status"], "VERIFIED_EXACT_REFERENCE_FOR_ALL_NONNEGATIVE_RIDER_BOXES")
        self.assertEqual(class_by_name["helmet"]["valid_bbox_elements"], 1)
        self.assertEqual(class_by_name["rider"]["tracks_with_valid_bbox"], 3)
        self.assertEqual(class_by_name["rider"]["tracks_without_valid_bbox"], 0)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["linked_rider_count"], 2)
        self.assertEqual(candidates[0]["driver_pillion_role"], "UNKNOWN_CANDIDATE_ONLY")
        self.assertEqual(candidates[0]["helmet_to_rider_link"], "UNKNOWN_NO_DIRECT_ATTRIBUTE")
        self.assertTrue(candidates[0]["all_required_boxes_manual_keyframes"])
        self.assertEqual(audit["candidates"]["unique_track_group_count"], 1)
        self.assertEqual(audit["candidates"]["contiguous_sequence_count"], 1)
        self.assertEqual(audit["helmet_role_linkage"]["helmet_valid_boxes_with_association_id"], 0)
        self.assertEqual(
            audit["helmet_role_linkage"]["single_rider_helmet_metadata_candidate_frames"], 0
        )
        self.assertTrue(any(row["attribute"] == "association_id" for row in associations))

    def test_report_writer_creates_all_requested_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            xml_dir = root / "xml"
            xml_dir.mkdir()
            (xml_dir / "sample.xml").write_text(XML, encoding="utf-8")
            audit, classes, associations, candidates = audit_ridesafe_xml_directory(xml_dir)
            outputs = [root / name for name in ("audit.json", "classes.csv", "assoc.csv", "candidates.csv", "report.md")]
            write_audit_outputs(
                audit,
                classes,
                associations,
                candidates,
                audit_json=outputs[0],
                class_csv=outputs[1],
                association_csv=outputs[2],
                candidate_csv=outputs[3],
                report_md=outputs[4],
            )
            self.assertTrue(all(path.is_file() for path in outputs))
            self.assertIn("UNKNOWN_NO_DIRECT_ATTRIBUTE", outputs[3].read_text(encoding="utf-8-sig"))
            self.assertIn("Không đủ cơ sở", outputs[4].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

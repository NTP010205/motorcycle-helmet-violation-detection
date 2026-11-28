from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.data_prep.common import AnnotationParseError, parse_annotation_file


class AnnotationParserTests(unittest.TestCase):
    def test_standard_seven_columns_without_header(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            path.write_text("1,2,10,20,30,40,3\n", encoding="utf-8")
            rows, errors = parse_annotation_file(path)
        self.assertEqual(errors, [])
        self.assertEqual(rows[0].video_id, 1)
        self.assertEqual(rows[0].frame, 2)
        self.assertEqual(rows[0].class_id, 3)
        self.assertIsNone(rows[0].track_id)

    def test_header_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            path.write_text(
                "video_id,frame,bb_left,bb_top,bb_width,bb_height,class\n1,1,0,0,20,20,1\n",
                encoding="utf-8",
            )
            rows, _ = parse_annotation_file(path)
        self.assertEqual(len(rows), 1)

    def test_eight_columns_require_explicit_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            path.write_text("1,2,99,10,20,30,40,3\n", encoding="utf-8")
            with self.assertRaisesRegex(AnnotationParseError, "ambiguous"):
                parse_annotation_file(path)

    def test_eight_columns_follow_explicit_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            path.write_text("1,2,99,10,20,30,40,3\n", encoding="utf-8")
            rows, _ = parse_annotation_file(
                path,
                schema="video_id,frame,track_id,bb_left,bb_top,bb_width,bb_height,class",
            )
        self.assertEqual(rows[0].track_id, 99)
        self.assertEqual(rows[0].class_id, 3)

    def test_skip_invalid_reports_line(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            path.write_text("1,1,0,0,20,20,1\n1,bad,0,0,20,20,1\n", encoding="utf-8")
            rows, errors = parse_annotation_file(path, strict=False)
        self.assertEqual(len(rows), 1)
        self.assertEqual(errors[0]["line"], 2)


if __name__ == "__main__":
    unittest.main()


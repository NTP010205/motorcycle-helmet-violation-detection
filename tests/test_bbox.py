from __future__ import annotations

import unittest

from src.data_prep.common import DataValidationError
from src.data_prep.convert_labels import bbox_to_yolo, frame_stem


class BoundingBoxTests(unittest.TestCase):
    def test_standard_conversion(self) -> None:
        self.assertEqual(bbox_to_yolo(10, 20, 20, 40, 100, 100), (0.2, 0.4, 0.2, 0.4))

    def test_out_of_bounds_box_is_clipped_by_corners(self) -> None:
        xc, yc, width, height = bbox_to_yolo(-10, 90, 30, 30, 100, 100)
        self.assertAlmostEqual(xc, 0.1)
        self.assertAlmostEqual(yc, 0.95)
        self.assertAlmostEqual(width, 0.2)
        self.assertAlmostEqual(height, 0.1)

    def test_zero_sized_box_is_rejected(self) -> None:
        with self.assertRaises(DataValidationError):
            bbox_to_yolo(0, 0, 0, 10, 100, 100)

    def test_box_outside_image_is_rejected(self) -> None:
        with self.assertRaises(DataValidationError):
            bbox_to_yolo(200, 200, 10, 10, 100, 100)

    def test_frame_indexing_starts_at_one(self) -> None:
        self.assertEqual(frame_stem(1, 1), "video_001_frame_000001")
        with self.assertRaises(DataValidationError):
            frame_stem(1, 0)


if __name__ == "__main__":
    unittest.main()


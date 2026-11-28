from __future__ import annotations

import unittest
from pathlib import Path

from src.data_prep.roboflow_review import projected_distribution


class RoboflowReviewTests(unittest.TestCase):
    def test_projected_distribution_merges_bbox_counts_but_deduplicates_images(self) -> None:
        records = [
            {
                "split": "train",
                "image_path": Path("shared.jpg"),
                "rows": [
                    {"class_id": 1, "bbox": (0.5, 0.5, 0.1, 0.1)},
                    {"class_id": 6, "bbox": (0.4, 0.4, 0.1, 0.1)},
                ],
            },
            {
                "split": "val",
                "image_path": Path("validation.jpg"),
                "rows": [{"class_id": 6, "bbox": (0.5, 0.5, 0.1, 0.1)}],
            },
        ]
        table = projected_distribution(records, {1: 1, 6: 1}, {1: "pillion_helmet"})
        self.assertEqual(table[0]["train_bbox"], 2)
        self.assertEqual(table[0]["train_images"], 1)
        self.assertEqual(table[0]["val_bbox"], 1)
        self.assertEqual(table[0]["total_images"], 2)


if __name__ == "__main__":
    unittest.main()

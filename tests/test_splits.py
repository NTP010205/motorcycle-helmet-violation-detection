from __future__ import annotations

import unittest

from src.data_prep.common import Annotation, DataValidationError
from src.data_prep.split_dataset import split_videos, validate_split


def make_annotations() -> list[Annotation]:
    rows = []
    for video_id in range(1, 11):
        rows.append(Annotation(video_id, 1, 0, 0, 10, 10, 1))
        if video_id in (2, 5, 9):
            rows.append(Annotation(video_id, 1, 10, 10, 5, 5, 7))
    return rows


class SplitTests(unittest.TestCase):
    def test_split_is_video_level_without_overlap(self) -> None:
        splits = split_videos(list(range(1, 11)), make_annotations(), seed=42)
        validate_split(splits, expected_video_ids=set(range(1, 11)))
        self.assertEqual({name: len(values) for name, values in splits.items()}, {"train": 8, "val": 1, "test": 1})

    def test_same_seed_is_reproducible(self) -> None:
        left = split_videos(list(range(1, 11)), make_annotations(), seed=42)
        right = split_videos(list(range(1, 11)), make_annotations(), seed=42)
        self.assertEqual(left, right)

    def test_group_members_stay_together(self) -> None:
        groups = {1: "camera-a", 2: "camera-a"}
        splits = split_videos(list(range(1, 11)), make_annotations(), seed=42, groups=groups)
        locations = [name for name, values in splits.items() if 1 in values or 2 in values]
        self.assertEqual(len(locations), 1)
        self.assertIn(1, splits[locations[0]])
        self.assertIn(2, splits[locations[0]])

    def test_overlap_is_rejected(self) -> None:
        with self.assertRaises(DataValidationError):
            validate_split({"train": [1], "val": [1], "test": []})


if __name__ == "__main__":
    unittest.main()


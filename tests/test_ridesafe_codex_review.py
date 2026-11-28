from __future__ import annotations

import unittest

from src.data_prep.compile_ridesafe_codex_review import merge_reviews, validate_merged


def base_row(rider: str = "1") -> dict[str, str]:
    return {
        "video_id": "video",
        "track_group": "video|0|1-2",
        "rider_track_id": rider,
        "role": "UNKNOWN",
        "helmet_status": "UNKNOWN",
        "visual_quality": "INSUFFICIENT_VISUAL_EVIDENCE",
        "reviewer_decision": "PENDING",
        "notes": "",
    }


def suggestion(rider: str = "1") -> dict[str, str]:
    return {
        "video_id": "video",
        "track_group": "video|0|1-2",
        "rider_track_id": rider,
        "suggested_role": "PILLION",
        "suggested_helmet_status": "HELMET",
        "visual_quality": "CLEAR",
        "evidence_frames": "10",
        "evidence_image_paths": "image.jpg",
        "confidence_level": "HIGH",
        "reason": "visible",
        "requires_human_confirmation": "TRUE",
    }


class RideSafeCodexReviewTests(unittest.TestCase):
    def test_suggestion_is_never_auto_confirmed(self) -> None:
        baseline = [base_row(str(index)) for index in range(25)]
        filled = [dict(row) for row in baseline]
        suggestions = [suggestion(str(index)) for index in range(25)]
        merged, preserved = merge_reviews(baseline, filled, suggestions)
        validate_merged(baseline, filled, merged, preserved)
        self.assertTrue(all(row["reviewer_decision"] == "NEEDS_REVIEW" for row in merged))

    def test_manual_change_is_preserved(self) -> None:
        baseline = [base_row(str(index)) for index in range(25)]
        filled = [dict(row) for row in baseline]
        filled[4].update(role="DRIVER", reviewer_decision="CONFIRMED", notes="human")
        suggestions = [suggestion(str(index)) for index in range(25)]
        merged, preserved = merge_reviews(baseline, filled, suggestions)
        validate_merged(baseline, filled, merged, preserved)
        self.assertEqual(merged[4], filled[4])
        self.assertEqual(len(preserved), 1)


if __name__ == "__main__":
    unittest.main()

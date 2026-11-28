from __future__ import annotations

import csv
import json
import unittest
import zlib
from collections import Counter
from pathlib import Path

from src.data_prep.helmet_pilot import rear_pillion_helmet_positions


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/helmet_multisite_pilot"


def read_csv(name: str) -> list[dict[str, str]]:
    with (OUT / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class HelmetMultisitePilotTests(unittest.TestCase):
    def test_selection_has_requested_site_and_track_balance(self) -> None:
        rows = read_csv("selection.csv")
        identities = {(row["clip_id"], row["track_id"]) for row in rows}
        self.assertEqual(len(rows), 12)
        self.assertEqual(len(identities), 12)
        self.assertEqual(
            Counter(row["observation_site"] for row in rows),
            {"Mandalay_2": 3, "Mandalay_1": 3, "Bago_urban": 3, "NyaungU_rural": 3},
        )
        self.assertEqual(len({row["clip_id"] for row in rows}), 12)
        self.assertTrue(all(rear_pillion_helmet_positions(row["combined_label"]) for row in rows))

    def test_frame_plan_matches_verified_archive_inventory(self) -> None:
        rows = read_csv("image_download_plan.csv")
        self.assertEqual(len(rows), 24)
        self.assertEqual(len({row["image_name"] for row in rows}), 24)
        self.assertEqual({row["archive"] for row in rows}, {"part_2.zip", "part_3.zip", "part_4.zip", "part_5.zip"})
        self.assertEqual(sum(int(row["compressed_bytes"]) for row in rows), 8_345_790)
        self.assertEqual(sum(int(row["image_bytes"]) for row in rows), 8_399_620)
        for row in rows:
            source = OUT / "source_images" / row["clip_id"] / f"{int(row['frame_id']):02d}.jpg"
            staged = OUT / "images" / row["image_name"]
            self.assertTrue(source.is_file(), source)
            self.assertTrue(staged.is_file(), staged)
            payload = source.read_bytes()
            self.assertEqual(len(payload), int(row["image_bytes"]))
            self.assertEqual(zlib.crc32(payload) & 0xFFFFFFFF, int(row["crc32"]))
            self.assertEqual(staged.read_bytes(), payload)

    def test_review_is_pending_and_prior_confirmation_is_unchanged(self) -> None:
        rows = read_csv("track_review.csv")
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(row["reviewer_decision"] == "PENDING" for row in rows))
        self.assertTrue(all(row["actual_rear_passenger"] == "UNKNOWN" for row in rows))
        self.assertTrue(all(row["rear_passenger_helmet"] == "UNKNOWN" for row in rows))
        summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["prior_review_unchanged"])
        self.assertEqual(summary["confirmed_new_tracks"], 0)

    def test_targeted_crop_review_artifacts_are_complete(self) -> None:
        review = OUT / "targeted_crop_review"
        summary = json.loads((review / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["project_status"], "FROZEN / NO-GO FOR TRAINING")
        self.assertEqual(summary["tracks"], 12)
        self.assertEqual(summary["frames"], 24)
        self.assertEqual(summary["clean_crops"], 24)
        self.assertEqual(summary["boxed_crops"], 24)
        self.assertEqual(summary["padding_fraction"], 0.25)
        self.assertEqual(summary["annotation_bbox_matches"], 24)
        self.assertEqual(summary["bbox_geometry_errors"], 0)
        self.assertTrue(summary["source_images_unchanged"])
        self.assertTrue(summary["annotation_zip_unchanged"])
        self.assertEqual(summary["manual_confirmations_created"], 0)

        planned_names = {row["image_name"] for row in read_csv("image_download_plan.csv")}
        clean_names = {path.name for path in (review / "crops" / "clean").glob("*.jpg")}
        boxed_names = {path.name for path in (review / "crops" / "boxed").glob("*.jpg")}
        self.assertEqual(clean_names, planned_names)
        self.assertEqual(boxed_names, planned_names)
        self.assertTrue(all((review / "crops" / "clean" / name).stat().st_size > 0 for name in planned_names))
        self.assertTrue(all((review / "crops" / "boxed" / name).stat().st_size > 0 for name in planned_names))

        html = (review / "index.html").read_text(encoding="utf-8")
        self.assertEqual(html.count('class="track"'), 12)
        self.assertEqual(html.count('class="frame"'), 24)
        for name in planned_names:
            self.assertIn(f"crops/clean/{name}", html)
            self.assertIn(f"crops/boxed/{name}", html)

    def test_manual_track_review_is_user_confirmed_and_has_exact_schema(self) -> None:
        review_path = OUT / "targeted_crop_review" / "manual_track_review.csv"
        with review_path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            self.assertEqual(
                reader.fieldnames,
                [
                    "site",
                    "track_id",
                    "passenger_present",
                    "pillion_helmet_visible",
                    "head_bbox_feasible",
                    "motorcycle_bbox_correct",
                    "notes",
                ],
            )
        self.assertEqual(len(rows), 12)
        self.assertEqual(
            {(row["site"], row["track_id"]) for row in rows},
            {(row["observation_site"], row["track_id"]) for row in read_csv("selection.csv")},
        )
        status_fields = [
            "passenger_present",
            "pillion_helmet_visible",
            "head_bbox_feasible",
            "motorcycle_bbox_correct",
        ]
        self.assertTrue(all(row[field] == "YES" for row in rows for field in status_fields))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.app import backend
from src.app.presentation import csv_bytes, display_table, excel_bytes, normalize_result
from src.integration import IntegratedPipeline


FRAME = np.zeros((600, 900, 3), dtype=np.uint8)
BIKE = [150, 310, 420, 550]
PERSON = [220, 120, 340, 390]


def detection(label, box, conf=0.9):
    return {
        "label": label,
        "conf": conf,
        "x1": box[0],
        "y1": box[1],
        "x2": box[2],
        "y2": box[3],
    }


class FakeDetector:
    def __init__(self, items):
        self.items = items

    def detect(self, frame, conf=0.25):
        return list(self.items)


class FakeClassifier:
    crop_ratio = 0.42
    threshold = 0.5

    def __call__(self, crop):
        return {"helmet": True, "conf": 0.8}


class FakeRecovery:
    conf = 0.25

    def __init__(self, proposals=(), bikes=()):
        self.proposals = list(proposals)
        self.bikes = list(bikes)

    def detect(self, frame, bikes):
        return list(self.proposals), list(self.bikes), 0


def pipeline(items, *, recovery=None, enabled=True, error=None):
    return IntegratedPipeline(
        FakeDetector(items),
        FakeClassifier(),
        recovery=recovery,
        recovery_enabled=enabled,
        recovery_weights="weights/yolov8n.pt",
        recovery_error=error,
    )


def test_missing_recovery_is_explicit_and_bike_stays_review():
    result = pipeline(
        [detection("motorcycle", BIKE)],
        recovery=None,
        error="Missing checkpoint",
    ).analyze(FRAME)
    assert result["recovery"]["status"] == "UNAVAILABLE"
    assert result["recovery"]["available"] is False
    assert result["bikes"][0]["verdict"] == "review"
    assert "person_recovery_unavailable" in result["bikes"][0]["review_reasons"]


def test_recovered_person_keeps_unknown_role_review_without_fake_head_check():
    proposal = {"bbox": PERSON, "conf": 0.88, "class_id": 0}
    result = pipeline(
        [detection("motorcycle", BIKE)],
        recovery=FakeRecovery([proposal]),
    ).analyze(FRAME)
    rider = result["bikes"][0]["recovered_riders"][0]
    assert rider["origin"] == "recovered"
    assert rider["source"] == "coco_person_recovery"
    assert rider["role"] == "unknown"
    assert rider["needs_review"] is True
    assert rider["head_check"]["status"] == "head_locator_unavailable"
    assert rider["head_check"]["helmet"] is None
    assert result["bikes"][0]["verdict"] == "review"
    assert result["coverage"]["recovered_people"] == 1


def test_primary_and_recovered_duplicate_is_not_double_counted():
    primary = detection("rider_helmet", PERSON)
    proposal = {"bbox": PERSON, "conf": 0.88, "class_id": 0}
    result = pipeline(
        [detection("motorcycle", BIKE), primary],
        recovery=FakeRecovery([proposal]),
    ).analyze(FRAME)
    assert len(result["bikes"][0]["riders"]) == 1
    assert result["bikes"][0]["recovered_riders"] == []
    assert result["coverage"]["recovery_duplicates_discarded"] == 1


def test_recovered_unassigned_is_visible_in_ui_csv_and_excel():
    proposal = {"bbox": [650, 100, 760, 400], "conf": 0.77, "class_id": 0}
    result = pipeline(
        [detection("motorcycle", BIKE)],
        recovery=FakeRecovery([proposal]),
    ).analyze(FRAME)
    rows = normalize_result(result, "frame.png")
    recovered = next(row for row in rows if row["kind"] == "recovered_unassigned")
    assert recovered["role"] == "unknown"
    assert recovered["helmet"] is None
    assert recovered["status"] == "review"
    assert recovered["detection_source"] == "coco_person_recovery"
    table = display_table(rows)
    assert "Nguồn phát hiện" in table.columns
    assert b"coco_person_recovery" in csv_bytes(rows)
    assert excel_bytes(rows)[:2] == b"PK"


def test_no_detection_and_invalid_frame_branches():
    result = pipeline([], recovery=FakeRecovery()).analyze(FRAME)
    assert result["bikes"] == []
    assert result["recovery"]["status"] == "READY"
    with pytest.raises(ValueError, match="BGR"):
        pipeline([], recovery=FakeRecovery()).analyze(FRAME[:, :, 0])


def test_recovered_motorcycle_is_review_only():
    recovered_bike = {"bbox": BIKE, "conf": 0.75, "class_id": 3}
    proposal = {"bbox": PERSON, "conf": 0.8, "class_id": 0}
    result = pipeline(
        [], recovery=FakeRecovery([proposal], [recovered_bike])
    ).analyze(FRAME)
    assert result["bikes"][0]["source"] == "coco_motorcycle_recovery"
    assert result["bikes"][0]["verdict"] == "review"
    assert result["bikes"][0]["violation"] is False


def test_missing_tv1_checkpoint_is_a_fatal_backend_diagnostic(monkeypatch, tmp_path):
    missing = tmp_path / "missing-tv1.pt"
    monkeypatch.setattr(backend, "DETECTOR_WEIGHTS", missing)
    problems = backend.backend_diagnostics()
    assert any("missing-tv1.pt" in problem for problem in problems)


def test_overlapping_bikes_remain_review_not_forced_violation():
    bike2 = [175, 310, 445, 550]
    result = pipeline(
        [
            detection("motorcycle", BIKE, 0.9),
            detection("motorcycle", bike2, 0.89),
            detection("rider_helmet", PERSON),
        ],
        recovery=FakeRecovery(),
    ).analyze(FRAME)
    selected = next(bike for bike in result["bikes"] if bike["riders"])
    assert selected["verdict"] == "review"
    assert "ambiguous_bike_match" in selected["review_reasons"]


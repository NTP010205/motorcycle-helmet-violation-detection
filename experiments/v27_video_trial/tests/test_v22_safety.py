from __future__ import annotations

import numpy as np

from src.integration import IntegratedPipeline
from src.integration.vehicle_crosscheck import VehicleCrossChecker


FRAME = np.zeros((720, 1100, 3), dtype=np.uint8)
BIKE = [140, 350, 410, 610]
DRIVER_HEAD = [185, 180, 255, 245]
PILLION_HEAD = [295, 180, 365, 245]


def detection(label, box, conf=0.9):
    return dict(
        label=label,
        conf=conf,
        x1=box[0],
        y1=box[1],
        x2=box[2],
        y2=box[3],
    )


class FakeDetector:
    def __init__(self, items):
        self.items = list(items)

    def detect(self, frame, conf=0.25):
        return list(self.items)


class SequenceClassifier:
    crop_ratio = 0.42
    threshold = 0.32

    def __init__(self, values):
        self.values = list(values)
        self.calls = 0

    def __call__(self, crop):
        value = self.values[self.calls]
        self.calls += 1
        helmet, confidence = value
        return {
            "helmet": helmet,
            "conf": confidence,
            "p_helmet": confidence if helmet else 1-confidence,
            "p_no_helmet": confidence if not helmet else 1-confidence,
        }


class FakeRecovery:
    conf = 0.25

    def __init__(self, people=(), bikes=()):
        self.people = list(people)
        self.bikes = list(bikes)

    def detect(self, frame, bikes):
        return list(self.people), list(self.bikes), 0


class EvidenceChecker:
    def __init__(self, evidence):
        self.evidence = list(evidence)
        self.assessor = object.__new__(VehicleCrossChecker)
        self.assessor.conflict_min_confidence = 0.55
        self.assessor.overlap_iomin = 0.50
        self.assessor.confidence_margin_over_motorcycle = 0.10

    def detect(self, frame):
        return list(self.evidence), 0

    def assess(self, bbox, evidence):
        return self.assessor.assess(bbox, evidence)


def vehicle(label="motorcycle", conf=0.9, box=BIKE):
    ids = {"car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
    return {
        "class_id": ids[label],
        "label": label,
        "conf": conf,
        "bbox": list(box),
        "source": "coco_vehicle_crosscheck",
    }


def make_pipeline(items, classifier, *, people=(), vehicles=None):
    checker = EvidenceChecker(vehicles if vehicles is not None else [vehicle()])
    return IntegratedPipeline(
        FakeDetector(items),
        classifier,
        recovery=FakeRecovery(people),
        recovery_enabled=True,
        recovery_weights="weights/yolov8n.pt",
        vehicle_crosschecker=checker,
        vehicle_crosscheck_enabled=True,
        head_crop_ratio=0.42,
        head_min_crop_pixels=12,
        head_confirmation_min_confidence=0.75,
        role_min_confidence=0.60,
        helmet_min_confidence=0.60,
    )


def test_driver_no_helmet_and_pillion_helmet_are_kept_when_both_models_agree():
    classifier = SequenceClassifier([(False, 0.95), (True, 0.95)])
    result = make_pipeline(
        [
            detection("motorcycle", BIKE),
            detection("rider_no_helmet", DRIVER_HEAD),
            detection("pillion_helmet", PILLION_HEAD),
        ],
        classifier,
    ).analyze(FRAME)
    riders = result["bikes"][0]["riders"]
    assert [(r["role"], r["helmet"]) for r in riders] == [
        ("driver", False),
        ("p1", True),
    ]
    assert result["bikes"][0]["violation"] is True
    assert classifier.calls == 2


def test_driver_helmet_and_pillion_no_helmet_are_kept_when_both_models_agree():
    classifier = SequenceClassifier([(True, 0.96), (False, 0.96)])
    result = make_pipeline(
        [
            detection("motorcycle", BIKE),
            detection("rider_helmet", DRIVER_HEAD),
            detection("pillion_no_helmet", PILLION_HEAD),
        ],
        classifier,
    ).analyze(FRAME)
    riders = result["bikes"][0]["riders"]
    assert [(r["role"], r["helmet"]) for r in riders] == [
        ("driver", True),
        ("p1", False),
    ]
    assert result["bikes"][0]["violation"] is True


def test_low_confidence_pillion_no_helmet_becomes_unknown_without_erasing_raw_tv1():
    classifier = SequenceClassifier([(True, 0.91)])
    result = make_pipeline(
        [
            detection("motorcycle", BIKE),
            detection("pillion_no_helmet", PILLION_HEAD, 0.363),
        ],
        classifier,
    ).analyze(FRAME)
    rider = result["bikes"][0]["riders"][0]
    assert rider["detector_label"] == "pillion_no_helmet"
    assert rider["detector_conf"] == 0.363
    assert rider["detector_role"] == "p1"
    assert rider["detector_helmet"] is False
    assert rider["role"] == "unknown"
    assert rider["helmet"] is None
    assert "head_model_disagreement" in rider["review_reasons"]
    assert result["bikes"][0]["verdict"] == "review"
    assert result["bikes"][0]["violation"] is False


def test_high_confidence_tv1_tv2_helmet_disagreement_never_overwrites_or_violates():
    classifier = SequenceClassifier([(True, 0.94)])
    result = make_pipeline(
        [
            detection("motorcycle", BIKE),
            detection("rider_no_helmet", DRIVER_HEAD, 0.92),
        ],
        classifier,
    ).analyze(FRAME)
    rider = result["bikes"][0]["riders"][0]
    assert rider["detector_helmet"] is False
    assert rider["head_check"]["helmet"] is True
    assert rider["helmet"] is None
    assert rider["semantic_resolution"]["tv2_overrode_tv1"] is False
    assert result["bikes"][0]["violation"] is False
    assert result["bikes"][0]["verdict"] == "review"


def test_recovered_person_without_head_locator_does_not_call_tv2():
    classifier = SequenceClassifier([])
    proposal = {"bbox": [180, 90, 360, 600], "conf": 0.88, "class_id": 0}
    result = make_pipeline(
        [detection("motorcycle", BIKE)], classifier, people=[proposal]
    ).analyze(FRAME)
    recovered = result["bikes"][0]["recovered_riders"][0]
    assert classifier.calls == 0
    assert recovered["head_check"]["status"] == "head_locator_unavailable"
    assert recovered["helmet"] is None
    assert recovered["role"] == "unknown"


def test_full_person_recovery_matching_primary_head_is_not_double_counted():
    classifier = SequenceClassifier([(True, 0.95)])
    proposal = {"bbox": [150, 120, 310, 620], "conf": 0.88, "class_id": 0}
    result = make_pipeline(
        [
            detection("motorcycle", BIKE),
            detection("rider_helmet", DRIVER_HEAD),
        ],
        classifier,
        people=[proposal],
    ).analyze(FRAME)
    assert len(result["bikes"][0]["riders"]) == 1
    assert result["bikes"][0]["recovered_riders"] == []
    assert result["coverage"]["recovery_duplicates_discarded"] == 1


def test_strong_truck_evidence_flags_conflict_but_preserves_tv1_box():
    classifier = SequenceClassifier([])
    result = make_pipeline(
        [detection("motorcycle", BIKE, 0.85)],
        classifier,
        vehicles=[vehicle("truck", 0.92)],
    ).analyze(FRAME)
    bike = result["bikes"][0]
    assert bike["bbox"] == [float(value) for value in BIKE]
    assert bike["vehicle_crosscheck"]["status"] == "VEHICLE_CLASS_CONFLICT"
    assert bike["vehicle_crosscheck"]["best_conflict"]["label"] == "truck"
    assert bike["verdict"] == "review"


def test_coco_vehicle_mistake_never_deletes_tv1_motorcycle():
    classifier = SequenceClassifier([])
    result = make_pipeline(
        [detection("motorcycle", BIKE, 0.90)],
        classifier,
        vehicles=[vehicle("car", 0.88)],
    ).analyze(FRAME)
    assert len(result["bikes"]) == 1
    assert result["bikes"][0]["vehicle_crosscheck"]["status"] == "VEHICLE_CLASS_CONFLICT"
    assert result["bikes"][0]["verdict"] == "review"


def test_motorcycle_evidence_wins_over_weaker_car_evidence():
    classifier = SequenceClassifier([])
    result = make_pipeline(
        [detection("motorcycle", BIKE, 0.90)],
        classifier,
        vehicles=[vehicle("motorcycle", 0.90), vehicle("car", 0.62)],
    ).analyze(FRAME)
    bike = result["bikes"][0]
    assert bike["vehicle_crosscheck"]["status"] == "MOTORCYCLE_SUPPORTED"
    assert "vehicle_class_conflict" not in bike["review_reasons"]


def test_no_detection_remains_empty_without_invented_violation():
    classifier = SequenceClassifier([])
    result = make_pipeline([], classifier, vehicles=[]).analyze(FRAME)
    assert result["bikes"] == []
    assert result["unassigned_riders"] == []
    assert result["recovered_unassigned_people"] == []


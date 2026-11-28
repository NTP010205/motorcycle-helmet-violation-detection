"""pytest chạy offline KHÔNG cần Ultralytics, không dùng điểm giả làm điểm model."""
import copy
import math
import numpy as np
import pytest

from src.association import iou, associate_detections
from src.pipeline import analyze, VideoAnalyzer
from src.tv3_demo import rows_for_csv, draw_analysis

FRAME = np.zeros((720, 1100, 3), dtype=np.uint8)


def d(label, box, conf=.9):
    return {"label": label, "conf": conf, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}


BIKE_A = [140, 350, 410, 610]
DRIVER_A = [180, 185, 270, 405]
PILLION_A = [295, 190, 380, 390]
BIKE_B = [600, 345, 860, 605]
DRIVER_B = [635, 190, 720, 395]


def call(items, **kwargs):
    return analyze(FRAME, detector=lambda frame, conf: items, **kwargs)


def test_iou():
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert 0 < iou([0, 0, 10, 10], [5, 5, 15, 15]) < 1


def test_driver_no_helmet_assigned_and_violation():
    output = call([d("motorcycle", BIKE_A), d("rider_no_helmet", DRIVER_A)])
    assert len(output["bikes"]) == 1
    bike = output["bikes"][0]
    assert bike["violation"] is True
    assert bike["needs_review"] is False
    assert bike["riders"][0]["role"] == "driver"
    assert bike["riders"][0]["helmet"] is False


def test_pillion_no_helmet_one_violation_for_correct_bike():
    items = [d("motorcycle", BIKE_A), d("motorcycle", BIKE_B),
             d("rider_helmet", DRIVER_A), d("pillion_no_helmet", PILLION_A),
             d("rider_helmet", DRIVER_B)]
    output = call(items)
    assert len(output["bikes"]) == 2
    assert [b["violation"] for b in output["bikes"]] == [True, False]
    assert [r["role"] for r in output["bikes"][0]["riders"]] == ["driver", "p1"]
    assert output["unassigned_riders"] == []


def test_empty_and_bike_without_riders_is_unknown_not_compliant():
    assert call([])["bikes"] == []
    result = call([d("motorcycle", BIKE_A)])
    assert result["bikes"][0]["violation"] is False
    assert result["bikes"][0]["needs_review"] is True
    assert "no_rider_detected" in result["bikes"][0]["review_reasons"]


def test_unassigned_no_helmet_not_automatically_bike_violation():
    result = call([d("motorcycle", BIKE_A), d("rider_no_helmet", DRIVER_B)])
    assert result["bikes"][0]["violation"] is False
    assert result["unassigned_riders"][0]["reason"] == "no_matching_motorcycle"


def test_no_motorbike_still_records_unassigned():
    result = call([d("rider_no_helmet", DRIVER_B)])
    assert result["bikes"] == []
    assert len(result["unassigned_riders"]) == 1


def test_pillion_without_driver_requires_review():
    result = call([d("motorcycle", BIKE_A), d("pillion_no_helmet", PILLION_A)])
    bike = result["bikes"][0]
    assert bike["violation"] is True
    assert bike["needs_review"] is True
    assert "missing_driver" in bike["review_reasons"]


def test_borderline_confidence_review():
    result = call([d("motorcycle", BIKE_A), d("rider_no_helmet", DRIVER_A, .52)])
    assert result["bikes"][0]["needs_review"] is True
    assert "low_or_borderline_confidence" in result["bikes"][0]["review_reasons"]


def test_duplicate_driver_role_not_double_assigned():
    result = call([d("motorcycle", BIKE_A), d("rider_helmet", DRIVER_A, .93),
                   d("rider_no_helmet", [185, 180, 275, 405], .58)])
    assert len(result["bikes"][0]["riders"]) == 1
    assert result["bikes"][0]["needs_review"] is True
    assert result["unassigned_riders"] == []  # TV3 V2 loại dự đoán trùng từ một người
    assert len(result["suppressed_detections"]) == 1
    assert "conflicting_helmet_predictions" in result["bikes"][0]["review_reasons"]


def test_head_classifier_disagreement_requires_review():
    crops = []
    def classify(crop):
        crops.append(crop.shape)
        return {"helmet": True, "conf": .93}
    result = call([d("motorcycle", BIKE_A), d("rider_no_helmet", DRIVER_A)], head_classifier=classify)
    assert crops and crops[0][0] < DRIVER_A[3]-DRIVER_A[1]
    assert result["bikes"][0]["riders"][0]["helmet"] is False  # không ghi đè TV1
    assert "head_model_disagreement" in result["bikes"][0]["review_reasons"]


def test_head_classifier_error_does_not_crash():
    def classify(crop):
        raise RuntimeError("model missing")
    result = call([d("motorcycle", BIKE_A), d("rider_helmet", DRIVER_A)], head_classifier=classify)
    assert "head_check_unavailable" in result["bikes"][0]["review_reasons"]


def test_timestamp_frame_number_and_no_input_mutation():
    items = [d("motorcycle", BIKE_A), d("rider_helmet", DRIVER_A)]
    copy_items, copy_frame = copy.deepcopy(items), FRAME.copy()
    result = call(items, frame_index=21, fps=10)
    assert result["timestamp_s"] == 2.0
    assert result["frame"] == 21
    assert items == copy_items and np.array_equal(FRAME, copy_frame)


def test_video_analyzer_frame_increments_only_on_success():
    det = lambda f, conf: []
    stream = VideoAnalyzer(fps=20, detector=det)
    assert stream.analyze(FRAME)["frame"] == 1
    assert stream.analyze(FRAME)["timestamp_s"] == .05
    with pytest.raises(ValueError):
        stream.analyze(FRAME[:, :, 0])
    assert stream.frame_index == 2


def test_bad_frame_index_and_fps():
    with pytest.raises(ValueError):
        call([], frame_index=0)
    with pytest.raises(ValueError):
        call([], fps=0)


def test_invalid_and_unknown_class():
    with pytest.raises(ValueError, match="Unknown detection label"):
        call([d("P2NoHelmet", DRIVER_A)])
    with pytest.raises(ValueError, match="Confidence"):
        call([d("motorcycle", BIKE_A, 1.5)])
    with pytest.raises(ValueError):
        call([d("motorcycle", [100, 300, 40, 400])])


def test_rows_render():
    result = call([d("motorcycle", BIKE_A), d("rider_no_helmet", DRIVER_A)])
    assert rows_for_csv(result)[0]["suspected_violation"] is True
    assert draw_analysis(FRAME, result).shape == FRAME.shape


def test_tv1_real_smoke_detections_geometry():
    # SỐ ĐO THẬT đã có trong JSON smoke_results.json của Phát; không gọi mock YOLO.
    # Mẫu này thể hiện rider bbox phần lớn nằm trên bike, IoU gần 0.
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    source = json.loads((root / "evaluation" / "smoke_results.json").read_text(encoding="utf-8"))
    dets = source["real_inference"]["detections"]
    shape = source["input"]["shape_bgr"]
    frame = np.zeros(shape, dtype=np.uint8)
    result = analyze(frame, detector=lambda f, conf: dets)
    assert len(result["bikes"]) == 1
    assert result["bikes"][0]["riders"][0]["role"] == "p1"
    assert result["bikes"][0]["needs_review"] is True  # thiếu driver trong inference


def test_two_bikes_close_ambiguous_marks_review():
    # Hai xe chồng một phần: không nên kết luận chắc chắn khi scores sát nhau.
    bike1 = [140, 350, 410, 610]
    bike2 = [165, 350, 435, 610]
    rider = [200, 180, 285, 405]
    out = call([d("motorcycle", bike1), d("motorcycle", bike2),
                d("rider_no_helmet", rider)])
    assert sum(len(b["riders"]) for b in out["bikes"]) == 1
    chosen = next(b for b in out["bikes"] if b["riders"])
    assert "ambiguous_bike_match" in chosen["review_reasons"]


def test_manual_metric_blank_is_null_and_scored_from_human_labels(tmp_path):
    from src.association.review_metrics import score_manual_review
    path = tmp_path / "manual.csv"
    path.write_text("manual_assignment_correct,manual_violation_correct,error_reason\n"
                    ",,\ntrue,false,che_khuat\nfalse,true,xe_sat_nhau\n", encoding="utf-8")
    scored = score_manual_review(path)
    assert scored["total_rows"] == 3
    assert scored["assignment_reviewed"] == 2
    assert scored["assignment_correct"] == 1
    assert scored["assignment_accuracy_on_reviewed_sample"] == .5
    assert scored["violation_correct"] == 1


def test_manual_metric_no_reviews_no_accuracy(tmp_path):
    from src.association.review_metrics import score_manual_review
    path = tmp_path / "manual.csv"
    path.write_text("manual_assignment_correct,manual_violation_correct\n,\n", encoding="utf-8")
    scored = score_manual_review(path)
    assert scored["assignment_accuracy_on_reviewed_sample"] is None
    assert scored["violation_accuracy_on_reviewed_sample"] is None


def test_very_low_confidence_also_needs_review():
    output = call([d("motorcycle", BIKE_A), d("rider_no_helmet", DRIVER_A, .30)])
    assert output["bikes"][0]["needs_review"] is True

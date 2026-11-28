"""UI contract checks; no detector, checkpoint, or backend patching."""
from __future__ import annotations

import copy
import csv
import io
import unittest

import numpy as np
from openpyxl import load_workbook
from PIL import Image

from src.app.presentation import (
    DEMO_LABEL, STATUS_COLORS, TABLE_COLUMNS, crop_evidence, csv_bytes,
    demo_data, display_table, excel_bytes, filter_rows, normalize_result,
    render_frame,
)


def sample_result():
    return {
        "frame": 31, "timestamp_s": 1.001001,
        "bikes": [{"bbox": [20, 30, 130, 95], "conf": 0.88,
                   "verdict": "suspected_violation", "needs_review": True,
                   "violation": True, "review_reasons": ["head_model_disagreement"],
                   "riders": [
                       {"bbox": [40, 30, 100, 80], "role": "driver", "helmet": False,
                        "conf": 0.83, "head_check": {"status": "ok", "helmet": True, "conf": 0.9}},
                       {"bbox": [105, 20, 125, 70], "role": "p1", "helmet": True, "conf": 0.87},
                   ]}],
        "unassigned_riders": [{"bbox": [150, 20, 180, 75], "conf": 0.51,
                                "reason": "role_conflict"}],
    }


def test_review_precedence_preserves_bike_verdict_and_original_labels():
    result = sample_result()
    original = copy.deepcopy(result)
    rows = normalize_result(result, "mẫu.png")
    assert rows[0]["status"] == "review"
    assert rows[0]["verdict"] == "suspected_violation"
    assert rows[0]["helmet"] is False
    assert rows[0]["head_check"]["helmet"] is True
    assert rows[1]["helmet"] is True
    assert rows[1]["verdict"] == "suspected_violation"  # Explicitly a bike verdict.
    assert rows[0]["frame"] == 31
    assert rows[0]["timestamp_s"] == 1.001001
    rows[0]["bbox"][0] = 999
    rows[0]["head_check"]["helmet"] = False
    rows[0]["review_reasons"].append("UI_ONLY")
    assert result == original


def test_unassigned_unknown_fields_do_not_become_compliant_or_assigned():
    row = normalize_result(sample_result(), "frame.png")[-1]
    assert row["kind"] == "unassigned"
    assert row["status"] == "review"
    assert row["bike_index"] is None
    assert row["verdict"] is None
    assert row["role"] is None
    assert row["helmet"] is None
    record = display_table([row]).iloc[0]
    assert record["Vai trò"] == "Chưa xác định"
    assert record["Trạng thái mũ (detector)"] == "Chưa xác định"
    assert record["Liên kết xe"] == "Chưa ghép được với xe"
    assert "role_conflict" in record["Lý do cần xem xét"]


def test_lone_bike_is_not_classified_from_violation_false():
    rows = normalize_result({"frame": 1, "bikes": [{"violation": False, "riders": []}]}, "a.jpg")
    assert len(rows) == 1
    assert rows[0]["kind"] == "bike"
    assert rows[0]["status"] == "unknown"
    assert rows[0]["helmet"] is None
    assert rows[0]["role"] is None
    assert rows[0]["conf"] is None


def test_filter_intersection_empty_selections_and_no_input_mutation():
    rows = normalize_result(sample_result(), "a.jpg")
    original = copy.deepcopy(rows)
    assert len(filter_rows(rows)) == 3
    assert filter_rows(rows, statuses=[]) == []
    assert filter_rows(rows, roles=[]) == []
    assert len(filter_rows(rows, statuses=["review"], roles=["driver"])) == 1
    assert filter_rows(rows, statuses=["no_violation_detected"], roles=["driver"]) == []
    assert filter_rows(rows, roles=["unknown"])[0]["kind"] == "unassigned"
    assert rows == original


def test_empty_results_keep_export_schema():
    assert normalize_result({"bikes": [], "unassigned_riders": []}, "empty.png") == []
    assert list(display_table([]).columns) == TABLE_COLUMNS
    data = csv_bytes([])
    assert data.startswith(b"\xef\xbb\xbf")
    assert list(csv.reader(io.StringIO(data.decode("utf-8-sig")))) == [TABLE_COLUMNS]


def test_exports_match_filtered_rows_and_label_illustrative_data():
    rows = normalize_result(sample_result(), "mẫu kiểm tra.png", mode="demo")
    filtered = filter_rows(rows, roles=["p1"])
    csv_data = csv_bytes(filtered)
    assert csv_data.startswith(b"\xef\xbb\xbf")
    records = list(csv.DictReader(io.StringIO(csv_data.decode("utf-8-sig"))))
    assert len(records) == 1
    assert records[0]["Nguồn"] == "mẫu kiểm tra.png"
    assert records[0]["Loại dữ liệu"] == DEMO_LABEL
    assert records[0]["Thời điểm (s)"] == "1.001001"
    workbook = load_workbook(io.BytesIO(excel_bytes(filtered)), data_only=False)
    sheet = workbook.active
    assert sheet.max_row == 2
    assert sheet.cell(2, 2).value == "mẫu kiểm tra.png"
    assert sheet.cell(2, 3).value == "tv1_primary"
    assert sheet.cell(2, 4).value == DEMO_LABEL
    assert sheet.cell(2, 6).value == 1.001001
    assert sheet.freeze_panes == "A2"


def test_export_formula_protection_does_not_change_raw_or_display_source():
    hostile_source = "  =HYPERLINK(\"https://example.invalid\",\"open\")"
    rows = normalize_result(sample_result(), hostile_source)
    assert display_table(rows).iloc[0]["Nguồn"] == hostile_source
    records = list(csv.DictReader(io.StringIO(csv_bytes(rows).decode("utf-8-sig"))))
    assert records[0]["Nguồn"] == "'" + hostile_source
    workbook = load_workbook(io.BytesIO(excel_bytes(rows)), data_only=False)
    assert workbook.active.cell(2, 2).data_type == "s"
    assert workbook.active.cell(2, 2).value == "'" + hostile_source
    assert rows[0]["source"] == hostile_source


def test_native_boxes_remain_aligned_when_whole_image_scales_and_input_stays_bgr():
    frame = np.full((100, 200, 3), [10, 20, 30], dtype=np.uint8)
    original = frame.copy()
    row = {"id": "1:b1:r1", "bbox": [40, 30, 100, 80], "status": "suspected_violation"}
    image = render_frame(frame, [row])
    assert image.size == (200, 100)
    assert image.getpixel((190, 90)) == (30, 20, 10)
    color = tuple(bytes.fromhex(STATUS_COLORS["suspected_violation"].lstrip("#")))
    assert image.getpixel((40, 50)) == color
    smaller = image.resize((100, 50), Image.Resampling.NEAREST)
    assert smaller.getpixel((20, 25)) == color
    assert np.array_equal(frame, original)


def test_opaque_masks_apply_after_boxes_and_crops_use_masked_image():
    frame = np.full((100, 200, 3), 255, dtype=np.uint8)
    row = {"id": "1:b1:r1", "bbox": [40, 30, 100, 80], "status": "review"}
    image = render_frame(frame, [row], masks=[[35, 25, 105, 85]])
    assert image.getpixel((40, 50)) == (23, 33, 43)
    crop = crop_evidence(image, [40, 30, 100, 80])
    assert crop.size == (60, 50)
    assert np.all(np.asarray(crop) == [23, 33, 43])
    assert crop_evidence(image, [10, 10, 10, 10]) is None
    assert crop_evidence(image, [float("nan"), 0, 2, 2]) is None
    assert crop_evidence(image, [-20, -20, 20, 20]).size == (20, 20)
    assert frame[50, 40].tolist() == [255, 255, 255]


def test_demo_has_separate_scene_and_all_statuses_without_backend_imports():
    image, result = demo_data()
    assert image.dtype == np.uint8
    assert image.shape == (700, 1200, 3)
    rows = normalize_result(result, "Minh họa UI", mode="demo")
    assert {row["status"] for row in rows} == {"review", "suspected_violation", "no_violation_detected"}
    assert any(row["kind"] == "unassigned" for row in rows)
    assert all(value == DEMO_LABEL for value in display_table(rows)["Loại dữ liệu"])


def load_tests(loader, tests, pattern):
    """Expose these independent contract checks to standard unittest discovery."""
    return unittest.TestSuite(
        unittest.FunctionTestCase(function)
        for name, function in sorted(globals().items())
        if name.startswith("test_") and callable(function)
    )


if __name__ == "__main__":
    unittest.main()

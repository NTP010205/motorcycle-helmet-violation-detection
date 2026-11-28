"""Presentation only: preserve backend facts, draw evidence, and export visible rows.

Bike verdicts describe a bike, never an individual rider. No model or association
code is imported here. The illustrative fixture is deliberately separate.
"""
from __future__ import annotations

import copy
import io
import math
import os
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


STATUS_LABELS = {
    "review": "Cần xem xét",
    "suspected_violation": "Nghi vi phạm",
    "no_violation_detected": "Chưa phát hiện vi phạm",
    "unknown": "UNKNOWN · Chưa xác định",
}
STATUS_COLORS = {
    "review": "#AA6200",
    "suspected_violation": "#C2363D",
    "no_violation_detected": "#20724B",
    "unknown": "#596777",
}
ROLE_LABELS = {
    "driver": "Người lái",
    "p1": "Người ngồi sau 1",
    "p2": "Người ngồi sau 2",
    "p0": "Người ngồi phía trước",
    "unknown": "Chưa xác định",
}
DEMO_LABEL = "Dữ liệu minh họa — chưa chạy mô hình"
REASON_LABELS = {
    "no_rider_detected": "Chưa phát hiện người trên xe",
    "missing_driver": "Chưa phát hiện người lái",
    "missing_p1": "Chưa phát hiện người ngồi sau 1",
    "head_check_unavailable": "Chưa có kết quả kiểm tra vùng đầu",
    "head_model_disagreement": "Detector và bộ phân loại vùng đầu chưa thống nhất",
    "low_or_borderline_confidence": "Độ tin cậy thấp hoặc sát ngưỡng xem xét",
    "ambiguous_bike_match": "Liên kết người với xe chưa rõ ràng",
    "conflicting_helmet_predictions": "Các phát hiện trùng có nhãn mũ khác nhau",
    "no_matching_motorcycle": "Chưa ghép được với xe",
    "role_conflict": "Chưa ghép được với xe do xung đột vai trò",
    "no_primary_rider_detected": "TV1 chưa phát hiện người trên xe",
    "recovered_person_role_unverified": "Người phục hồi chưa xác minh vai trò",
    "motorcycle_recovered_not_primary": "Xe chỉ được tìm thấy bởi recovery",
    "person_recovery_unavailable": "Person recovery không khả dụng",
    "vehicle_class_conflict": "TV1 motorcycle mâu thuẫn với loại xe COCO",
    "vehicle_crosscheck_unavailable": "Không có kiểm tra chéo loại phương tiện",
    "head_check_low_confidence": "TV2 có độ tin cậy chưa đủ ngưỡng xác nhận",
    "head_locator_unavailable": "Recovered person chưa có bbox vùng đầu hợp lệ",
    "role_unverified": "Vai trò driver/pillion chưa đủ bằng chứng",
    "helmet_status_unverified": "Trạng thái mũ chưa đủ bằng chứng",
    "semantic_evidence_incomplete": "Bằng chứng ngữ nghĩa chưa đầy đủ",
}
TABLE_COLUMNS = [
    "Mã bằng chứng", "Nguồn", "Nguồn phát hiện", "Loại dữ liệu", "Số khung", "Thời điểm (s)",
    "Liên kết xe", "Vai trò", "Vai trò TV1", "Trạng thái mũ (đã giải quyết)",
    "Trạng thái mũ (detector)", "Độ tin cậy (detector)", "Kiểm tra phương tiện",
    "Trạng thái hiển thị", "Kết luận xe (gốc)", "Lý do cần xem xét",
    "Kiểm tra vùng đầu (TV2)",
]


def _ui_font(size=13):
    """Use a local Unicode font for Vietnamese annotations; never download fonts."""
    candidates = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/segoeui.ttf",
                  Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                  Path("/System/Library/Fonts/Supplemental/Arial.ttf")]
    for path in candidates:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def helmet_label(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "Có mũ" if value else "Không có mũ"
    return "Chưa xác định"


def role_label(value: Any) -> str:
    if value is None or value == "":
        return ROLE_LABELS["unknown"]
    return ROLE_LABELS.get(value, f"Chưa xác định ({value})")


def reasons_label(reasons: Sequence[str] | str | None) -> str:
    if not reasons:
        return "—"
    values = [reasons] if isinstance(reasons, str) else reasons
    return "; ".join(
        f"{REASON_LABELS[item]} [{item}]" if item in REASON_LABELS else str(item)
        for item in values
    )


def _list_reasons(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _display_status(record: Mapping[str, Any]) -> str:
    # Presentation precedence only; never derive a verdict from violation/helmet.
    if record.get("needs_review") is True or record.get("verdict") == "review":
        return "review"
    verdict = record.get("verdict")
    return verdict if verdict in STATUS_LABELS else "unknown"


def normalize_result(result: Mapping[str, Any], source: str, mode: str = "model") -> list[dict]:
    """Create detached rows without changing the original pipeline result.

    A rider inherits the *bike* verdict for display and filtering. An unassigned
    rider has no bike verdict; the amber display denotes an unresolved link.
    """
    frame = result.get("frame")
    common = {"source": source, "mode": mode, "frame": frame,
              "timestamp_s": result.get("timestamp_s")}
    rows = []
    for bike_index, bike in enumerate(result.get("bikes") or [], 1):
        riders = bike.get("riders") or []
        recovered_riders = bike.get("recovered_riders") or []
        shared = {
            **common, "bike_index": bike_index,
            "bike_bbox": copy.deepcopy(bike.get("bbox")),
            "verdict": bike.get("verdict"), "status": _display_status(bike),
            "needs_review": bike.get("needs_review"),
            "bike_violation": bike.get("violation"),
            "review_reasons": _list_reasons(bike.get("review_reasons")),
            "vehicle_crosscheck": copy.deepcopy(bike.get("vehicle_crosscheck")),
        }
        if not riders and not recovered_riders:
            rows.append({
                **copy.deepcopy(shared), "id": f"{frame}:b{bike_index}", "kind": "bike",
                "role": None, "helmet": None, "conf": bike.get("conf"),
                "bbox": copy.deepcopy(bike.get("bbox")), "head_check": None,
                "detection_source": bike.get("source") or "tv1_primary",
                "detector_role": None, "detector_helmet": None,
            })
        for rider_index, rider in enumerate(riders, 1):
            row = {
                **copy.deepcopy(shared), "id": f"{frame}:b{bike_index}:r{rider_index}",
                "kind": "rider", "role": rider.get("role"), "helmet": rider.get("helmet"),
                "conf": rider.get("conf"), "bbox": copy.deepcopy(rider.get("bbox")),
                "head_check": copy.deepcopy(rider.get("head_check")),
                "detection_source": rider.get("source") or "tv1_primary",
                "detector_role": rider.get("detector_role", rider.get("role")),
                "detector_helmet": rider.get("detector_helmet", rider.get("helmet")),
                "semantic_resolution": copy.deepcopy(rider.get("semantic_resolution")),
            }
            # Future backend schemas may explicitly flag an individual rider.
            if rider.get("needs_review") is True or rider.get("verdict") == "review":
                row["status"] = "review"
            row["review_reasons"].extend(_list_reasons(rider.get("review_reasons")))
            rows.append(row)
        for recovered_index, rider in enumerate(recovered_riders, 1):
            reasons = _list_reasons(shared.get("review_reasons"))
            reasons.extend(_list_reasons(rider.get("review_reasons")))
            if "recovered_person_role_unverified" not in reasons:
                reasons.append("recovered_person_role_unverified")
            rows.append({
                **copy.deepcopy(shared),
                "id": f"{frame}:b{bike_index}:rr{recovered_index}",
                "kind": "recovered",
                "role": "unknown",
                "helmet": None,
                "conf": rider.get("conf"),
                "bbox": copy.deepcopy(rider.get("bbox")),
                "head_check": copy.deepcopy(rider.get("head_check")),
                "detection_source": rider.get("source") or "coco_person_recovery",
                "detector_role": None,
                "detector_helmet": None,
                "status": "review",
                "needs_review": True,
                "verdict": "review",
                "review_reasons": reasons,
            })
    for index, rider in enumerate(result.get("unassigned_riders") or [], 1):
        reasons = _list_reasons(rider.get("review_reasons"))
        if rider.get("reason"):
            reasons.append(str(rider["reason"]))
        rows.append({
            **common, "id": f"{frame}:u{index}", "kind": "unassigned", "bike_index": None,
            "bike_bbox": None, "role": rider.get("role"), "helmet": rider.get("helmet"),
            "conf": rider.get("conf"), "bbox": copy.deepcopy(rider.get("bbox")),
            "verdict": None, "status": "review", "needs_review": rider.get("needs_review"),
            "bike_violation": None, "review_reasons": reasons,
            "head_check": copy.deepcopy(rider.get("head_check")),
            "detection_source": rider.get("source") or "tv1_primary",
            "detector_role": rider.get("detector_role", rider.get("role")),
            "detector_helmet": rider.get("detector_helmet", rider.get("helmet")),
            "vehicle_crosscheck": None,
        })
    for index, rider in enumerate(result.get("recovered_unassigned_people") or [], 1):
        reasons = _list_reasons(rider.get("review_reasons"))
        if rider.get("reason"):
            reasons.append(str(rider["reason"]))
        rows.append({
            **common,
            "id": f"{frame}:ru{index}",
            "kind": "recovered_unassigned",
            "bike_index": None,
            "bike_bbox": None,
            "role": "unknown",
            "helmet": None,
            "conf": rider.get("conf"),
            "bbox": copy.deepcopy(rider.get("bbox")),
            "verdict": "review",
            "status": "review",
            "needs_review": True,
            "bike_violation": None,
            "review_reasons": reasons,
            "head_check": copy.deepcopy(rider.get("head_check")),
            "detection_source": rider.get("source") or "coco_person_recovery",
            "detector_role": None,
            "detector_helmet": None,
            "vehicle_crosscheck": None,
        })
    return rows


def filter_rows(rows: Sequence[dict], statuses=None, roles=None) -> list[dict]:
    """None includes every value; an empty selection includes no rows."""
    allowed_statuses = None if statuses is None else set(statuses)
    allowed_roles = None if roles is None else set(roles)
    return [row for row in rows
            if (allowed_statuses is None or row.get("status", "unknown") in allowed_statuses)
            and (allowed_roles is None or (row.get("role") or "unknown") in allowed_roles)]


def _number_or_missing(value: Any) -> float | int | str:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return "Chưa có dữ liệu"


def _head_label(check: Mapping | None) -> str:
    if not check:
        return "Chưa có dữ liệu"
    if check.get("status") == "ok":
        confidence = check.get("conf")
        confidence_text = f" · {confidence:.1%}" if isinstance(confidence, (int, float)) else ""
        return f"{helmet_label(check.get('helmet'))}{confidence_text} (kiểm tra chéo)"
    if check.get("status") == "error":
        return f"Lỗi kiểm tra: {check.get('message') or 'chưa có chi tiết'}"
    if check.get("status") == "invalid_crop":
        return "Vùng ảnh đầu không hợp lệ"
    if check.get("status") == "head_locator_unavailable":
        return "Không chạy TV2: recovered person chưa có bbox đầu được xác minh"
    if check.get("status") == "insufficient_visual_evidence":
        return "Không chạy TV2: vùng đầu quá nhỏ"
    return f"Chưa xác định ({check.get('status', 'thiếu trạng thái')})"


def _vehicle_label(check: Mapping | None) -> str:
    if not check:
        return "Chưa có dữ liệu"
    status = check.get("status", "UNKNOWN")
    conflict = check.get("best_conflict") or {}
    if status == "VEHICLE_CLASS_CONFLICT":
        confidence = conflict.get("conf")
        suffix = f" {confidence:.1%}" if isinstance(confidence, (int, float)) else ""
        return f"VEHICLE_CLASS_CONFLICT: {conflict.get('label', 'vehicle')}{suffix} · REVIEW"
    if status == "MOTORCYCLE_SUPPORTED":
        return "COCO hỗ trợ motorcycle"
    if status == "NO_MATCH":
        return "COCO không có bằng chứng xe trùng khớp"
    return str(status)


def display_table(rows: Sequence[dict]) -> pd.DataFrame:
    records = []
    for row in rows:
        confidence = row.get("conf")
        records.append({
            "Mã bằng chứng": row.get("id"), "Nguồn": row.get("source"),
            "Nguồn phát hiện": row.get("detection_source") or "Chưa xác định",
            "Loại dữ liệu": DEMO_LABEL if row.get("mode") == "demo" else "Kết quả mô hình",
            "Số khung": _number_or_missing(row.get("frame")),
            "Thời điểm (s)": _number_or_missing(row.get("timestamp_s")),
            "Liên kết xe": (f"Xe {row['bike_index']} trong khung" if row.get("bike_index") is not None
                            else "Chưa ghép được với xe"),
            "Vai trò": role_label(row.get("role")),
            "Vai trò TV1": role_label(row.get("detector_role")),
            "Trạng thái mũ (đã giải quyết)": helmet_label(row.get("helmet")),
            "Trạng thái mũ (detector)": helmet_label(row.get("detector_helmet")),
            "Độ tin cậy (detector)": (f"{confidence:.1%}" if isinstance(confidence, (int, float))
                                     and math.isfinite(confidence) else "Chưa có dữ liệu"),
            "Kiểm tra phương tiện": _vehicle_label(row.get("vehicle_crosscheck")),
            "Trạng thái hiển thị": STATUS_LABELS.get(row.get("status"), STATUS_LABELS["unknown"]),
            "Kết luận xe (gốc)": row.get("verdict") or "Chưa có kết luận",
            "Lý do cần xem xét": reasons_label(row.get("review_reasons")),
            "Kiểm tra vùng đầu (TV2)": _head_label(row.get("head_check")),
        })
    return pd.DataFrame(records, columns=TABLE_COLUMNS)


def _spreadsheet_text(value: Any) -> Any:
    # Escape formulas in downloaded copies only (including hostile filenames).
    if isinstance(value, str) and (value[:1] in ("\t", "\r", "\n")
                                  or value.lstrip()[:1] in ("=", "+", "-", "@")):
        return "'" + value
    return value


def _export_table(rows: Sequence[dict]) -> pd.DataFrame:
    table = display_table(rows)
    return pd.DataFrame({column: table[column].map(_spreadsheet_text) for column in table.columns})


def csv_bytes(rows: Sequence[dict]) -> bytes:
    return _export_table(rows).to_csv(index=False, lineterminator="\r\n").encode("utf-8-sig")


def excel_bytes(rows: Sequence[dict]) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        _export_table(rows).to_excel(writer, sheet_name="Bằng chứng đang xem", index=False)
        sheet = writer.sheets["Bằng chứng đang xem"]
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="244D76")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        sheet.row_dimensions[1].height = 32
        for index in range(1, len(TABLE_COLUMNS) + 1):
            sheet.column_dimensions[get_column_letter(index)].width = 27 if index != 12 else 60
    return output.getvalue()


def _clipped_box(bbox, width: int, height: int) -> tuple[int, int, int, int] | None:
    if bbox is None or not isinstance(bbox, (list, tuple, np.ndarray)) or len(bbox) != 4:
        return None
    try:
        coordinates = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in coordinates):
        return None
    x1, y1, x2, y2 = coordinates
    left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
    right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
    return (left, top, right, bottom) if right > left and bottom > top else None


def render_frame(frame_bgr: np.ndarray, rows: Sequence[dict], masks=(), selected_id=None) -> Image.Image:
    """Draw onto a copy at native resolution; responsive layout scales it as one image.

    Masks are pixel [x1,y1,x2,y2] rectangles, applied last to the display copy.
    They never affect model input, raw results, or the original array.
    """
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Ảnh hiển thị phải có định dạng BGR (H, W, 3).")
    if frame_bgr.size == 0 or frame_bgr.dtype != np.uint8:
        raise ValueError("Ảnh hiển thị phải là uint8 và không rỗng.")
    output = Image.fromarray(np.ascontiguousarray(frame_bgr[:, :, ::-1]))
    draw = ImageDraw.Draw(output)
    font = _ui_font()
    stroke = max(2, round(min(output.size) / 230))
    drawn_bikes = set()
    for row in rows:
        color = STATUS_COLORS.get(row.get("status"), STATUS_COLORS["unknown"])
        bike_key = (row.get("frame"), row.get("bike_index"))
        bike_box = _clipped_box(row.get("bike_bbox"), *output.size)
        if bike_box and bike_key not in drawn_bikes:
            x1, y1, x2, y2 = bike_box
            draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=stroke)
            drawn_bikes.add(bike_key)
        bbox = _clipped_box(row.get("bbox"), *output.size)
        if not bbox:
            continue
        x1, y1, x2, y2 = bbox
        width = stroke + 2 if row.get("id") == selected_id else stroke
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=width)
        tag = str(row.get("id", "?"))
        if row.get("kind") in {"unassigned", "recovered_unassigned"}:
            tag += " | Chưa ghép xe"
        elif row.get("kind") == "recovered":
            tag += " | Recovered · REVIEW"
        label_box = draw.textbbox((0, 0), tag, font=font)
        label_width = min(output.width, label_box[2] - label_box[0] + 10)
        label_height = label_box[3] - label_box[1] + 8
        label_x = min(x1, max(0, output.width - label_width))
        label_y = max(0, y1 - label_height)
        draw.rectangle((label_x, label_y, label_x + label_width, label_y + label_height), fill=color)
        draw.text((label_x + 5, label_y + 3 - label_box[1]), tag, fill="white", font=font)
    for region in masks:
        bbox = _clipped_box(region, *output.size)
        if bbox:
            x1, y1, x2, y2 = bbox
            draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill="#17212B")
    return output


def crop_evidence(display_image: Image.Image, bbox) -> Image.Image | None:
    """A display crop of an already masked image; never a head-classifier input."""
    bounds = _clipped_box(bbox, *display_image.size)
    return display_image.crop(bounds) if bounds else None


def demo_data() -> tuple[np.ndarray, dict]:
    """A fictional scene and explicit UI fixture, unrelated to any test prediction."""
    canvas = Image.new("RGB", (1200, 700), "#E8EDF0")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 1200, 100), fill="#DCE5E9")
    draw.rectangle((0, 100, 1200, 650), fill="#CFD7DD")
    draw.rectangle((0, 650, 1200, 700), fill="#E7ECEF")
    for left in range(0, 1200, 140):
        draw.rectangle((left, 390, left + 70, 398), fill="#F8FAFC")
    for cx, cy, paint in [(210, 360, "#3F6E92"), (560, 390, "#536F82"), (900, 355, "#537B78")]:
        draw.ellipse((cx - 65, cy + 60, cx - 15, cy + 110), fill="#354655")
        draw.ellipse((cx + 45, cy + 60, cx + 95, cy + 110), fill="#354655")
        draw.polygon([(cx - 50, cy + 80), (cx - 10, cy + 20), (cx + 65, cy + 20),
                      (cx + 80, cy + 80)], fill=paint)
        draw.line([(cx + 50, cy + 30), (cx + 55, cy - 12), (cx + 85, cy - 12)], fill="#354655", width=8)
        # Geometric avatars deliberately contain no face or license plate.
        draw.rounded_rectangle((cx - 20, cy - 90, cx + 35, cy + 30), radius=15, fill="#8194A5")
        draw.ellipse((cx - 17, cy - 135, cx + 32, cy - 86), fill="#9BAAB5")
        draw.line((cx + 5, cy + 5, cx + 35, cy + 55), fill="#61788B", width=14)
    draw.rounded_rectangle((1020, 160, 1068, 285), radius=12, fill="#8194A5")
    draw.ellipse((1020, 112, 1068, 160), fill="#9BAAB5")
    draw.text((32, 28), DEMO_LABEL, fill="#244D76", font=_ui_font(22))
    draw.text((32, 668), "Sơ đồ giả lập để kiểm tra giao diện · Không phải ảnh giao thông thật", fill="#46596A", font=_ui_font(16))
    result = {
        "frame": 1, "timestamp_s": 0.0,
        "bikes": [
            {"bbox": [130, 340, 315, 480], "conf": 0.91, "violation": True,
             "needs_review": True, "verdict": "review", "review_reasons": ["head_model_disagreement"],
             "riders": [{"role": "driver", "helmet": False, "conf": 0.86,
                         "bbox": [182, 220, 255, 405],
                         "head_check": {"status": "ok", "helmet": True, "conf": 0.83}}]},
            {"bbox": [475, 370, 665, 510], "conf": 0.93, "violation": True,
             "needs_review": False, "verdict": "suspected_violation", "review_reasons": [],
             "riders": [{"role": "driver", "helmet": False, "conf": 0.89,
                         "bbox": [532, 250, 605, 435],
                         "head_check": {"status": "ok", "helmet": False, "conf": 0.87}}]},
            {"bbox": [815, 335, 1005, 475], "conf": 0.90, "violation": False,
             "needs_review": False, "verdict": "no_violation_detected", "review_reasons": [],
             "riders": [{"role": "driver", "helmet": True, "conf": 0.92,
                         "bbox": [872, 215, 945, 400],
                         "head_check": {"status": "ok", "helmet": True, "conf": 0.91}}]},
        ],
        "unassigned_riders": [{"role": "p1", "helmet": None, "conf": 0.54,
                                "bbox": [1014, 106, 1074, 292], "reason": "no_matching_motorcycle"}],
        "suppressed_detections": [],
        "tv2": {"enabled": True, "policy": "review"},
    }
    return np.ascontiguousarray(np.asarray(canvas)[:, :, ::-1]), result

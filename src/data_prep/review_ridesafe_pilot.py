"""Create a read-only visual review package for selected RideSafe videos.

The tool never edits XML or video files. CVAT frame numbers are used directly
only after the job's start/stop/size/frame_filter relationship is verified.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2


DRAW_LABELS = {"rider", "motorcycle", "helmet", "no_helmet"}
COLORS = {
    "motorcycle": (0, 215, 255),
    "rider": (255, 160, 20),
    "helmet": (30, 210, 30),
    "no_helmet": (40, 40, 235),
}
REVIEW_FIELDS = [
    "video_id",
    "frame_id",
    "sequence_id",
    "motorcycle_track_group",
    "motorcycle_track_id",
    "motor_track_id",
    "rider_track_id",
    "association_id",
    "helmet_status",
    "role",
    "label_quality",
    "reviewer_decision",
    "notes",
]
GROUP_REVIEW_FIELDS = [
    "video_id",
    "track_group",
    "rider_track_id",
    "role",
    "helmet_status",
    "visual_quality",
    "reviewer_decision",
    "notes",
]


@dataclass(frozen=True)
class CvatMetadata:
    start_frame: int
    stop_frame: int
    filtered_size: int
    frame_filter: str
    step: int | None
    width: int
    height: int
    fps: float | None


@dataclass(frozen=True)
class Box:
    frame: int
    track_id: int
    label: str
    xtl: float
    ytl: float
    xbr: float
    ybr: float
    keyframe: str
    occluded: str
    attributes: dict[str, str]


def _int(value: str | None, name: str) -> int:
    if value is None:
        raise ValueError(f"Missing integer metadata: {name}")
    return int(value)


def parse_frame_step(frame_filter: str) -> int | None:
    match = re.fullmatch(r"\s*step\s*=\s*(\d+)\s*", frame_filter or "")
    if not match:
        return None
    step = int(match.group(1))
    return step if step > 0 else None


def parse_cvat_xml(
    xml_path: Path, wanted_frames: set[int] | None = None
) -> tuple[CvatMetadata, dict[int, list[Box]], dict[str, int]]:
    metadata: CvatMetadata | None = None
    boxes: dict[int, list[Box]] = {}
    current_track_id: int | None = None
    current_label: str | None = None
    all_box_frames = 0
    misaligned_box_frames = 0

    for event, element in ET.iterparse(xml_path, events=("start", "end")):
        tag = element.tag.rsplit("}", 1)[-1]
        if event == "start" and tag == "track":
            current_track_id = int(element.attrib["id"])
            current_label = element.attrib["label"]
            continue
        if event == "end" and tag == "meta":
            job = element.find("job")
            original = element.find("original_size")
            if job is None or original is None:
                raise ValueError(f"Incomplete CVAT metadata in {xml_path}")
            frame_filter = job.findtext("frame_filter", default="")
            metadata = CvatMetadata(
                start_frame=_int(job.findtext("start_frame"), "start_frame"),
                stop_frame=_int(job.findtext("stop_frame"), "stop_frame"),
                filtered_size=_int(job.findtext("size"), "size"),
                frame_filter=frame_filter,
                step=parse_frame_step(frame_filter),
                width=_int(original.findtext("width"), "width"),
                height=_int(original.findtext("height"), "height"),
                fps=(
                    float(job.findtext("fps"))
                    if job.findtext("fps") not in (None, "")
                    else None
                ),
            )
            element.clear()
            continue
        if event == "end" and tag == "box":
            if current_track_id is None or current_label is None:
                raise ValueError("CVAT box encountered outside a track")
            frame = int(element.attrib["frame"])
            all_box_frames += 1
            if metadata and metadata.step and (
                (frame - metadata.start_frame) % metadata.step != 0
            ):
                misaligned_box_frames += 1
            if (
                element.attrib.get("outside") == "0"
                and current_label in DRAW_LABELS
                and (wanted_frames is None or frame in wanted_frames)
            ):
                attributes = {
                    child.attrib.get("name", ""): (child.text or "").strip()
                    for child in element.findall("attribute")
                }
                box = Box(
                    frame=frame,
                    track_id=current_track_id,
                    label=current_label,
                    xtl=float(element.attrib["xtl"]),
                    ytl=float(element.attrib["ytl"]),
                    xbr=float(element.attrib["xbr"]),
                    ybr=float(element.attrib["ybr"]),
                    keyframe=element.attrib.get("keyframe", "UNKNOWN"),
                    occluded=element.attrib.get("occluded", "UNKNOWN"),
                    attributes=attributes,
                )
                boxes.setdefault(frame, []).append(box)
            element.clear()
            continue
        if event == "end" and tag == "track":
            current_track_id = None
            current_label = None
            element.clear()

    if metadata is None:
        raise ValueError(f"Missing CVAT metadata in {xml_path}")
    diagnostics = {
        "all_box_elements": all_box_frames,
        "misaligned_box_frames": misaligned_box_frames,
    }
    return metadata, boxes, diagnostics


def verify_cvat_mapping(metadata: CvatMetadata, diagnostics: dict[str, int]) -> str:
    if metadata.step is None:
        return "UNKNOWN_UNSUPPORTED_FRAME_FILTER"
    expected_size = ((metadata.stop_frame - metadata.start_frame) // metadata.step) + 1
    if expected_size != metadata.filtered_size:
        return "MISMATCH_FILTERED_SIZE"
    if diagnostics["misaligned_box_frames"]:
        return "MISMATCH_BOX_FRAME_ALIGNMENT"
    return "VERIFIED_DIRECT_SOURCE_FRAME_INDEX"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_plan(
    plan_rows: list[dict[str, str]], candidate_rows: list[dict[str, str]]
) -> None:
    candidate_index = {
        (
            row["video_key"],
            row["original_frame_index"],
            row["candidate_track_group"],
        ): row
        for row in candidate_rows
    }
    seen: set[tuple[str, str]] = set()
    for row in plan_rows:
        key = (row["video_id"], row["sequence_id"])
        if key in seen:
            raise ValueError(f"Duplicate pilot sequence: {key}")
        seen.add(key)
        candidate_key = (
            row["video_id"],
            row["review_frame_id"],
            row["candidate_track_group"],
        )
        candidate = candidate_index.get(candidate_key)
        if candidate is None:
            raise ValueError(f"Pilot row is not present in candidate audit: {candidate_key}")
        if candidate["all_required_boxes_manual_keyframes"] != "True":
            raise ValueError(f"Pilot review frame is not a manual keyframe: {candidate_key}")
        if candidate["driver_pillion_role"] != "UNKNOWN_CANDIDATE_ONLY":
            raise ValueError(f"Unexpected role status in candidate audit: {candidate_key}")
        if candidate["helmet_to_rider_link"] != "UNKNOWN_NO_DIRECT_ATTRIBUTE":
            raise ValueError(f"Unexpected helmet linkage status: {candidate_key}")


def build_review_rows(plan_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for plan in plan_rows:
        for rider_track_id in plan["rider_track_ids"].split(";"):
            if not rider_track_id:
                continue
            rows.append(
                {
                    "video_id": plan["video_id"],
                    "frame_id": plan["review_frame_id"],
                    "sequence_id": plan["sequence_id"],
                    "motorcycle_track_group": plan["candidate_track_group"],
                    "motorcycle_track_id": plan["motorcycle_track_id"],
                    "motor_track_id": plan["motor_track_id"],
                    "rider_track_id": rider_track_id,
                    "association_id": plan["motor_track_id"],
                    "helmet_status": "UNKNOWN_UNLINKED",
                    "role": "UNKNOWN",
                    "label_quality": "UNREVIEWED",
                    "reviewer_decision": "PENDING",
                    "notes": "",
                }
            )
    return rows


def write_review_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _split_ids(value: str) -> set[int]:
    return {int(item) for item in value.split(";") if item.strip()}


def _group_plan_rows(
    plan_rows: list[dict[str, str]],
) -> list[tuple[tuple[str, str], list[dict[str, str]]]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in plan_rows:
        key = (row["video_id"], row["candidate_track_group"])
        grouped.setdefault(key, []).append(row)
    return list(grouped.items())


def _bounds_for_boxes(boxes: list[Box]) -> tuple[float, float, float, float] | None:
    if not boxes:
        return None
    return (
        min(box.xtl for box in boxes),
        min(box.ytl for box in boxes),
        max(box.xbr for box in boxes),
        max(box.ybr for box in boxes),
    )


def _padded_bounds(
    bounds: tuple[float, float, float, float],
    width: int,
    height: int,
    *,
    pad_x: float,
    pad_y: float,
    min_width: int,
    min_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bounds
    box_width = max(1.0, x2 - x1)
    box_height = max(1.0, y2 - y1)
    target_width = max(float(min_width), box_width * (1.0 + 2.0 * pad_x))
    target_height = max(float(min_height), box_height * (1.0 + 2.0 * pad_y))
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    left = max(0, math.floor(center_x - target_width / 2.0))
    top = max(0, math.floor(center_y - target_height / 2.0))
    right = min(width, math.ceil(center_x + target_width / 2.0))
    bottom = min(height, math.ceil(center_y + target_height / 2.0))
    if right - left < min_width:
        if left == 0:
            right = min(width, min_width)
        elif right == width:
            left = max(0, width - min_width)
    if bottom - top < min_height:
        if top == 0:
            bottom = min(height, min_height)
        elif bottom == height:
            top = max(0, height - min_height)
    return left, top, right, bottom


def _box_center_in_bounds(box: Box, bounds: tuple[int, int, int, int]) -> bool:
    center_x = (box.xtl + box.xbr) / 2.0
    center_y = (box.ytl + box.ybr) / 2.0
    left, top, right, bottom = bounds
    return left <= center_x <= right and top <= center_y <= bottom


def _relevant_boxes(
    frame_boxes: list[Box], plan: dict[str, str], width: int, height: int
) -> tuple[list[Box], list[Box], tuple[int, int, int, int] | None]:
    rider_ids = _split_ids(plan["rider_track_ids"])
    motorcycle_id = int(plan["motorcycle_track_id"])
    base = [
        box
        for box in frame_boxes
        if (box.label == "motorcycle" and box.track_id == motorcycle_id)
        or (box.label == "rider" and box.track_id in rider_ids)
    ]
    base_bounds = _bounds_for_boxes(base)
    if base_bounds is None:
        return [], [], None
    group_bounds = _padded_bounds(
        base_bounds,
        width,
        height,
        pad_x=0.45,
        pad_y=0.38,
        min_width=420,
        min_height=320,
    )
    headgear = [
        box
        for box in frame_boxes
        if box.label in {"helmet", "no_helmet"}
        and _box_center_in_bounds(box, group_bounds)
    ]
    related = base + headgear
    combined = _bounds_for_boxes(related)
    if combined is not None:
        group_bounds = _padded_bounds(
            combined,
            width,
            height,
            pad_x=0.40,
            pad_y=0.35,
            min_width=420,
            min_height=320,
        )
    return base, related, group_bounds


def _head_bounds(
    related: list[Box], width: int, height: int
) -> tuple[int, int, int, int] | None:
    rider_boxes = [box for box in related if box.label == "rider"]
    if not rider_boxes:
        return None
    head_regions: list[tuple[float, float, float, float]] = []
    for box in rider_boxes:
        rider_height = box.ybr - box.ytl
        head_regions.append((box.xtl, box.ytl, box.xbr, box.ytl + rider_height * 0.45))
    region = (
        min(item[0] for item in head_regions),
        min(item[1] for item in head_regions),
        max(item[2] for item in head_regions),
        max(item[3] for item in head_regions),
    )
    preliminary = _padded_bounds(
        region,
        width,
        height,
        pad_x=0.55,
        pad_y=0.65,
        min_width=260,
        min_height=200,
    )
    headgear = [
        box
        for box in related
        if box.label in {"helmet", "no_helmet"}
        and _box_center_in_bounds(box, preliminary)
    ]
    if headgear:
        all_bounds = head_regions + [
            (box.xtl, box.ytl, box.xbr, box.ybr) for box in headgear
        ]
        region = (
            min(item[0] for item in all_bounds),
            min(item[1] for item in all_bounds),
            max(item[2] for item in all_bounds),
            max(item[3] for item in all_bounds),
        )
    return _padded_bounds(
        region,
        width,
        height,
        pad_x=0.55,
        pad_y=0.65,
        min_width=260,
        min_height=200,
    )


def _rider_visual_status(box: Box | None) -> tuple[str, list[str]]:
    if box is None:
        return "INSUFFICIENT_VISUAL_EVIDENCE", ["RIDER_BOX_MISSING"]
    reasons: list[str] = []
    width = box.xbr - box.xtl
    estimated_head_height = (box.ybr - box.ytl) * 0.35
    if width < 24 or estimated_head_height < 24:
        reasons.append("HEAD_REGION_TOO_SMALL")
    if box.occluded == "1":
        reasons.append("RIDER_OCCLUDED")
    if reasons:
        return "INSUFFICIENT_VISUAL_EVIDENCE", reasons
    return "REVIEW_REQUIRED", []


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _save_jpeg(path: Path, image: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"Cannot write image: {path}")


def _crop(image: Any, bounds: tuple[int, int, int, int]) -> Any:
    left, top, right, bottom = bounds
    return image[top:bottom, left:right].copy()


def build_group_review_rows(
    plan_rows: list[dict[str, str]],
    rider_quality: dict[tuple[str, str, int], str] | None = None,
) -> list[dict[str, str]]:
    rider_quality = rider_quality or {}
    rows: list[dict[str, str]] = []
    for (video_id, group), group_rows in _group_plan_rows(plan_rows):
        rider_ids: set[int] = set()
        for row in group_rows:
            rider_ids.update(_split_ids(row["rider_track_ids"]))
        for rider_id in sorted(rider_ids):
            rows.append(
                {
                    "video_id": video_id,
                    "track_group": group,
                    "rider_track_id": str(rider_id),
                    "role": "UNKNOWN",
                    "helmet_status": "UNKNOWN",
                    "visual_quality": rider_quality.get(
                        (video_id, group, rider_id), "REVIEW_REQUIRED"
                    ),
                    "reviewer_decision": "PENDING",
                    "notes": "",
                }
            )
    return rows


def merge_group_review_csv(
    path: Path, generated_rows: list[dict[str, str]]
) -> list[dict[str, str]]:
    existing: dict[tuple[str, str, str], dict[str, str]] = {}
    if path.is_file():
        for row in _load_csv(path):
            existing[(row["video_id"], row["track_group"], row["rider_track_id"])] = row
    merged: list[dict[str, str]] = []
    for generated in generated_rows:
        key = (
            generated["video_id"],
            generated["track_group"],
            generated["rider_track_id"],
        )
        old = existing.get(key)
        if old:
            merged.append({field: old.get(field, generated[field]) for field in GROUP_REVIEW_FIELDS})
        else:
            merged.append(generated)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=GROUP_REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(merged)
    return merged


def summarize_group_review(
    rows: list[dict[str, str]], *, sequence_count: int
) -> dict[str, Any]:
    groups = {(row["video_id"], row["track_group"]) for row in rows}
    reviewed = {
        (row["video_id"], row["track_group"])
        for row in rows
        if row["reviewer_decision"].strip().upper() not in {"", "PENDING"}
    }
    confirmed = {
        (row["video_id"], row["track_group"])
        for row in rows
        if row["role"].strip().upper() == "PILLION"
        and row["helmet_status"].strip().upper() == "HELMET"
        and row["reviewer_decision"].strip().upper() == "CONFIRMED"
    }
    insufficient = {
        (row["video_id"], row["track_group"])
        for row in rows
        if row["visual_quality"].strip().upper() == "INSUFFICIENT_VISUAL_EVIDENCE"
    }
    return {
        "review_sequence_count": sequence_count,
        "independent_track_group_count": len(groups),
        "reviewed_track_group_count": len(reviewed),
        "confirmed_pillion_helmet_track_group_count": len(confirmed),
        "track_groups_with_insufficient_rider_evidence": len(insufficient),
        "counting_rule": (
            "A group is confirmed only when at least one row has role=PILLION, "
            "helmet_status=HELMET and reviewer_decision=CONFIRMED"
        ),
    }


def _box_text(box: Box) -> str:
    if box.label == "rider":
        return f"R{box.track_id} a{box.attributes.get('association_id', '?')}"
    elif box.label == "motorcycle":
        return f"M{box.track_id} id{box.attributes.get('motor_track_id', '?')}"
    elif box.label == "helmet":
        return f"H{box.track_id}"
    return f"NH{box.track_id}"


def _draw_boxes(image: Any, boxes: list[Box], width: int, height: int) -> list[str]:
    issues: list[str] = []
    used_labels: list[tuple[int, int, int, int]] = []
    for box in boxes:
        valid = (
            all(math.isfinite(v) for v in (box.xtl, box.ytl, box.xbr, box.ybr))
            and 0 <= box.xtl < box.xbr <= width
            and 0 <= box.ytl < box.ybr <= height
        )
        if not valid:
            issues.append(f"invalid_bbox:{box.label}:track={box.track_id}")
            continue
        color = COLORS[box.label]
        p1 = (round(box.xtl), round(box.ytl))
        p2 = (round(box.xbr), round(box.ybr))
        cv2.rectangle(image, p1, p2, color, 3)
        label = _box_text(box)
        text_size, baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        text_width, text_height = text_size
        label_x = min(max(0, p1[0]), max(0, width - text_width - 6))
        preferred_y = max(text_height + 5, p1[1] - 6)
        baseline_y = preferred_y
        for delta in (0, 20, 40, 60, -20, -40):
            candidate_y = min(
                height - baseline - 3,
                max(text_height + 5, preferred_y + delta),
            )
            candidate = (
                label_x,
                candidate_y - text_height - 5,
                label_x + text_width + 6,
                candidate_y + baseline + 3,
            )
            if not any(
                candidate[0] < used[2]
                and candidate[2] > used[0]
                and candidate[1] < used[3]
                and candidate[3] > used[1]
                for used in used_labels
            ):
                baseline_y = candidate_y
                used_labels.append(candidate)
                break
        cv2.rectangle(
            image,
            (label_x, baseline_y - text_height - 5),
            (label_x + text_width + 6, baseline_y + baseline + 3),
            (15, 15, 15),
            -1,
        )
        cv2.putText(
            image,
            label,
            (label_x + 3, baseline_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    return issues


def _open_video(video_path: Path) -> tuple[Any, dict[str, Any]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    info = {
        "frame_count": int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT))),
        "width": int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))),
        "height": int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
    }
    if not math.isfinite(info["fps"]) or info["fps"] <= 0:
        capture.release()
        raise RuntimeError(f"Video reports invalid FPS: {info['fps']}")
    return capture, info


def _extract_frame(capture: Any, frame_id: int) -> Any:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, image = capture.read()
    if not ok or image is None:
        raise RuntimeError(f"Cannot decode source frame index {frame_id}")
    return image


def _write_html(
    path: Path,
    video_reports: list[dict[str, Any]],
    review_rows: list[dict[str, str]],
) -> None:
    cards: list[str] = []
    for report in video_reports:
        sequences = []
        for item in report["sequences"]:
            figures = "".join(
                f'<figure><img loading="lazy" src="{html.escape(image["relative_path"])}">'
                f'<figcaption>frame {image["frame_id"]} ({image["offset_steps"]:+d} step), '
                f'{image["timestamp_seconds"]:.3f}s</figcaption></figure>'
                for image in item["images"]
            )
            sequences.append(
                f'<section><h3>{html.escape(item["sequence_id"])} — frame review '
                f'{item["review_frame_id"]}</h3><p><code>{html.escape(item["group"])}</code></p>'
                f'<div class="gallery">{figures}</div></section>'
            )
        cards.append(
            f'<article><h2>{html.escape(report["video_id"])}</h2>'
            f'<p>Video: {report["video"]["width"]}×{report["video"]["height"]}, '
            f'{report["video"]["fps"]:.3f} FPS, {report["video"]["frame_count"]} frames. '
            f'CVAT mapping: <strong>{html.escape(report["mapping_status"])}</strong>. '
            f'XML không khai báo FPS: {report["xml_fps"] is None}.</p>'
            + "".join(sequences)
            + "</article>"
        )
    table_rows = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(row[field])}</td>" for field in REVIEW_FIELDS)
        + "</tr>"
        for row in review_rows
    )
    headers = "".join(f"<th>{html.escape(field)}</th>" for field in REVIEW_FIELDS)
    document = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RideSafe pilot visual review</title><style>
body{{font-family:system-ui,sans-serif;margin:24px;background:#f5f7fb;color:#172033}}article,section{{background:white;padding:18px;margin:18px 0;border-radius:10px}}.gallery{{display:flex;gap:12px;overflow-x:auto}}figure{{margin:0;min-width:300px}}img{{max-width:480px;width:100%;height:auto}}table{{border-collapse:collapse;background:white;font-size:12px}}th,td{{border:1px solid #ccd3df;padding:6px;vertical-align:top}}th{{background:#e8edf5;position:sticky;top:0}}code{{overflow-wrap:anywhere}}.warning{{padding:14px;background:#fff1c7;border-left:5px solid #d28b00}}
</style></head><body><h1>RideSafe-400 — pilot visual review</h1>
<p class="warning"><strong>Không suy diễn vai trò theo vị trí bbox.</strong> Helmet không có liên kết trực tiếp tới rider; mọi hàng bắt đầu ở DRIVER/PILLION = UNKNOWN. Ghi quyết định vào CSV sau khi xem hình/video.</p>
{''.join(cards)}<h2>Bảng duyệt thủ công</h2><div style="overflow:auto"><table><thead><tr>{headers}</tr></thead><tbody>{table_rows}</tbody></table></div></body></html>"""
    path.write_text(document, encoding="utf-8")


def run_review(
    video_dir: Path,
    xml_dir: Path,
    plan_rows: list[dict[str, str]],
    output_dir: Path,
    context_steps: int,
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    for video_id in dict.fromkeys(row["video_id"] for row in plan_rows):
        rows = [row for row in plan_rows if row["video_id"] == video_id]
        video_path = video_dir / f"{video_id}.mp4"
        xml_path = xml_dir / f"{video_id}.xml"
        if not video_path.is_file() or not xml_path.is_file():
            raise FileNotFoundError(f"Missing local MP4/XML pair for {video_id}")

        initial_meta, _, initial_diag = parse_cvat_xml(xml_path, set())
        mapping_status = verify_cvat_mapping(initial_meta, initial_diag)
        if mapping_status != "VERIFIED_DIRECT_SOURCE_FRAME_INDEX":
            raise RuntimeError(f"Unsafe CVAT frame mapping for {video_id}: {mapping_status}")
        assert initial_meta.step is not None
        central_frames = {int(row["review_frame_id"]) for row in rows}
        wanted_frames = {
            central + offset * initial_meta.step
            for central in central_frames
            for offset in range(-context_steps, context_steps + 1)
            if initial_meta.start_frame
            <= central + offset * initial_meta.step
            <= initial_meta.stop_frame
        }
        metadata, boxes, diagnostics = parse_cvat_xml(xml_path, wanted_frames)
        if verify_cvat_mapping(metadata, diagnostics) != mapping_status:
            raise RuntimeError("CVAT mapping changed between parsing passes")

        capture, video_info = _open_video(video_path)
        try:
            if (video_info["width"], video_info["height"]) != (
                metadata.width,
                metadata.height,
            ):
                raise RuntimeError(
                    f"Resolution mismatch for {video_id}: video "
                    f"{video_info['width']}x{video_info['height']} vs XML "
                    f"{metadata.width}x{metadata.height}"
                )
            if video_info["frame_count"] <= max(wanted_frames):
                raise RuntimeError(
                    f"Video has {video_info['frame_count']} frames but frame "
                    f"{max(wanted_frames)} is required"
                )
            video_output = output_dir / video_id
            video_output.mkdir(parents=True, exist_ok=True)
            cached_images: dict[int, str] = {}
            frame_issues: dict[int, list[str]] = {}
            sequences: list[dict[str, Any]] = []
            for row in rows:
                central = int(row["review_frame_id"])
                images: list[dict[str, Any]] = []
                for offset in range(-context_steps, context_steps + 1):
                    frame_id = central + offset * metadata.step
                    if frame_id not in wanted_frames:
                        continue
                    if frame_id not in cached_images:
                        image = _extract_frame(capture, frame_id)
                        issues = _draw_boxes(
                            image, boxes.get(frame_id, []), metadata.width, metadata.height
                        )
                        filename = f"{video_id}_f{frame_id:06d}.jpg"
                        target = video_output / filename
                        if not cv2.imwrite(str(target), image):
                            raise RuntimeError(f"Cannot write image: {target}")
                        cached_images[frame_id] = f"{video_id}/{filename}"
                        frame_issues[frame_id] = issues
                    images.append(
                        {
                            "frame_id": frame_id,
                            "offset_steps": offset,
                            "timestamp_seconds": frame_id / video_info["fps"],
                            "relative_path": cached_images[frame_id],
                            "issues": frame_issues[frame_id],
                        }
                    )
                sequences.append(
                    {
                        "sequence_id": row["sequence_id"],
                        "review_frame_id": central,
                        "group": row["candidate_track_group"],
                        "images": images,
                    }
                )
        finally:
            capture.release()

        reports.append(
            {
                "video_id": video_id,
                "video_path": str(video_path.resolve()),
                "xml_path": str(xml_path.resolve()),
                "video": video_info,
                "xml": asdict(metadata),
                "xml_fps": metadata.fps,
                "mapping_status": mapping_status,
                "frame_mapping_rule": "CVAT frame is used directly as zero-based source video frame",
                "sequences": sequences,
            }
        )
    return reports


def run_detailed_review(
    video_dir: Path,
    xml_dir: Path,
    plan_rows: list[dict[str, str]],
    output_dir: Path,
    context_steps: int,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, int], str]]:
    """Render full, group and head views without resizing source pixels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    reports: list[dict[str, Any]] = []
    rider_observations: dict[tuple[str, str, int], list[str]] = {}

    for video_id in dict.fromkeys(row["video_id"] for row in plan_rows):
        video_rows = [row for row in plan_rows if row["video_id"] == video_id]
        video_path = video_dir / f"{video_id}.mp4"
        xml_path = xml_dir / f"{video_id}.xml"
        if not video_path.is_file() or not xml_path.is_file():
            raise FileNotFoundError(f"Missing local MP4/XML pair for {video_id}")

        initial_meta, _, initial_diag = parse_cvat_xml(xml_path, set())
        mapping_status = verify_cvat_mapping(initial_meta, initial_diag)
        if mapping_status != "VERIFIED_DIRECT_SOURCE_FRAME_INDEX":
            raise RuntimeError(f"Unsafe CVAT frame mapping for {video_id}: {mapping_status}")
        assert initial_meta.step is not None
        central_frames = {int(row["review_frame_id"]) for row in video_rows}
        wanted_frames = {
            central + offset * initial_meta.step
            for central in central_frames
            for offset in range(-context_steps, context_steps + 1)
            if initial_meta.start_frame
            <= central + offset * initial_meta.step
            <= initial_meta.stop_frame
        }
        metadata, boxes, diagnostics = parse_cvat_xml(xml_path, wanted_frames)
        if verify_cvat_mapping(metadata, diagnostics) != mapping_status:
            raise RuntimeError("CVAT mapping changed between parsing passes")

        capture, video_info = _open_video(video_path)
        try:
            if (video_info["width"], video_info["height"]) != (
                metadata.width,
                metadata.height,
            ):
                raise RuntimeError(
                    f"Resolution mismatch for {video_id}: video "
                    f"{video_info['width']}x{video_info['height']} vs XML "
                    f"{metadata.width}x{metadata.height}"
                )
            if video_info["frame_count"] <= max(wanted_frames):
                raise RuntimeError(
                    f"Video has {video_info['frame_count']} frames but frame "
                    f"{max(wanted_frames)} is required"
                )

            groups: list[dict[str, Any]] = []
            grouped_rows = [
                (key, rows)
                for key, rows in _group_plan_rows(video_rows)
                if key[0] == video_id
            ]
            for (_, group), group_rows in grouped_rows:
                group_slug = _safe_slug(group)
                group_output = output_dir / video_id / group_slug
                cached: dict[int, dict[str, Any]] = {}
                sequence_reports: list[dict[str, Any]] = []

                for plan in group_rows:
                    central = int(plan["review_frame_id"])
                    sequence_images: list[dict[str, Any]] = []
                    for offset in range(-context_steps, context_steps + 1):
                        frame_id = central + offset * metadata.step
                        if frame_id not in wanted_frames:
                            continue
                        if frame_id not in cached:
                            source = _extract_frame(capture, frame_id)
                            frame_boxes = boxes.get(frame_id, [])
                            base, related, group_bounds = _relevant_boxes(
                                frame_boxes, plan, metadata.width, metadata.height
                            )
                            annotated = source.copy()
                            issues = _draw_boxes(
                                annotated, related, metadata.width, metadata.height
                            )

                            stem = f"f{frame_id:06d}"
                            full_clean = group_output / f"{stem}_full_clean.jpg"
                            full_boxed = group_output / f"{stem}_full_boxed.jpg"
                            _save_jpeg(full_clean, source)
                            _save_jpeg(full_boxed, annotated)

                            image_record: dict[str, Any] = {
                                "frame_id": frame_id,
                                "timestamp_seconds": frame_id / video_info["fps"],
                                "full_clean": str(full_clean.relative_to(output_dir)).replace("\\", "/"),
                                "full_boxed": str(full_boxed.relative_to(output_dir)).replace("\\", "/"),
                                "full_dimensions": [metadata.width, metadata.height],
                                "group_clean": None,
                                "group_boxed": None,
                                "group_dimensions": None,
                                "heads_clean": None,
                                "heads_boxed": None,
                                "heads_dimensions": None,
                                "issues": issues,
                                "rider_evidence": {},
                            }

                            if group_bounds is None:
                                image_record["issues"].append("GROUP_BOXES_MISSING")
                            else:
                                group_clean_image = _crop(source, group_bounds)
                                group_boxed_image = _crop(annotated, group_bounds)
                                group_clean = group_output / f"{stem}_group_clean.jpg"
                                group_boxed = group_output / f"{stem}_group_boxed.jpg"
                                _save_jpeg(group_clean, group_clean_image)
                                _save_jpeg(group_boxed, group_boxed_image)
                                image_record["group_clean"] = str(
                                    group_clean.relative_to(output_dir)
                                ).replace("\\", "/")
                                image_record["group_boxed"] = str(
                                    group_boxed.relative_to(output_dir)
                                ).replace("\\", "/")
                                image_record["group_dimensions"] = [
                                    group_bounds[2] - group_bounds[0],
                                    group_bounds[3] - group_bounds[1],
                                ]

                            head_bounds = _head_bounds(related, metadata.width, metadata.height)
                            if head_bounds is None:
                                image_record["issues"].append("HEAD_REGION_MISSING")
                            else:
                                heads_clean_image = _crop(source, head_bounds)
                                heads_boxed_image = _crop(annotated, head_bounds)
                                heads_clean = group_output / f"{stem}_heads_clean.jpg"
                                heads_boxed = group_output / f"{stem}_heads_boxed.jpg"
                                _save_jpeg(heads_clean, heads_clean_image)
                                _save_jpeg(heads_boxed, heads_boxed_image)
                                image_record["heads_clean"] = str(
                                    heads_clean.relative_to(output_dir)
                                ).replace("\\", "/")
                                image_record["heads_boxed"] = str(
                                    heads_boxed.relative_to(output_dir)
                                ).replace("\\", "/")
                                image_record["heads_dimensions"] = [
                                    head_bounds[2] - head_bounds[0],
                                    head_bounds[3] - head_bounds[1],
                                ]

                            rider_ids = _split_ids(plan["rider_track_ids"])
                            for rider_id in sorted(rider_ids):
                                rider_box = next(
                                    (
                                        box
                                        for box in base
                                        if box.label == "rider" and box.track_id == rider_id
                                    ),
                                    None,
                                )
                                status, reasons = _rider_visual_status(rider_box)
                                image_record["rider_evidence"][str(rider_id)] = {
                                    "status": status,
                                    "reasons": reasons,
                                }
                                rider_observations.setdefault(
                                    (video_id, group, rider_id), []
                                ).append(status)
                            cached[frame_id] = image_record

                        item = dict(cached[frame_id])
                        item["offset_steps"] = offset
                        sequence_images.append(item)
                    sequence_reports.append(
                        {
                            "sequence_id": plan["sequence_id"],
                            "review_frame_id": central,
                            "sequence_frame_ids": plan["sequence_frame_ids"],
                            "images": sequence_images,
                        }
                    )
                groups.append(
                    {
                        "track_group": group,
                        "motorcycle_track_id": group_rows[0]["motorcycle_track_id"],
                        "motor_track_id": group_rows[0]["motor_track_id"],
                        "rider_track_ids": sorted(
                            {
                                rider_id
                                for row in group_rows
                                for rider_id in _split_ids(row["rider_track_ids"])
                            }
                        ),
                        "sequence_count": len(group_rows),
                        "sequences": sequence_reports,
                    }
                )
        finally:
            capture.release()

        reports.append(
            {
                "video_id": video_id,
                "video_path": str(video_path.resolve()),
                "xml_path": str(xml_path.resolve()),
                "video": video_info,
                "xml": asdict(metadata),
                "mapping_status": mapping_status,
                "frame_mapping_rule": "CVAT frame is used directly as zero-based source video frame",
                "independent_track_group_count": len(groups),
                "sequence_count": sum(item["sequence_count"] for item in groups),
                "groups": groups,
            }
        )

    rider_quality = {
        key: (
            "REVIEW_REQUIRED"
            if any(value == "REVIEW_REQUIRED" for value in observations)
            else "INSUFFICIENT_VISUAL_EVIDENCE"
        )
        for key, observations in rider_observations.items()
    }
    return reports, rider_quality


def _image_pair_html(
    title: str,
    clean: str | None,
    boxed: str | None,
    dimensions: list[int] | None,
) -> str:
    if not clean or not boxed or not dimensions:
        return f'<div class="view missing"><h5>{html.escape(title)}</h5><p>Không có crop hợp lệ.</p></div>'
    dimension_text = f"{dimensions[0]}×{dimensions[1]} px — không resize"
    return (
        f'<div class="view"><h5>{html.escape(title)} <small>{dimension_text}</small></h5>'
        '<div class="pair">'
        f'<figure><a href="{html.escape(clean)}" target="_blank"><img loading="lazy" src="{html.escape(clean)}"></a><figcaption>Ảnh sạch</figcaption></figure>'
        f'<figure><a href="{html.escape(boxed)}" target="_blank"><img loading="lazy" src="{html.escape(boxed)}"></a><figcaption>Có bbox/ID</figcaption></figure>'
        "</div></div>"
    )


def _write_detailed_html(
    path: Path,
    reports: list[dict[str, Any]],
    review_rows: list[dict[str, str]],
    summary: dict[str, Any],
) -> None:
    navigation: list[str] = []
    group_sections: list[str] = []
    for report in reports:
        for group_index, group in enumerate(report["groups"], start=1):
            anchor = _safe_slug(group["track_group"])
            navigation.append(
                f'<li><a href="#{anchor}">{html.escape(report["video_id"])} — group {group_index}</a> '
                f'({group["sequence_count"]} chuỗi)</li>'
            )
            sequence_sections: list[str] = []
            for sequence in group["sequences"]:
                frame_cards: list[str] = []
                for image in sequence["images"]:
                    evidence = ", ".join(
                        f'rider {rider}: {value["status"]}'
                        + (f' ({";".join(value["reasons"])})' if value["reasons"] else "")
                        for rider, value in image["rider_evidence"].items()
                    )
                    issues = ", ".join(image["issues"]) or "none"
                    frame_cards.append(
                        f'<article class="frame"><h4>Frame {image["frame_id"]} — '
                        f'{image["offset_steps"]:+d} step — {image["timestamp_seconds"]:.3f}s</h4>'
                        f'<p><strong>Visual evidence:</strong> {html.escape(evidence)}; '
                        f'<strong>issues:</strong> {html.escape(issues)}</p>'
                        + _image_pair_html(
                            "Toàn cảnh gốc",
                            image["full_clean"],
                            image["full_boxed"],
                            image["full_dimensions"],
                        )
                        + _image_pair_html(
                            "Crop motorcycle + toàn bộ rider liên kết",
                            image["group_clean"],
                            image["group_boxed"],
                            image["group_dimensions"],
                        )
                        + _image_pair_html(
                            "Crop vùng đầu + helmet/no_helmet lân cận",
                            image["heads_clean"],
                            image["heads_boxed"],
                            image["heads_dimensions"],
                        )
                        + "</article>"
                    )
                sequence_sections.append(
                    f'<details open><summary>{html.escape(sequence["sequence_id"])} — '
                    f'frame chính {sequence["review_frame_id"]}; chuỗi XML '
                    f'{html.escape(sequence["sequence_frame_ids"])}</summary>'
                    + "".join(frame_cards)
                    + "</details>"
                )
            group_sections.append(
                f'<section class="group" id="{anchor}"><h2>{html.escape(report["video_id"])}</h2>'
                f'<h3>{html.escape(group["track_group"])}</h3>'
                f'<p>Motorcycle track {group["motorcycle_track_id"]}; motor_track_id '
                f'{group["motor_track_id"]}; rider tracks {html.escape(str(group["rider_track_ids"]))}; '
                f'{group["sequence_count"]} chuỗi. Đây là <strong>một</strong> track group độc lập.</p>'
                + "".join(sequence_sections)
                + "</section>"
            )

    review_header = "".join(f"<th>{html.escape(field)}</th>" for field in GROUP_REVIEW_FIELDS)
    review_body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(row[field])}</td>" for field in GROUP_REVIEW_FIELDS)
        + "</tr>"
        for row in review_rows
    )
    document = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RideSafe detailed pilot review</title><style>
:root{{--bg:#eef2f7;--card:#fff;--ink:#172033;--muted:#536176;--accent:#1859a9}}*{{box-sizing:border-box}}body{{font-family:system-ui,sans-serif;margin:0;background:var(--bg);color:var(--ink)}}header,main{{max-width:1800px;margin:auto;padding:22px}}header{{background:#11233d;color:#fff;max-width:none}}nav,.group,.frame,details{{background:var(--card);border-radius:10px;padding:16px;margin:16px 0}}nav ul{{columns:2}}a{{color:var(--accent)}}summary{{font-weight:700;cursor:pointer;font-size:1.05rem}}.frame{{border:1px solid #ccd5e2}}.view{{border-top:1px solid #dce2ea;padding-top:10px;margin-top:16px}}.pair{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;align-items:start}}figure{{margin:0;background:#101820;padding:8px;border-radius:7px}}img{{display:block;max-width:100%;height:auto;margin:auto}}figcaption{{color:#fff;padding-top:6px}}small{{font-weight:400;color:var(--muted)}}.warning{{background:#fff1c7;color:#432e00;border-left:6px solid #d28b00;padding:14px}}.stats{{display:flex;gap:12px;flex-wrap:wrap}}.stat{{background:#e8f0fb;padding:10px 14px;border-radius:8px}}table{{border-collapse:collapse;background:#fff;font-size:12px}}th,td{{border:1px solid #cbd3df;padding:6px;vertical-align:top}}th{{background:#dfe8f4;position:sticky;top:0}}@media(max-width:900px){{.pair{{grid-template-columns:1fr}}nav ul{{columns:1}}}}
</style></head><body><header><h1>RideSafe-400 — detailed pilot visual review</h1><p>Ảnh được decode và crop trực tiếp từ MP4 gốc; không AI upscaling, không suy luận vai trò tự động.</p></header><main>
<p class="warning"><strong>Quy tắc:</strong> 16 chuỗi review được gom thành 11 track group. Chỉ track group được đếm như ứng viên độc lập. Helmet/no_helmet không có association trực tiếp tới rider.</p>
<p><strong>Ký hiệu bbox:</strong> <code>M&lt;track&gt; id&lt;motor_track_id&gt;</code>, <code>R&lt;track&gt; a&lt;association_id&gt;</code>, <code>H&lt;track&gt;</code> (helmet), <code>NH&lt;track&gt;</code> (no_helmet). Nhấn vào ảnh để mở đúng kích thước pixel.</p>
<div class="stats"><div class="stat">Chuỗi: <strong>{summary['review_sequence_count']}</strong></div><div class="stat">Track group độc lập: <strong>{summary['independent_track_group_count']}</strong></div><div class="stat">Đã có quyết định: <strong>{summary['reviewed_track_group_count']}</strong></div><div class="stat">User-confirmed pillion_helmet: <strong>{summary['confirmed_pillion_helmet_track_group_count']}</strong></div></div>
<nav><h2>Đi tới track group</h2><ul>{''.join(navigation)}</ul></nav>
{''.join(group_sections)}
<section><h2>Bảng review theo track group/rider</h2><p>Chỉnh file CSV, không chỉnh trực tiếp bảng HTML. Giá trị khuyến nghị: role = DRIVER/PILLION/UNKNOWN; helmet_status = HELMET/NO_HELMET/UNKNOWN; visual_quality = CLEAR/PARTIAL/INSUFFICIENT_VISUAL_EVIDENCE; reviewer_decision = CONFIRMED/NEEDS_REVIEW/REJECTED. Chỉ hàng có role=PILLION, helmet_status=HELMET, reviewer_decision=CONFIRMED mới được tổng hợp.</p><div style="overflow:auto"><table><thead><tr>{review_header}</tr></thead><tbody>{review_body}</tbody></table></div></section>
</main></body></html>"""
    path.write_text(document, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build RideSafe pilot visual review")
    parser.add_argument(
        "--plan", type=Path, default=Path("reports/ridesafe_pilot_selection.csv")
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=Path("reports/ridesafe_pillion_candidates.csv"),
    )
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--xml-dir", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/ridesafe_pilot_review_detailed"),
    )
    parser.add_argument("--context-steps", type=int, default=3)
    parser.add_argument(
        "--template-only",
        type=Path,
        help="Write the manual-review CSV without requiring local videos",
    )
    parser.add_argument(
        "--summarize-csv",
        type=Path,
        help="Only summarize a completed group-review CSV; do not decode videos",
    )
    parser.add_argument(
        "--legacy-layout",
        action="store_true",
        help="Generate the original full-frame-only layout",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan_rows = _load_csv(args.plan)
    candidate_rows = _load_csv(args.candidates)
    validate_plan(plan_rows, candidate_rows)
    if args.summarize_csv:
        summary = summarize_group_review(
            _load_csv(args.summarize_csv), sequence_count=len(plan_rows)
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    review_rows = build_review_rows(plan_rows)
    if args.template_only:
        write_review_csv(args.template_only, review_rows)
        print(f"review_template={args.template_only} rows={len(review_rows)}")
        return 0
    if args.video_dir is None or args.xml_dir is None:
        raise SystemExit("--video-dir and --xml-dir are required unless --template-only is used")
    if args.context_steps < 0:
        raise SystemExit("--context-steps must be non-negative")
    if args.legacy_layout:
        reports = run_review(
            args.video_dir, args.xml_dir, plan_rows, args.output_dir, args.context_steps
        )
        write_review_csv(args.output_dir / "manual_review.csv", review_rows)
        (args.output_dir / "review_metadata.json").write_text(
            json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        _write_html(args.output_dir / "index.html", reports, review_rows)
        print(
            f"videos={len(reports)} sequences={len(plan_rows)} layout=legacy "
            f"html={args.output_dir / 'index.html'}"
        )
        return 0

    reports, rider_quality = run_detailed_review(
        args.video_dir, args.xml_dir, plan_rows, args.output_dir, args.context_steps
    )
    group_review_rows = merge_group_review_csv(
        args.output_dir / "manual_group_review.csv",
        build_group_review_rows(plan_rows, rider_quality),
    )
    summary = summarize_group_review(group_review_rows, sequence_count=len(plan_rows))
    (args.output_dir / "review_metadata.json").write_text(
        json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output_dir / "review_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_detailed_html(
        args.output_dir / "index.html", reports, group_review_rows, summary
    )
    print(
        f"videos={len(reports)} sequences={len(plan_rows)} "
        f"independent_groups={summary['independent_track_group_count']} "
        f"confirmed_pillion_helmet_groups={summary['confirmed_pillion_helmet_track_group_count']} "
        f"html={args.output_dir / 'index.html'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Compare two CVAT exports and run a bounded, read-only pre-label pilot.

Only local dependencies/checkpoints are used.  The script never writes into
the source archives and never turns proposals into project ground truth.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data_prep.audit_helmet_cvat_pilot import (
    COLORS,
    EXPECTED_CLASSES,
    YoloBox,
    box_iou,
    overlap_issues,
    parse_data_yaml,
    parse_yolo_label,
)


VERSION_RE = re.compile(r"(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
AI_FIELDS = (
    "prediction_id",
    "image_filename",
    "predicted_class",
    "confidence",
    "confidence_type",
    "bbox_xyxy",
    "bbox_xmin",
    "bbox_ymin",
    "bbox_xmax",
    "bbox_ymax",
    "model_name",
    "model_version",
    "source_checkpoint",
    "review_status",
    "overlap_with_manual",
    "max_manual_iou",
    "overlap_manual_class",
    "overlap_manual_line",
    "reason",
)
HEAD_ROI_FIELDS = (
    "roi_id",
    "parent_prediction_id",
    "image_filename",
    "suggested_class",
    "bbox_xmin",
    "bbox_ymin",
    "bbox_xmax",
    "bbox_ymax",
    "generation_method",
    "review_status",
    "reason",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_version(path: Path) -> datetime:
    match = VERSION_RE.search(path.name)
    if not match:
        raise ValueError(f"CVAT ZIP filename has no supported timestamp: {path.name}")
    return datetime.strptime(match.group(1), "%Y_%m_%d_%H_%M_%S")


def discover_cvat_versions(root: Path) -> tuple[Path, Path]:
    archives: list[tuple[datetime, Path]] = []
    for path in root.rglob("*.zip"):
        try:
            version = archive_version(path)
        except ValueError:
            continue
        archives.append((version, path))
    archives.sort()
    if len(archives) != 2:
        raise ValueError(f"Expected exactly two timestamped CVAT ZIPs below {root}, found {len(archives)}")
    return archives[0][1], archives[1][1]


def load_cvat_export(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        members = archive.namelist()
        yaml_members = [name for name in members if PurePosixPath(name).name == "data.yaml"]
        if len(yaml_members) != 1:
            raise ValueError(f"{path.name}: expected one data.yaml, found {len(yaml_members)}")
        yaml_document, classes = parse_data_yaml(archive.read(yaml_members[0]))
        train_member = str(yaml_document.get("train", ""))
        train_entries = (
            [line.strip() for line in archive.read(train_member).decode("utf-8-sig").splitlines() if line.strip()]
            if train_member in members
            else []
        )
        labels: dict[str, dict[str, Any]] = {}
        all_issues: list[dict[str, Any]] = []
        for member in sorted(name for name in members if "/labels/" in f"/{name}" and name.lower().endswith(".txt")):
            stem = PurePosixPath(member).stem
            raw_text = archive.read(member).decode("utf-8-sig")
            boxes, issues = parse_yolo_label(raw_text, label_member=member, classes=classes)
            issues.extend(overlap_issues(boxes))
            labels[stem] = {"member": member, "raw_text": raw_text, "boxes": boxes, "issues": issues}
            all_issues.extend(issues)
    return {
        "path": path,
        "sha256": sha256_file(path),
        "version": archive_version(path).isoformat(),
        "classes": classes,
        "train_member": train_member,
        "train_entries": train_entries,
        "labels": labels,
        "issues": all_issues,
        "members": members,
    }


def _box_key(box: YoloBox) -> tuple[int, float, float, float, float]:
    return (box.class_id, box.x_center, box.y_center, box.width, box.height)


def _geometry_key(box: YoloBox) -> tuple[float, float, float, float]:
    return (box.x_center, box.y_center, box.width, box.height)


def compare_label_sets(old: dict[str, Any], new: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    all_stems = sorted(set(old["labels"]) | set(new["labels"]))
    for stem in all_stems:
        old_record = old["labels"].get(stem)
        new_record = new["labels"].get(stem)
        old_boxes: list[YoloBox] = old_record["boxes"] if old_record else []
        new_boxes: list[YoloBox] = new_record["boxes"] if new_record else []
        old_counter = Counter(_box_key(box) for box in old_boxes)
        new_counter = Counter(_box_key(box) for box in new_boxes)
        old_geometry: dict[tuple[float, float, float, float], list[YoloBox]] = defaultdict(list)
        new_geometry: dict[tuple[float, float, float, float], list[YoloBox]] = defaultdict(list)
        for box in old_boxes:
            old_geometry[_geometry_key(box)].append(box)
        for box in new_boxes:
            new_geometry[_geometry_key(box)].append(box)

        class_changes = 0
        consumed_old: Counter[tuple[int, float, float, float, float]] = Counter()
        consumed_new: Counter[tuple[int, float, float, float, float]] = Counter()
        for geometry in sorted(set(old_geometry) & set(new_geometry)):
            old_classes = Counter(box.class_id for box in old_geometry[geometry])
            new_classes = Counter(box.class_id for box in new_geometry[geometry])
            if old_classes == new_classes:
                continue
            removed_classes = list((old_classes - new_classes).elements())
            added_classes = list((new_classes - old_classes).elements())
            for old_class, new_class in zip(removed_classes, added_classes):
                class_changes += 1
                old_key = (old_class, *geometry)
                new_key = (new_class, *geometry)
                consumed_old[old_key] += 1
                consumed_new[new_key] += 1
                events.append({
                    "image_name": f"{stem}.jpg",
                    "change_type": "CLASS_CHANGED",
                    "old_class_id": old_class,
                    "new_class_id": new_class,
                    "x_center": geometry[0],
                    "y_center": geometry[1],
                    "width": geometry[2],
                    "height": geometry[3],
                    "review_status": "REVIEW_REQUIRED",
                })

        removed = old_counter - new_counter - consumed_old
        added = new_counter - old_counter - consumed_new
        for key, count in sorted(removed.items()):
            for _ in range(count):
                events.append({
                    "image_name": f"{stem}.jpg", "change_type": "REMOVED_BBOX",
                    "old_class_id": key[0], "new_class_id": "", "x_center": key[1],
                    "y_center": key[2], "width": key[3], "height": key[4],
                    "review_status": "REVIEW_REQUIRED",
                })
        for key, count in sorted(added.items()):
            for _ in range(count):
                events.append({
                    "image_name": f"{stem}.jpg", "change_type": "ADDED_BBOX",
                    "old_class_id": "", "new_class_id": key[0], "x_center": key[1],
                    "y_center": key[2], "width": key[3], "height": key[4],
                    "review_status": "REVIEW_REQUIRED",
                })
        order_changed = (
            old_record is not None and new_record is not None
            and old_counter == new_counter
            and [_box_key(box) for box in old_boxes] != [_box_key(box) for box in new_boxes]
        )
        if old_record is None:
            status = "NEW_LABEL_FILE"
        elif new_record is None:
            status = "LABEL_FILE_REMOVED"
        elif class_changes or added or removed:
            status = "CONTENT_CHANGED"
        elif order_changed:
            status = "REORDER_ONLY"
        else:
            status = "UNCHANGED"
        summaries.append({
            "image_name": f"{stem}.jpg",
            "old_bbox_count": len(old_boxes),
            "new_bbox_count": len(new_boxes),
            "added_bbox_count": sum(added.values()),
            "removed_bbox_count": sum(removed.values()),
            "class_changed_count": class_changes,
            "order_changed": "YES" if order_changed else "NO",
            "change_status": status,
            "review_status": "REVIEW_REQUIRED" if status not in {"UNCHANGED", "REORDER_ONLY"} else "NOT_APPLICABLE",
        })
    return summaries, events


def pixel_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def head_roi_from_person(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    xmin, ymin, xmax, ymax = box
    width = xmax - xmin
    height = ymax - ymin
    return (
        round(xmin + 0.18 * width),
        ymin,
        round(xmax - 0.18 * width),
        round(ymin + 0.30 * height),
    )


def _manual_pixel_boxes(boxes: list[YoloBox], width: int, height: int) -> list[tuple[YoloBox, tuple[int, int, int, int]]]:
    return [
        (
            box,
            (
                round(box.xmin * width), round(box.ymin * height),
                round(box.xmax * width), round(box.ymax * height),
            ),
        )
        for box in boxes
    ]


def _draw_label(image: np.ndarray, box: tuple[int, int, int, int], text: str, color: tuple[int, int, int], thickness: int = 3) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    top = max(0, y1 - text_height - 8)
    cv2.rectangle(image, (x1, top), (x1 + text_width + 8, y1), color, -1)
    cv2.putText(image, text, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


def _banner(image: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
    result = image.copy()
    cv2.rectangle(result, (0, 0), (result.shape[1], 42), color, -1)
    cv2.putText(result, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 2, cv2.LINE_AA)
    return result


def _write_csv(path: Path, fields: tuple[str, ...] | list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _selection_by_image(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        frame_ids = row["selected_frame_ids"].split(";")
        source_boxes = row["source_motorcycle_bboxes"].split(";")
        for frame_text, source_box in zip(frame_ids, source_boxes):
            image_name = f"{row['clip_id']}__f{int(frame_text):03d}.jpg"
            result[image_name] = {**row, "frame_id": frame_text, "source_motorcycle_bbox": source_box}
    return result


def _source_images(archive: zipfile.ZipFile) -> dict[str, str]:
    result: dict[str, str] = {}
    for member in archive.namelist():
        path = PurePosixPath(member)
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            result[path.name] = member
    return result


def run_hog_person_detector(image: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    boxes, weights = hog.detectMultiScale(image, 0.0, (8, 8), (8, 8), 1.05, 2.0, False)
    results = []
    for (x, y, width, height), weight in zip(boxes, weights):
        if float(weight) < 0.5:
            continue
        results.append(((int(x), int(y), int(x + width), int(y + height)), float(weight)))
    return results


def _manual_overlay(image: np.ndarray, boxes: list[YoloBox]) -> np.ndarray:
    result = image.copy()
    height, width = result.shape[:2]
    for box, pixel_box in _manual_pixel_boxes(boxes, width, height):
        hex_color = COLORS.get(box.class_id, "#ffffff").lstrip("#")
        rgb = tuple(int(hex_color[index:index + 2], 16) for index in (0, 2, 4))
        bgr = (rgb[2], rgb[1], rgb[0])
        _draw_label(result, pixel_box, f"M L{box.line_number} {box.class_id}:{box.class_name}", bgr)
    label = f"MANUAL CVAT: {len(boxes)} bbox" if boxes else "NO MANUAL LABEL FILE - NOT A NEGATIVE SAMPLE"
    return _banner(result, label, (80, 200, 255) if boxes else (80, 80, 255))


def _ai_overlay(
    image: np.ndarray,
    person_rows: list[dict[str, Any]],
    roi_rows: list[dict[str, Any]],
    metadata_box: tuple[int, int, int, int] | None,
) -> np.ndarray:
    result = image.copy()
    if metadata_box:
        _draw_label(result, metadata_box, "META motorcycle/group reference (not AI)", (255, 200, 0), 2)
    for row in person_rows:
        box = tuple(int(row[key]) for key in ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"))
        _draw_label(result, box, f"AI person score={float(row['confidence']):.2f} PENDING", (80, 220, 80), 3)
    for row in roi_rows:
        box = tuple(int(row[key]) for key in ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"))
        _draw_label(result, box, "heuristic head ROI UNKNOWN", (0, 210, 255), 2)
    return _banner(result, f"AI HELPER ONLY: person={len(person_rows)} | head ROI={len(roi_rows)}", (80, 220, 80))


def _comparison(manual: np.ndarray, ai: np.ndarray) -> np.ndarray:
    target_width = 960
    scale = target_width / manual.shape[1]
    size = (target_width, round(manual.shape[0] * scale))
    return np.hstack((cv2.resize(manual, size), cv2.resize(ai, size)))


def _html_report(path: Path, records: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    cards: list[str] = []
    for record in records:
        name = html.escape(record["image_filename"])
        cards.append(f"""
<article class="card"><h2>{name}</h2>
<p>manual={record['manual_bbox_count']} · AI person={record['ai_person_count']} · head ROI={record['head_roi_count']} · status=REVIEW_REQUIRED</p>
<div class="grid"><figure><a href="images/original/{name}"><img src="images/original/{name}" loading="lazy"></a><figcaption>Ảnh gốc</figcaption></figure>
<figure><a href="images/manual/{name}"><img src="images/manual/{name}" loading="lazy"></a><figcaption>Annotation thủ công — bảo toàn</figcaption></figure>
<figure><a href="images/ai/{name}"><img src="images/ai/{name}" loading="lazy"></a><figcaption>AI person + ROI heuristic — PENDING</figcaption></figure></div>
<p><a href="images/comparison/{name}">Mở ảnh so sánh manual / AI</a></p></article>""")
    path.write_text(f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HELMET AI pre-label pilot</title><style>body{{font:15px/1.5 system-ui;background:#10151f;color:#eef2f7;margin:0}}main{{max-width:1500px;margin:auto;padding:24px}}.card,.summary{{background:#192331;border:1px solid #34465c;border-radius:12px;padding:18px;margin:16px 0}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}figure{{margin:0}}img{{width:100%;border-radius:8px}}figcaption{{text-align:center;color:#bcc7d5}}a{{color:#82d9ff}}.warn{{color:#ffd166}}@media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}</style></head>
<body><main><h1>HELMET Dataset — AI-assisted annotation pilot</h1><section class="summary">
<p><b>Trạng thái:</b> FROZEN / NO-GO FOR TRAINING. Mọi proposal đều PENDING.</p>
<p>ZIP mới: {summary['new_labeled_images']} ảnh có label, {summary['new_boxes']} bbox; {summary['unlabelled_images']} ảnh chưa gán.</p>
<p>AI helper: OpenCV HOG person detector, CPU. Person proposals={summary['ai_person_predictions']}; head ROI heuristic={summary['head_roi_suggestions']}.</p>
<p class="warn">Không có YOLO/COCO checkpoint, head detector hoặc helmet/no-helmet checkpoint cục bộ. Proposal person/ROI không thuộc 5 class TV1 và không được import trực tiếp.</p>
<p><a href="ai_person_suggestions.csv">AI person CSV</a> · <a href="head_roi_suggestions.csv">Head ROI CSV</a> · <a href="cvat_version_comparison.csv">So sánh ZIP</a> · <a href="model_availability.json">Model availability</a></p></section>
{''.join(cards)}</main></body></html>""", encoding="utf-8")


def run_pilot(
    raw_root: Path,
    images_zip: Path,
    selection_csv: Path,
    output_dir: Path,
) -> dict[str, Any]:
    old_path, new_path = discover_cvat_versions(raw_root)
    initial_hashes = {str(path): sha256_file(path) for path in (old_path, new_path)}
    old = load_cvat_export(old_path)
    new = load_cvat_export(new_path)
    if new["classes"] != EXPECTED_CLASSES:
        raise ValueError(f"New CVAT export class mapping mismatch: {new['classes']!r}")
    if new["issues"]:
        raise ValueError(f"New CVAT export has invalid/duplicate bbox issues: {new['issues']!r}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for subdir in ("original", "manual", "ai", "comparison"):
        (output_dir / "images" / subdir).mkdir(parents=True, exist_ok=True)

    comparison_rows, change_events = compare_label_sets(old, new)
    selection = _selection_by_image(selection_csv)
    ai_rows: list[dict[str, Any]] = []
    roi_rows: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []
    image_records: list[dict[str, Any]] = []
    model_version = f"opencv-python {cv2.__version__}"

    with zipfile.ZipFile(images_zip) as archive:
        images = _source_images(archive)
        train_names = {PurePosixPath(entry).name for entry in new["train_entries"]}
        if set(images) != train_names:
            raise ValueError("Source image ZIP and new train.txt do not contain the same 18 filenames")
        for image_index, image_name in enumerate(sorted(images), start=1):
            payload = archive.read(images[image_name])
            array = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if array is None:
                raise ValueError(f"Cannot decode image: {image_name}")
            height, width = array.shape[:2]
            stem = Path(image_name).stem
            manual_boxes = new["labels"].get(stem, {}).get("boxes", [])
            manual_pixels = _manual_pixel_boxes(manual_boxes, width, height)

            detections = run_hog_person_detector(array)
            image_ai_rows: list[dict[str, Any]] = []
            image_roi_rows: list[dict[str, Any]] = []
            for detection_index, (pixel_box, score) in enumerate(detections, start=1):
                overlaps = [(pixel_iou(pixel_box, manual_box), manual, manual_box) for manual, manual_box in manual_pixels]
                max_overlap, overlap_manual, _ = max(overlaps, default=(0.0, None, None), key=lambda item: item[0])
                prediction_id = f"{stem}__person_{detection_index:03d}"
                row = {
                    "prediction_id": prediction_id,
                    "image_filename": image_name,
                    "predicted_class": "person",
                    "confidence": round(score, 6),
                    "confidence_type": "HOG_SVM_SCORE_NOT_PROBABILITY",
                    "bbox_xyxy": json.dumps(list(pixel_box), separators=(",", ":")),
                    "bbox_xmin": pixel_box[0], "bbox_ymin": pixel_box[1],
                    "bbox_xmax": pixel_box[2], "bbox_ymax": pixel_box[3],
                    "model_name": "OpenCV HOG Default People Detector",
                    "model_version": model_version,
                    "source_checkpoint": "opencv_builtin:HOGDescriptor_getDefaultPeopleDetector",
                    "review_status": "PENDING",
                    "overlap_with_manual": "YES" if max_overlap >= 0.30 else "NO",
                    "max_manual_iou": round(max_overlap, 6),
                    "overlap_manual_class": overlap_manual.class_name if overlap_manual else "",
                    "overlap_manual_line": overlap_manual.line_number if overlap_manual else "",
                    "reason": "Helper person proposal only; person is not a TV1 class and must not be converted automatically.",
                }
                ai_rows.append(row)
                image_ai_rows.append(row)
                head_box = head_roi_from_person(pixel_box)
                roi = {
                    "roi_id": f"{prediction_id}__head_roi",
                    "parent_prediction_id": prediction_id,
                    "image_filename": image_name,
                    "suggested_class": "UNKNOWN",
                    "bbox_xmin": head_box[0], "bbox_ymin": head_box[1],
                    "bbox_xmax": head_box[2], "bbox_ymax": head_box[3],
                    "generation_method": "TOP_30_PERCENT_OF_HOG_PERSON_BOX",
                    "review_status": "PENDING",
                    "reason": "Heuristic viewing ROI only; not a verified head, helmet or no-helmet bbox.",
                }
                roi_rows.append(roi)
                image_roi_rows.append(roi)

            meta = selection[image_name]
            frame_id, x, y, box_width, box_height = [int(value) for value in meta["source_motorcycle_bbox"].split(":")]
            if frame_id != int(meta["frame_id"]):
                raise ValueError(f"Selection bbox frame mismatch for {image_name}")
            metadata_box = (x, y, x + box_width, y + box_height)
            metadata_rows.append({
                "image_filename": image_name,
                "suggested_project_class": "motorcycle",
                "bbox_xmin": x, "bbox_ymin": y, "bbox_xmax": x + box_width, "bbox_ymax": y + box_height,
                "source": "HELMET_DATASET_SOURCE_METADATA_NOT_AI",
                "track_id": meta["track_id"],
                "combined_label": meta["combined_label"],
                "review_status": "PENDING",
                "reason": "Group-level source bbox reference; verify TV1 motorcycle-box convention before use.",
            })

            original_path = output_dir / "images" / "original" / image_name
            original_path.write_bytes(payload)
            manual_image = _manual_overlay(array, manual_boxes)
            ai_image = _ai_overlay(array, image_ai_rows, image_roi_rows, metadata_box)
            cv2.imwrite(str(output_dir / "images" / "manual" / image_name), manual_image)
            cv2.imwrite(str(output_dir / "images" / "ai" / image_name), ai_image)
            cv2.imwrite(str(output_dir / "images" / "comparison" / image_name), _comparison(manual_image, ai_image))
            image_records.append({
                "image_filename": image_name,
                "manual_label_present": "YES" if manual_boxes else "NO",
                "manual_bbox_count": len(manual_boxes),
                "ai_person_count": len(image_ai_rows),
                "head_roi_count": len(image_roi_rows),
                "review_status": "REVIEW_REQUIRED",
            })

    final_hashes = {str(path): sha256_file(path) for path in (old_path, new_path)}
    if initial_hashes != final_hashes:
        raise RuntimeError("A raw CVAT ZIP changed during the read-only pilot")

    change_fields = [
        "image_name", "old_bbox_count", "new_bbox_count", "added_bbox_count",
        "removed_bbox_count", "class_changed_count", "order_changed", "change_status", "review_status",
    ]
    event_fields = [
        "image_name", "change_type", "old_class_id", "new_class_id",
        "x_center", "y_center", "width", "height", "review_status",
    ]
    _write_csv(output_dir / "cvat_version_comparison.csv", change_fields, comparison_rows)
    _write_csv(output_dir / "cvat_bbox_change_events.csv", event_fields, change_events)
    _write_csv(output_dir / "ai_person_suggestions.csv", AI_FIELDS, ai_rows)
    _write_csv(output_dir / "head_roi_suggestions.csv", HEAD_ROI_FIELDS, roi_rows)
    _write_csv(
        output_dir / "metadata_motorcycle_reference.csv",
        ["image_filename", "suggested_project_class", "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax", "source", "track_id", "combined_label", "review_status", "reason"],
        metadata_rows,
    )
    _write_csv(
        output_dir / "image_review_status.csv",
        ["image_filename", "manual_label_present", "manual_bbox_count", "ai_person_count", "head_roi_count", "review_status"],
        image_records,
    )

    class_counts = Counter(box.class_id for record in new["labels"].values() for box in record["boxes"])
    summary = {
        "status": "FROZEN_NO_GO_FOR_TRAINING",
        "pilot_recommendation": "LIMITED_GO_FOR_VISUAL_HINTS_ONLY",
        "cvat_import_ready": False,
        "cvat_import_reason": "Available proposals are generic person boxes and UNKNOWN head ROIs, not verified TV1 five-class detections.",
        "project_class_ai_predictions": 0,
        "models_not_available": ["YOLO_COCO", "HEAD_HELMET"],
        "old_zip": str(old_path), "old_sha256": old["sha256"],
        "new_zip": str(new_path), "new_sha256": new["sha256"],
        "new_export_valid": True,
        "mapping_matches_expected": new["classes"] == EXPECTED_CLASSES,
        "source_images": len(image_records),
        "new_labeled_images": len(new["labels"]),
        "unlabelled_images": len(image_records) - len(new["labels"]),
        "new_boxes": sum(class_counts.values()),
        "new_class_counts": {str(class_id): class_counts[class_id] for class_id in EXPECTED_CLASSES},
        "added_bbox": sum(row["change_type"] == "ADDED_BBOX" for row in change_events),
        "removed_bbox": sum(row["change_type"] == "REMOVED_BBOX" for row in change_events),
        "class_changed_bbox": sum(row["change_type"] == "CLASS_CHANGED" for row in change_events),
        "reorder_only_files": sum(row["change_status"] == "REORDER_ONLY" for row in comparison_rows),
        "ai_person_predictions": len(ai_rows),
        "head_roi_suggestions": len(roi_rows),
        "ai_overlap_with_manual": sum(row["overlap_with_manual"] == "YES" for row in ai_rows),
        "all_ai_predictions_pending": all(row["review_status"] == "PENDING" for row in ai_rows),
        "raw_hashes_unchanged": initial_hashes == final_hashes,
    }
    model_availability = {
        "yolo_or_coco_detector": {
            "status": "MODEL_NOT_AVAILABLE",
            "reason": "No local checkpoint and ultralytics/torch/onnxruntime are not installed; no download was attempted.",
        },
        "head_helmet_detector": {
            "status": "MODEL_NOT_AVAILABLE",
            "reason": "No local head or helmet/no-helmet checkpoint with verifiable classes/license was found.",
        },
        "opencv_hog_person": {
            "status": "AVAILABLE_AND_USED",
            "model": "OpenCV HOG Default People Detector",
            "version": model_version,
            "checkpoint": "opencv_builtin:HOGDescriptor_getDefaultPeopleDetector",
            "license": "Apache-2.0 (opencv-python package metadata)",
            "runtime": "CPU_ONLY",
            "limitations": "Upright-person detector; riders, occlusion and small people are difficult. Score is not a calibrated probability.",
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "model_availability.json").write_text(json.dumps(model_availability, ensure_ascii=False, indent=2), encoding="utf-8")
    _html_report(output_dir / "index.html", image_records, summary)
    (output_dir / "cvat_import_notes.md").write_text(
        "# CVAT import guard\n\n"
        "Không tạo ZIP import trong pilot này. Proposal hiện tại là `person` và ROI đầu `UNKNOWN`, không thuộc 5 class TV1. "
        "Import chúng dưới tên class hiện tại sẽ làm sai mapping.\n\n"
        "Nếu sau này có checkpoint 5-class đã xác minh, hãy clone Task 2679773 thành task thử nghiệm, giữ bản export mới làm backup, "
        "chỉ merge proposal không trùng và giữ mọi proposal ở trạng thái PENDING cho tới khi reviewer xác nhận.\n",
        encoding="utf-8",
    )
    return {"summary": summary, "model_availability": model_availability}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/helmet_cvat_pilot"))
    parser.add_argument("--images-zip", type=Path, default=Path("reports/helmet_pilot_cvat_images.zip"))
    parser.add_argument("--selection-csv", type=Path, default=Path("reports/helmet_pilot_selection.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/helmet_ai_prelabel_pilot"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    result = run_pilot(args.raw_root, args.images_zip, args.selection_csv, args.output_dir)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .common import DataValidationError, write_json
from .roboflow_dataset import (
    IMAGE_EXTENSIONS,
    RAW_SPLITS,
    _find_image,
    clip_yolo_bbox,
    load_roboflow_yaml,
    parse_yolo_label_components,
    parse_yolo_label_line,
)


CLASS_PAIRS = ((0, 5), (1, 6), (2, 7), (3, 8), (4, 9))
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def _load_notes(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    notes_path = Path(path)
    if not notes_path.is_file():
        return {}
    with notes_path.open("r", encoding="utf-8") as handle:
        notes = yaml.safe_load(handle) or {}
    if not isinstance(notes, dict):
        raise DataValidationError(f"Review notes must be a mapping: {notes_path}")
    return notes


def _load_records(dataset_root: Path) -> tuple[dict[int, str], list[dict[str, Any]]]:
    config = load_roboflow_yaml(dataset_root / "data.yaml")
    names: dict[int, str] = config["names"]
    records: list[dict[str, Any]] = []
    for split, raw_name in RAW_SPLITS.items():
        label_dir = dataset_root / raw_name / "labels"
        image_dir = dataset_root / raw_name / "images"
        for label_path in sorted(label_dir.glob("*.txt"), key=lambda path: path.name.casefold()):
            rows = []
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
                if not line.strip():
                    continue
                class_id, bbox = parse_yolo_label_components(line, class_count=len(names))
                issue = None
                try:
                    parse_yolo_label_line(line, class_count=len(names))
                except DataValidationError as exc:
                    issue = str(exc)
                rows.append({"line": line_number, "class_id": class_id, "bbox": bbox, "issue": issue})
            image_path = _find_image(image_dir, label_path.stem)
            if image_path is None:
                continue
            records.append(
                {
                    "split": split,
                    "image_path": image_path,
                    "label_path": label_path,
                    "rows": rows,
                    "classes": sorted({row["class_id"] for row in rows}),
                }
            )
    return names, records


def _focus_metrics(record: dict[str, Any], class_id: int) -> dict[str, Any]:
    focus = [row for row in record["rows"] if row["class_id"] == class_id]
    areas = [row["bbox"][2] * row["bbox"][3] for row in focus]
    return {
        "focus": focus,
        "min_area": min(areas),
        "max_area": max(areas),
        "object_count": len(record["rows"]),
        "boundary_issue": any(row["issue"] and "boundary" in row["issue"] for row in focus),
    }


def _select_class_records(
    records: list[dict[str, Any]],
    class_id: int,
    *,
    take_all: bool,
    limit: int,
) -> list[dict[str, Any]]:
    candidates = []
    for record in records:
        if class_id not in record["classes"]:
            continue
        item = {**record, "metrics": _focus_metrics(record, class_id), "selection_reasons": set()}
        candidates.append(item)
    candidates.sort(key=lambda item: (SPLIT_ORDER[item["split"]], item["image_path"].name.casefold()))
    if take_all or len(candidates) <= limit:
        for item in candidates:
            item["selection_reasons"].add("all_available")
        return candidates

    selected: dict[tuple[str, str], dict[str, Any]] = {}

    def add(items: list[dict[str, Any]], reason: str, count: int) -> None:
        for item in items[:count]:
            key = (item["split"], item["image_path"].name)
            selected.setdefault(key, item)["selection_reasons"].add(reason)

    boundary = [item for item in candidates if item["metrics"]["boundary_issue"]]
    add(boundary, "boundary_violation", len(boundary))
    add(sorted(candidates, key=lambda item: item["metrics"]["min_area"]), "smallest_focus_bbox", 3)
    add(sorted(candidates, key=lambda item: -item["metrics"]["max_area"]), "largest_focus_bbox", 2)
    add(sorted(candidates, key=lambda item: -item["metrics"]["object_count"]), "crowded_scene", 3)
    for split in RAW_SPLITS:
        add([item for item in candidates if item["split"] == split], f"{split}_representative", 2)
    hashed = sorted(
        candidates,
        key=lambda item: hashlib.sha256(
            f"{class_id}/{item['split']}/{item['image_path'].name}".encode("utf-8")
        ).hexdigest(),
    )
    add(hashed, "deterministic_diversity_sample", limit)
    output = list(selected.values())
    output.sort(key=lambda item: (SPLIT_ORDER[item["split"]], item["image_path"].name.casefold()))
    return output[: max(limit, len(boundary))]


def _draw_focus_image(record: dict[str, Any], class_id: int, names: dict[int, str]) -> np.ndarray:
    image = cv2.imread(str(record["image_path"]))
    if image is None:
        raise DataValidationError(f"Unreadable image: {record['image_path']}")
    height, width = image.shape[:2]
    for row in record["rows"]:
        x_center, y_center, box_width, box_height = row["bbox"]
        x1 = int(round((x_center - box_width / 2) * width))
        y1 = int(round((y_center - box_height / 2) * height))
        x2 = int(round((x_center + box_width / 2) * width))
        y2 = int(round((y_center + box_height / 2) * height))
        x1_draw, x2_draw = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1_draw, y2_draw = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        focused = row["class_id"] == class_id
        color = (0, 215, 255) if focused else (150, 150, 150)
        thickness = 3 if focused else 1
        cv2.rectangle(image, (x1_draw, y1_draw), (x2_draw, y2_draw), color, thickness)
        caption = f"ID {row['class_id']} {names[row['class_id']]}"
        cv2.putText(
            image,
            caption,
            (x1_draw, max(20, y1_draw - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            thickness,
            cv2.LINE_AA,
        )
    return image


def _fit_tile(image: np.ndarray, caption_lines: list[str], *, width: int = 520, height: int = 350) -> np.ndarray:
    header = 78
    tile = np.full((height + header, width, 3), 24, dtype=np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))))
    x_offset = (width - resized.shape[1]) // 2
    y_offset = header + (height - resized.shape[0]) // 2
    tile[y_offset : y_offset + resized.shape[0], x_offset : x_offset + resized.shape[1]] = resized
    for index, caption in enumerate(caption_lines[:3]):
        cv2.putText(tile, caption[:72], (8, 22 + index * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 245), 1, cv2.LINE_AA)
    return tile


def _render_pair_sheets(
    left_id: int,
    right_id: int,
    left_items: list[dict[str, Any]],
    right_items: list[dict[str, Any]],
    names: dict[int, str],
    output_dir: Path,
) -> list[str]:
    sheet_dir = output_dir / "sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    rows_per_page = 3
    row_count = max(len(left_items), len(right_items))
    blank = np.full((428, 520, 3), 24, dtype=np.uint8)
    for page_start in range(0, row_count, rows_per_page):
        rows = []
        for index in range(page_start, min(row_count, page_start + rows_per_page)):
            tiles = []
            for class_id, items in ((left_id, left_items), (right_id, right_items)):
                if index >= len(items):
                    tile = blank.copy()
                    cv2.putText(tile, "No additional sample", (130, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (170, 170, 170), 1)
                else:
                    item = items[index]
                    rendered = _draw_focus_image(item, class_id, names)
                    tile = _fit_tile(
                        rendered,
                        [
                            f"ID {class_id}: {names[class_id]} | {item['split']}",
                            item["image_path"].name,
                            ", ".join(sorted(item["selection_reasons"])),
                        ],
                    )
                tiles.append(tile)
            rows.append(np.hstack(tiles))
        sheet = np.vstack(rows)
        page_number = page_start // rows_per_page + 1
        destination = sheet_dir / f"pair_{left_id}_{right_id}_page_{page_number:02d}.jpg"
        if not cv2.imwrite(str(destination), sheet):
            raise OSError(f"Could not write pair sheet: {destination}")
        pages.append(destination.relative_to(output_dir).as_posix())
    return pages


def projected_distribution(
    records: list[dict[str, Any]],
    mapping: dict[int, int],
    final_names: dict[int, str],
) -> list[dict[str, Any]]:
    bbox_counts: dict[str, Counter[int]] = {split: Counter() for split in RAW_SPLITS}
    image_sets: dict[str, dict[int, set[str]]] = {
        split: defaultdict(set) for split in RAW_SPLITS
    }
    for record in records:
        split = record["split"]
        for row in record["rows"]:
            final_id = mapping[row["class_id"]]
            bbox_counts[split][final_id] += 1
            image_sets[split][final_id].add(record["image_path"].name)
    table = []
    for final_id, final_name in sorted(final_names.items()):
        row: dict[str, Any] = {"final_class_id": final_id, "final_class_name": final_name}
        for split in RAW_SPLITS:
            row[f"{split}_bbox"] = bbox_counts[split][final_id]
            row[f"{split}_images"] = len(image_sets[split][final_id])
        row["total_bbox"] = sum(row[f"{split}_bbox"] for split in RAW_SPLITS)
        row["total_images"] = len(
            {(split, name) for split in RAW_SPLITS for name in image_sets[split][final_id]}
        )
        table.append(row)
    return table


def _card_html(item: dict[str, Any] | None, class_id: int, names: dict[int, str], output_dir: Path) -> str:
    if item is None:
        return "<td class='empty'>Không còn mẫu tương ứng ở cột này.</td>"
    image_name = item["preview_file"]
    focus_rows = item["metrics"]["focus"]
    bbox_lines = "<br>".join(
        html.escape(
            f"line {row['line']}: " + " ".join(f"{value:.9g}" for value in row["bbox"])
            + (f" — {row['issue']}" if row["issue"] else "")
        )
        for row in focus_rows
    )
    reasons = ", ".join(sorted(item["selection_reasons"]))
    return (
        "<td class='card'>"
        f"<h4>ID {class_id}: {html.escape(names[class_id])} — {html.escape(item['split'])}</h4>"
        f"<img loading='lazy' src='{html.escape(image_name)}'>"
        f"<p><b>Filename:</b> <code>{html.escape(item['image_path'].name)}</code></p>"
        f"<p><b>Focus bbox (xc yc w h):</b><br><code>{bbox_lines}</code></p>"
        f"<p><b>Selection:</b> {html.escape(reasons)}</p>"
        f"<p><b>All IDs in image:</b> {html.escape(str(item['classes']))}</p>"
        "</td>"
    )


def render_paired_class_review(
    dataset_root: str | Path,
    output_dir: str | Path,
    mapping_path: str | Path,
    *,
    notes_path: str | Path | None = None,
    representative_limit: int = 15,
) -> dict[str, Any]:
    root = Path(dataset_root)
    output = Path(output_dir)
    annotated_dir = output / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    names, records = _load_records(root)
    notes = _load_notes(notes_path)
    with Path(mapping_path).open("r", encoding="utf-8") as handle:
        mapping_config = yaml.safe_load(handle) or {}
    mapping = {int(key): int(value) for key, value in (mapping_config.get("raw_to_final") or {}).items()}
    final_names = {int(key): str(value) for key, value in (mapping_config.get("final_names") or {}).items()}
    if set(mapping) != set(names):
        raise DataValidationError("Projected mapping must cover raw IDs 0-9 for the comparison report")

    selected: dict[int, list[dict[str, Any]]] = {}
    for class_id in names:
        take_all = class_id in {1, 3, 6}
        limit = 29 if class_id == 8 else representative_limit
        selected[class_id] = _select_class_records(records, class_id, take_all=take_all, limit=limit)
        for item in selected[class_id]:
            rendered = _draw_focus_image(item, class_id, names)
            token = hashlib.sha256(
                f"{class_id}/{item['split']}/{item['image_path'].name}".encode("utf-8")
            ).hexdigest()[:12]
            destination = annotated_dir / f"class_{class_id}_{item['split']}_{token}.jpg"
            if not cv2.imwrite(str(destination), rendered):
                raise OSError(f"Could not write annotated review image: {destination}")
            item["preview_file"] = destination.relative_to(output).as_posix()

    pair_pages = {}
    for left_id, right_id in CLASS_PAIRS:
        pair_pages[f"{left_id}-{right_id}"] = _render_pair_sheets(
            left_id, right_id, selected[left_id], selected[right_id], names, output
        )

    distribution = projected_distribution(records, mapping, final_names)
    write_json(
        output / "projected_distribution.json",
        {
            "warning": "Projection only; raw labels were not changed and mapping_verified remains false.",
            "mapping_verified": bool(mapping_config.get("mapping_verified")),
            "raw_to_final": mapping,
            "table": distribution,
        },
    )
    with (output / "projected_distribution.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(distribution[0]))
        writer.writeheader()
        writer.writerows(distribution)

    css = """
    body{font-family:Segoe UI,Arial,sans-serif;max-width:1500px;margin:auto;padding:24px;color:#1f2937}
    .warning{background:#fff3cd;border-left:5px solid #e0a800;padding:12px}.finding{background:#eef6ff;padding:12px}
    table{border-collapse:collapse;width:100%;margin:12px 0 30px}th,td{border:1px solid #cbd5e1;padding:9px;vertical-align:top}
    th{background:#e2e8f0}.card{width:50%}.card img{width:100%;max-height:620px;object-fit:contain;background:#111}
    .empty{color:#64748b;text-align:center;vertical-align:middle}code{overflow-wrap:anywhere}details img{max-width:100%}
    """
    lines = [
        "<!doctype html><html lang='vi'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<title>Roboflow Helmet v4 — paired class review</title>",
        f"<style>{css}</style></head><body>",
        "<h1>Roboflow Helmet v4 — kiểm tra 5 cặp class</h1>",
        "<p class='warning'><b>Không phải phê duyệt mapping.</b> Đây là báo cáo đọc-only trên raw dataset. "
        "<code>mapping_verified</code> vẫn là <code>false</code>. Bbox vàng là class đang kiểm tra; bbox xám là ngữ cảnh.</p>",
    ]
    overall = notes.get("overall") or {}
    if overall:
        lines.append(f"<div class='finding'><b>Ghi chú tổng quát:</b> {html.escape(str(overall.get('finding', '')))}</div>")
    lines.append("<h2>Phân bố sau mapping dự kiến — chỉ tính toán, không sửa dữ liệu</h2>")
    lines.append("<table><tr><th>Final ID</th><th>Class</th><th>Train bbox / images</th><th>Val bbox / images</th><th>Test bbox / images</th><th>Total bbox / images</th></tr>")
    for row in distribution:
        lines.append(
            "<tr>"
            f"<td>{row['final_class_id']}</td><td>{html.escape(row['final_class_name'])}</td>"
            f"<td>{row['train_bbox']} / {row['train_images']}</td>"
            f"<td>{row['val_bbox']} / {row['val_images']}</td>"
            f"<td>{row['test_bbox']} / {row['test_images']}</td>"
            f"<td>{row['total_bbox']} / {row['total_images']}</td></tr>"
        )
    lines.append("</table>")

    pair_notes = notes.get("pairs") or {}
    for left_id, right_id in CLASS_PAIRS:
        key = f"{left_id}-{right_id}"
        note = pair_notes.get(key) or {}
        lines.append(f"<hr><h2>Cặp ID {left_id} ↔ {right_id}: {html.escape(final_names[mapping[left_id]])}</h2>")
        lines.append(
            f"<p><b>Số ảnh raw chứa class:</b> ID {left_id}: "
            f"{sum(1 for record in records if left_id in record['classes'])}; ID {right_id}: "
            f"{sum(1 for record in records if right_id in record['classes'])}. "
            f"<b>Số ảnh đưa vào báo cáo:</b> {len(selected[left_id])} và {len(selected[right_id])}.</p>"
        )
        if note:
            lines.append(
                f"<div class='finding'><b>Trạng thái:</b> {html.escape(str(note.get('status', '')))}<br>"
                f"<b>Nhận xét:</b> {html.escape(str(note.get('finding', '')))}</div>"
            )
            suspicious = note.get("suspicious") or []
            if suspicious:
                lines.append("<h3>Mẫu còn nghi vấn</h3><ul>")
                for item in suspicious:
                    lines.append(
                        f"<li><code>{html.escape(str(item.get('file', '')))}</code>: "
                        f"{html.escape(str(item.get('reason', '')))}</li>"
                    )
                lines.append("</ul>")
        lines.append("<details><summary>Contact sheets để duyệt nhanh</summary>")
        for page in pair_pages[key]:
            lines.append(f"<img loading='lazy' src='{html.escape(page)}'>")
        lines.append("</details>")
        lines.append(f"<table><tr><th>ID {left_id}: {html.escape(names[left_id])}</th><th>ID {right_id}: {html.escape(names[right_id])}</th></tr>")
        row_count = max(len(selected[left_id]), len(selected[right_id]))
        for index in range(row_count):
            left = selected[left_id][index] if index < len(selected[left_id]) else None
            right = selected[right_id][index] if index < len(selected[right_id]) else None
            lines.append("<tr>" + _card_html(left, left_id, names, output) + _card_html(right, right_id, names, output) + "</tr>")
        lines.append("</table>")
    lines.append("</body></html>")
    (output / "index.html").write_text("\n".join(lines), encoding="utf-8")

    manifest = {
        "dataset_root": str(root.resolve()),
        "mapping_verified": bool(mapping_config.get("mapping_verified")),
        "selection_policy": {
            "all_classes": [1, 3, 6],
            "class_8_limit": 29,
            "other_class_limit": representative_limit,
            "hard_cases": ["boundary violations", "smallest boxes", "largest boxes", "crowded scenes"],
        },
        "selected_image_counts": {str(class_id): len(items) for class_id, items in selected.items()},
        "selected_entries": {
            str(class_id): [
                {
                    "split": item["split"],
                    "image_file": item["image_path"].name,
                    "label_file": item["label_path"].name,
                    "preview_file": item["preview_file"],
                    "selection_reasons": sorted(item["selection_reasons"]),
                    "focus_bboxes": [
                        {
                            "line": row["line"],
                            "bbox": list(row["bbox"]),
                            "issue": row["issue"],
                        }
                        for row in item["metrics"]["focus"]
                    ],
                }
                for item in items
            ]
            for class_id, items in selected.items()
        },
        "pair_sheets": pair_pages,
        "projected_distribution": distribution,
    }
    write_json(output / "review_manifest.json", manifest)
    return manifest


def _clipping_canvas(image: np.ndarray, clipping: dict[str, Any], class_id: int, name: str) -> np.ndarray:
    height, width = image.shape[:2]
    pad = max(45, int(round(max(width, height) * 0.07)))
    before = np.full((height + 2 * pad, width + 2 * pad, 3), 34, dtype=np.uint8)
    before[pad : pad + height, pad : pad + width] = image
    original = clipping["original_corners_normalized"]
    original_points = (
        int(round(original["x1"] * width)) + pad,
        int(round(original["y1"] * height)) + pad,
        int(round(original["x2"] * width)) + pad,
        int(round(original["y2"] * height)) + pad,
    )
    cv2.rectangle(before, original_points[:2], original_points[2:], (0, 0, 255), 3)
    cv2.rectangle(before, (pad, pad), (pad + width - 1, pad + height - 1), (220, 220, 220), 1)
    cv2.putText(before, f"BEFORE | ID {class_id} {name}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    after = np.full_like(before, 34)
    after[pad : pad + height, pad : pad + width] = image
    clipped = clipping["clipped_corners_normalized"]
    clipped_points = (
        int(round(clipped["x1"] * width)) + pad,
        int(round(clipped["y1"] * height)) + pad,
        int(round(clipped["x2"] * width)) + pad,
        int(round(clipped["y2"] * height)) + pad,
    )
    cv2.rectangle(after, clipped_points[:2], clipped_points[2:], (0, 255, 0), 3)
    cv2.rectangle(after, (pad, pad), (pad + width - 1, pad + height - 1), (220, 220, 220), 1)
    cv2.putText(after, f"AFTER | removed {clipping['area_removed_percent']:.6f}%", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return np.hstack([before, after])


def render_bbox_clipping_review(
    dataset_root: str | Path,
    output_dir: str | Path,
    *,
    manual_review_threshold: float = 0.05,
    notes_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(dataset_root)
    output = Path(output_dir)
    image_output = output / "before_after"
    image_output.mkdir(parents=True, exist_ok=True)
    config = load_roboflow_yaml(root / "data.yaml")
    names: dict[int, str] = config["names"]
    notes = _load_notes(notes_path).get("bbox_events") or {}
    events: list[dict[str, Any]] = []
    for split, raw_name in RAW_SPLITS.items():
        label_dir = root / raw_name / "labels"
        image_dir = root / raw_name / "images"
        for label_path in sorted(label_dir.glob("*.txt"), key=lambda path: path.name.casefold()):
            for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    parse_yolo_label_line(line, class_count=len(names))
                    continue
                except DataValidationError as exc:
                    if "boundary" not in str(exc):
                        continue
                    boundary_reason = str(exc)
                class_id, bbox = parse_yolo_label_components(line, class_count=len(names))
                image_path = _find_image(image_dir, label_path.stem)
                if image_path is None:
                    raise DataValidationError(f"Cannot find image for {label_path}")
                image = cv2.imread(str(image_path))
                if image is None:
                    raise DataValidationError(f"Cannot read image for {label_path}")
                height, width = image.shape[:2]
                clipping = clip_yolo_bbox(bbox)
                event_key = f"{label_path.name}:{line_number}"
                clipping.update(
                    {
                        "event_key": event_key,
                        "split": split,
                        "file": label_path.name,
                        "image_file": image_path.name,
                        "line": line_number,
                        "raw_class_id": class_id,
                        "raw_class_name": names[class_id],
                        "original_line": line,
                        "reason": boundary_reason,
                        "image_width": width,
                        "image_height": height,
                    }
                )
                for corner_key in ("original_corners_normalized", "clipped_corners_normalized"):
                    corners = clipping[corner_key]
                    clipping[corner_key.replace("normalized", "pixels")] = {
                        "x1": corners["x1"] * width,
                        "y1": corners["y1"] * height,
                        "x2": corners["x2"] * width,
                        "y2": corners["y2"] * height,
                    }
                clipping["requires_manual_review_by_area"] = bool(
                    clipping["dropped_empty"]
                    or clipping["area_removed_fraction"] >= manual_review_threshold
                )
                clipping["semantic_review_note"] = str((notes.get(event_key) or {}).get("note", ""))
                clipping["semantic_review_status"] = str((notes.get(event_key) or {}).get("status", "PENDING_USER_REVIEW"))
                rendered = _clipping_canvas(image, clipping, class_id, names[class_id])
                token = hashlib.sha256(event_key.encode("utf-8")).hexdigest()[:12]
                destination = image_output / f"clip_{token}.jpg"
                if not cv2.imwrite(str(destination), rendered):
                    raise OSError(f"Could not write clipping preview: {destination}")
                clipping["preview_file"] = destination.relative_to(output).as_posix()
                events.append(clipping)

    max_loss = max((event["area_removed_percent"] for event in events), default=0.0)
    manual_count = sum(event["requires_manual_review_by_area"] for event in events)
    dropped_count = sum(event["dropped_empty"] for event in events)
    resolved_semantic_statuses = {
        "VISUALLY_ACCEPTABLE_FOR_CLIPPING",
        "CORRECTION_APPROVED_FOR_PROCESSED",
    }
    semantic_review_count = sum(
        event["semantic_review_status"] not in resolved_semantic_statuses for event in events
    )
    summary = {
        "event_count": len(events),
        "dropped_empty_count": dropped_count,
        "manual_review_area_loss_threshold": manual_review_threshold,
        "requires_manual_review_by_area_count": manual_count,
        "requires_manual_review_by_semantics_count": semantic_review_count,
        "max_area_removed_percent": max_loss,
        "status": "REVIEW_REQUIRED" if manual_count or semantic_review_count else "READY_FOR_PROCESSED_COPY",
        "raw_dataset_modified": False,
    }
    write_json(output / "bbox_clipping_audit.json", {"schema_version": 1, "summary": summary, "events": events})
    fields = [
        "event_key", "split", "file", "line", "raw_class_id", "raw_class_name",
        "area_removed_percent", "dropped_empty", "requires_manual_review_by_area",
        "semantic_review_status", "preview_file",
    ]
    with (output / "bbox_clipping_audit.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(events)

    css = "body{font-family:Segoe UI,Arial,sans-serif;max-width:1400px;margin:auto;padding:24px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccc;padding:8px;vertical-align:top}th{background:#eee}img{max-width:100%}code{overflow-wrap:anywhere}.ok{background:#e8f7eb;padding:12px}"
    lines = [
        "<!doctype html><html lang='vi'><head><meta charset='utf-8'>",
        f"<title>BBox clipping review</title><style>{css}</style></head><body>",
        "<h1>Roboflow Helmet v4 — kiểm tra clipping bbox</h1>",
        f"<p class='ok'>Tìm thấy {len(events)} bbox. Không sửa raw labels. Diện tích cắt lớn nhất: {max_loss:.6f}%. "
        f"Số bbox vượt ngưỡng {manual_review_threshold * 100:.2f}% hoặc rỗng: {manual_count}; "
        f"số bbox còn mâu thuẫn ngữ nghĩa: {semantic_review_count}.</p>",
        "<table><tr><th>#</th><th>Before / after</th><th>Chi tiết</th></tr>",
    ]
    for index, event in enumerate(events, start=1):
        lines.append(
            f"<tr><td>{index}</td><td><img loading='lazy' src='{html.escape(event['preview_file'])}'></td><td>"
            f"<b>ID {event['raw_class_id']}: {html.escape(event['raw_class_name'])}</b><br>"
            f"<code>{html.escape(event['file'])}</code>, line {event['line']}<br>"
            f"Original YOLO: <code>{html.escape(str(event['original_yolo']))}</code><br>"
            f"Clipped YOLO: <code>{html.escape(str(event['clipped_yolo']))}</code><br>"
            f"Area removed: {event['area_removed_percent']:.6f}%<br>"
            f"Manual by area: {event['requires_manual_review_by_area']}<br>"
            f"Semantic status: {html.escape(event['semantic_review_status'])}<br>"
            f"Note: {html.escape(event['semantic_review_note'])}</td></tr>"
        )
    lines.append("</table></body></html>")
    (output / "index.html").write_text("\n".join(lines), encoding="utf-8")
    return {"summary": summary, "events": events}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create semantic-pair and bbox-clipping reviews without modifying raw data.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    pair = subparsers.add_parser("pair-report")
    pair.add_argument("--dataset", type=Path, required=True)
    pair.add_argument("--output", type=Path, default=Path("reports/roboflow_v4_pair_review"))
    pair.add_argument("--mapping", type=Path, default=Path("configs/roboflow_v4_mapping_review.yaml"))
    pair.add_argument("--notes", type=Path)
    pair.add_argument("--representative-limit", type=int, default=15)
    clipping = subparsers.add_parser("clip-report")
    clipping.add_argument("--dataset", type=Path, required=True)
    clipping.add_argument("--output", type=Path, default=Path("reports/roboflow_v4_bbox_review"))
    clipping.add_argument("--threshold", type=float, default=0.05)
    clipping.add_argument("--notes", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "pair-report":
            report = render_paired_class_review(
                args.dataset,
                args.output,
                args.mapping,
                notes_path=args.notes,
                representative_limit=args.representative_limit,
            )
            print(f"Wrote paired review for {sum(report['selected_image_counts'].values())} class-images to {args.output}")
            return 0
        report = render_bbox_clipping_review(
            args.dataset,
            args.output,
            manual_review_threshold=args.threshold,
            notes_path=args.notes,
        )
        print(f"Wrote {report['summary']['event_count']} bbox clipping comparisons to {args.output}")
        return 0
    except (DataValidationError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

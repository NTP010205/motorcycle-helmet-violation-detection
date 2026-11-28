"""Read-only audit and visual QA for a CVAT Ultralytics YOLO pilot export.

The input archives are never extracted or modified.  All derived artefacts are
written below ``reports/helmet_cvat_pilot_review`` (or the requested output
directory).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from PIL import Image, ImageDraw, ImageFont


EXPECTED_CLASSES = {
    0: "motorcycle",
    1: "pillion_helmet",
    2: "pillion_no_helmet",
    3: "rider_helmet",
    4: "rider_no_helmet",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORS = {
    0: "#00bcd4",
    1: "#42d66b",
    2: "#ff9f43",
    3: "#8e7dff",
    4: "#ff4d6d",
}


@dataclass(frozen=True)
class YoloBox:
    label_member: str
    line_number: int
    class_id: int
    class_name: str
    x_center: float
    y_center: float
    width: float
    height: float
    xmin: float
    ymin: float
    xmax: float
    ymax: float


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def discover_single_annotation_zip(root: Path) -> Path:
    archives = sorted(path for path in root.rglob("*.zip") if path.is_file())
    if len(archives) != 1:
        raise ValueError(f"Expected exactly one CVAT ZIP below {root}, found {len(archives)}")
    return archives[0]


def _normalise_names(raw_names: Any) -> dict[int, str]:
    if isinstance(raw_names, list):
        return {index: str(name) for index, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        result: dict[int, str] = {}
        for key, value in raw_names.items():
            result[int(key)] = str(value)
        return result
    raise ValueError("data.yaml field 'names' must be a list or mapping")


def parse_data_yaml(payload: bytes) -> tuple[dict[str, Any], dict[int, str]]:
    document = yaml.safe_load(payload.decode("utf-8-sig"))
    if not isinstance(document, dict):
        raise ValueError("data.yaml must contain a mapping")
    return document, _normalise_names(document.get("names"))


def parse_yolo_label(
    text: str,
    *,
    label_member: str,
    classes: dict[int, str],
) -> tuple[list[YoloBox], list[dict[str, Any]]]:
    boxes: list[YoloBox] = []
    issues: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            issues.append({
                "type": "INVALID_FIELD_COUNT",
                "label_member": label_member,
                "line_number": line_number,
                "raw": raw_line,
            })
            continue
        try:
            class_value = float(fields[0])
            class_id = int(class_value)
            values = [float(value) for value in fields[1:]]
        except ValueError:
            issues.append({
                "type": "NON_NUMERIC_VALUE",
                "label_member": label_member,
                "line_number": line_number,
                "raw": raw_line,
            })
            continue
        if class_value != class_id:
            issues.append({
                "type": "NON_INTEGER_CLASS_ID",
                "label_member": label_member,
                "line_number": line_number,
                "raw": raw_line,
            })
            continue
        if class_id not in classes:
            issues.append({
                "type": "UNKNOWN_CLASS_ID",
                "label_member": label_member,
                "line_number": line_number,
                "class_id": class_id,
            })
            continue
        if not all(math.isfinite(value) for value in values):
            issues.append({
                "type": "NON_FINITE_COORDINATE",
                "label_member": label_member,
                "line_number": line_number,
            })
            continue
        x_center, y_center, width, height = values
        xmin = x_center - width / 2
        ymin = y_center - height / 2
        xmax = x_center + width / 2
        ymax = y_center + height / 2
        if width <= 0 or height <= 0:
            issues.append({
                "type": "NON_POSITIVE_SIZE",
                "label_member": label_member,
                "line_number": line_number,
                "values": values,
            })
            continue
        if not all(0 <= value <= 1 for value in values):
            issues.append({
                "type": "NORMALIZED_VALUE_OUT_OF_RANGE",
                "label_member": label_member,
                "line_number": line_number,
                "values": values,
            })
        if xmin < 0 or ymin < 0 or xmax > 1 or ymax > 1:
            issues.append({
                "type": "BOX_OUT_OF_IMAGE",
                "label_member": label_member,
                "line_number": line_number,
                "corners": [xmin, ymin, xmax, ymax],
            })
        boxes.append(
            YoloBox(
                label_member=label_member,
                line_number=line_number,
                class_id=class_id,
                class_name=classes[class_id],
                x_center=x_center,
                y_center=y_center,
                width=width,
                height=height,
                xmin=xmin,
                ymin=ymin,
                xmax=xmax,
                ymax=ymax,
            )
        )
    return boxes, issues


def box_iou(first: YoloBox, second: YoloBox) -> float:
    intersection_width = max(0.0, min(first.xmax, second.xmax) - max(first.xmin, second.xmin))
    intersection_height = max(0.0, min(first.ymax, second.ymax) - max(first.ymin, second.ymin))
    intersection = intersection_width * intersection_height
    union = first.width * first.height + second.width * second.height - intersection
    return intersection / union if union > 0 else 0.0


def overlap_issues(boxes: list[YoloBox]) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for first_index, first in enumerate(boxes):
        for second in boxes[first_index + 1 :]:
            iou = box_iou(first, second)
            if first.class_id == second.class_id and iou >= 0.98:
                issues.append({
                    "type": "LIKELY_DUPLICATE",
                    "label_member": first.label_member,
                    "line_numbers": [first.line_number, second.line_number],
                    "class_id": first.class_id,
                    "iou": round(iou, 6),
                })
            elif first.class_id in {1, 2, 3, 4} and second.class_id in {1, 2, 3, 4} and iou >= 0.70:
                issues.append({
                    "type": "SUSPICIOUS_HEAD_OVERLAP",
                    "label_member": first.label_member,
                    "line_numbers": [first.line_number, second.line_number],
                    "class_ids": [first.class_id, second.class_id],
                    "iou": round(iou, 6),
                })
    return issues


def _image_members(archive: zipfile.ZipFile) -> dict[str, str]:
    result: dict[str, str] = {}
    for member in archive.namelist():
        path = PurePosixPath(member)
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        key = path.stem.casefold()
        if key in result:
            raise ValueError(f"Duplicate image stem in source ZIP: {path.stem}")
        result[key] = member
    return result


def _read_selection(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        for image_name in row["image_members"].split(";"):
            frame_text = PurePosixPath(image_name).stem
            result[f"{row['clip_id']}__f{int(frame_text):03d}".casefold()] = row
    return result


def _draw_preview(image: Image.Image, boxes: list[YoloBox]) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    line_width = max(3, round(min(canvas.size) / 300))
    for box in boxes:
        x1 = round(box.xmin * canvas.width)
        y1 = round(box.ymin * canvas.height)
        x2 = round(box.xmax * canvas.width)
        y2 = round(box.ymax * canvas.height)
        color = COLORS.get(box.class_id, "#ffffff")
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        text = f"L{box.line_number} {box.class_id}:{box.class_name}"
        left, top, right, bottom = draw.textbbox((x1, y1), text, font=font, stroke_width=1)
        text_height = bottom - top + 6
        label_top = max(0, y1 - text_height)
        draw.rectangle((x1, label_top, x1 + right - left + 8, y1), fill=color)
        draw.text((x1 + 4, label_top + 2), text, fill="black", font=font, stroke_width=0)
    return canvas


def _head_contact_sheet(image: Image.Image, boxes: list[YoloBox]) -> Image.Image:
    """Build display-only crops from the original pixels; no AI enhancement."""
    heads = [box for box in boxes if box.class_id in {1, 2, 3, 4}]
    tile_width, tile_height = 320, 260
    columns = 3
    rows = max(1, math.ceil(len(heads) / columns))
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "#10141d")
    font = ImageFont.load_default(size=18)
    for index, box in enumerate(heads):
        box_width = max(1.0, box.width * image.width)
        box_height = max(1.0, box.height * image.height)
        center_x = box.x_center * image.width
        center_y = box.y_center * image.height
        crop_width = max(120.0, box_width * 4.5)
        crop_height = max(120.0, box_height * 4.5)
        x1 = max(0, round(center_x - crop_width / 2))
        y1 = max(0, round(center_y - crop_height / 2))
        x2 = min(image.width, round(center_x + crop_width / 2))
        y2 = min(image.height, round(center_y + crop_height / 2))
        crop = image.crop((x1, y1, x2, y2)).convert("RGB")
        available_height = tile_height - 34
        scale = min(tile_width / crop.width, available_height / crop.height)
        resized = crop.resize(
            (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
            Image.Resampling.NEAREST,
        )
        tile_x = (index % columns) * tile_width
        tile_y = (index // columns) * tile_height
        paste_x = tile_x + (tile_width - resized.width) // 2
        paste_y = tile_y + (available_height - resized.height) // 2
        crop_draw = ImageDraw.Draw(resized)
        scaled_x1 = round((box.xmin * image.width - x1) * scale)
        scaled_y1 = round((box.ymin * image.height - y1) * scale)
        scaled_x2 = round((box.xmax * image.width - x1) * scale)
        scaled_y2 = round((box.ymax * image.height - y1) * scale)
        crop_draw.rectangle(
            (scaled_x1, scaled_y1, scaled_x2, scaled_y2),
            outline=COLORS.get(box.class_id, "#ffffff"),
            width=3,
        )
        sheet.paste(resized, (paste_x, paste_y))
        draw = ImageDraw.Draw(sheet)
        color = COLORS.get(box.class_id, "#ffffff")
        caption = f"L{box.line_number}  {box.class_id}:{box.class_name}"
        draw.rectangle((tile_x, tile_y + available_height, tile_x + tile_width, tile_y + tile_height), fill=color)
        draw.text((tile_x + 8, tile_y + available_height + 6), caption, fill="black", font=font)
    if not heads:
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 12), "No head annotations", fill="white", font=font)
    return sheet


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_html(
    path: Path,
    *,
    records: list[dict[str, Any]],
    classes: dict[int, str],
    mapping_verified: bool,
    totals: dict[str, Any],
    semantic_observations: dict[str, list[dict[str, str]]],
) -> None:
    class_rows = "".join(
        f"<tr><td>{class_id}</td><td>{html.escape(name)}</td><td>{totals['class_counts'].get(str(class_id), 0)}</td></tr>"
        for class_id, name in classes.items()
    )
    cards: list[str] = []
    for record in records:
        clean = html.escape(record["clean_preview"])
        boxed = html.escape(record["boxed_preview"])
        heads = html.escape(record["head_crops_preview"])
        annotations = "<br>".join(
            f"L{box['line_number']}: {box['class_id']} — {html.escape(box['class_name'])}"
            for box in record["boxes"]
        ) or "Không có file label trong export — không được coi là negative."
        issue_text = "<br>".join(html.escape(issue["type"]) for issue in record["issues"]) or "Không có lỗi hình học tự động."
        semantic_rows = semantic_observations.get(record["image_name"], [])
        semantic_text = "<br>".join(
            f"{html.escape(item['observation_type'])} · line {html.escape(item['annotation_line'])}: "
            f"{html.escape(item['codex_observation'])} [{html.escape(item['status'])}]"
            for item in semantic_rows
        ) or "Chưa có observation ngữ nghĩa riêng; ảnh vẫn cần người dùng xác nhận hoàn tất."
        cards.append(
            f"""
            <article class="card {'annotated' if record['label_present'] else 'unlabelled'}">
              <h2>{html.escape(record['image_name'])}</h2>
              <p><b>Trạng thái:</b> REVIEW_REQUIRED · <b>bbox:</b> {record['annotation_count']} ·
                 <b>label:</b> {'có' if record['label_present'] else 'không có'}</p>
              <p><b>Metadata nguồn:</b> {html.escape(record.get('combined_label', ''))} ·
                 split={html.escape(record.get('source_split', ''))}</p>
              <div class="pair">
                <figure><a href="{clean}"><img src="{clean}" loading="lazy"></a><figcaption>Ảnh gốc</figcaption></figure>
                <figure><a href="{boxed}"><img src="{boxed}" loading="lazy"></a><figcaption>Ảnh + annotation CVAT</figcaption></figure>
              </div>
              <figure><a href="{heads}"><img src="{heads}" loading="lazy"></a>
                <figcaption>Crop vùng đầu từ pixel ảnh gốc; phóng gần-neighbor chỉ để xem, không phải AI upscaling.</figcaption></figure>
              <details open><summary>Chi tiết review</summary><p>{annotations}</p><p><b>Issue tự động:</b> {issue_text}</p>
                <p><b>Observation ngữ nghĩa:</b><br>{semantic_text}</p></details>
              <p class="warning">Cần người dùng xác nhận ảnh đã review hoàn chỉnh và kiểm tra ngữ nghĩa trực tiếp.</p>
            </article>
            """
        )
    path.write_text(
        f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HELMET CVAT pilot visual QA</title>
<style>
body{{font:15px/1.45 system-ui,sans-serif;margin:0;background:#10141d;color:#eef2f7}}main{{max-width:1500px;margin:auto;padding:24px}}
.summary,.card{{background:#19212e;border:1px solid #334155;border-radius:12px;padding:18px;margin:16px 0}}.unlabelled{{opacity:.78}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}figure{{margin:0}}img{{width:100%;height:auto;border-radius:8px}}figcaption{{text-align:center;color:#b8c1cf}}
table{{border-collapse:collapse}}th,td{{padding:7px 12px;border:1px solid #465368}}.warning{{color:#ffcf70}}
@media(max-width:900px){{.pair{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>HELMET Dataset — CVAT pilot visual QA</h1>
<section class="summary"><p><b>Trạng thái:</b> FROZEN / NO-GO FOR TRAINING</p>
<p><b>Mapping khớp cấu hình mong muốn:</b> {str(mapping_verified).lower()} (không đồng nghĩa annotation đã CONFIRMED)</p>
<p><b>Ảnh nguồn:</b> {totals['source_images']} · <b>ảnh có label:</b> {totals['annotated_images']} ·
<b>ảnh không có label:</b> {totals['unlabelled_images']} · <b>tổng bbox:</b> {totals['boxes']}</p>
<table><thead><tr><th>ID</th><th>Class</th><th>Bbox</th></tr></thead><tbody>{class_rows}</tbody></table>
<p>Export có {totals['annotated_images']} file label, khác mô tả “5 ảnh đã gán”. Tất cả ảnh giữ REVIEW_REQUIRED cho đến khi người dùng xác nhận.</p></section>
<section class="summary"><h2>Điểm cần duyệt trước</h2>
<p>Class 1 <code>pillion_helmet</code> có 0 bbox. Các vật đội đầu màu xanh/xám và bbox quá nhỏ được liệt kê trong
<a href="semantic_observations.csv">semantic_observations.csv</a>. Điền quyết định hoàn tất ảnh trong
<a href="review_status.csv">review_status.csv</a>; không sửa các cột audit gốc.</p>
<p>Các bbox <code>motorcycle</code> đang bao cả xe và người/nhóm người. Cần xác nhận đây có phải quy ước mong muốn của TV1.</p></section>
{''.join(cards)}
</main></body></html>""",
        encoding="utf-8",
    )


def audit(
    annotation_zip: Path,
    source_images_zip: Path,
    selection_csv: Path,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    selection = _read_selection(selection_csv)

    with zipfile.ZipFile(annotation_zip) as annotations:
        annotation_members = annotations.namelist()
        yaml_members = [name for name in annotation_members if PurePosixPath(name).name == "data.yaml"]
        if len(yaml_members) != 1:
            raise ValueError(f"Expected one data.yaml, found {len(yaml_members)}")
        yaml_member = yaml_members[0]
        yaml_payload = annotations.read(yaml_member)
        yaml_document, classes = parse_data_yaml(yaml_payload)
        label_members = sorted(
            name for name in annotation_members
            if PurePosixPath(name).suffix.lower() == ".txt" and "/labels/" in f"/{name}" and not name.endswith("/")
        )
        train_member = str(yaml_document.get("train", ""))
        train_entries: list[str] = []
        if train_member and train_member in annotation_members:
            train_entries = [line.strip() for line in annotations.read(train_member).decode("utf-8-sig").splitlines() if line.strip()]
        labels_by_stem: dict[str, tuple[str, bytes]] = {}
        for member in label_members:
            stem = PurePosixPath(member).stem.casefold()
            if stem in labels_by_stem:
                raise ValueError(f"Duplicate label stem in CVAT ZIP: {stem}")
            labels_by_stem[stem] = (member, annotations.read(member))
        annotation_zip_sha256 = sha256_bytes(annotation_zip.read_bytes())

    records: list[dict[str, Any]] = []
    all_issues: list[dict[str, Any]] = []
    counts: Counter[int] = Counter()
    with zipfile.ZipFile(source_images_zip) as images:
        images_by_stem = _image_members(images)
        for stem, image_member in sorted(images_by_stem.items()):
            image_payload = images.read(image_member)
            with Image.open(io.BytesIO(image_payload)) as opened:
                original = opened.convert("RGB")
            image_name = PurePosixPath(image_member).name
            label_present = stem in labels_by_stem
            boxes: list[YoloBox] = []
            issues: list[dict[str, Any]] = []
            label_member = ""
            if label_present:
                label_member, label_payload = labels_by_stem[stem]
                boxes, issues = parse_yolo_label(
                    label_payload.decode("utf-8-sig"),
                    label_member=label_member,
                    classes=classes,
                )
                issues.extend(overlap_issues(boxes))
            for box in boxes:
                counts[box.class_id] += 1
            all_issues.extend(issues)
            clean_name = f"previews/{PurePosixPath(image_member).stem}__clean.jpg"
            boxed_name = f"previews/{PurePosixPath(image_member).stem}__boxed.jpg"
            heads_name = f"previews/{PurePosixPath(image_member).stem}__heads.jpg"
            original.save(output_dir / clean_name, quality=92)
            _draw_preview(original, boxes).save(output_dir / boxed_name, quality=94)
            _head_contact_sheet(original, boxes).save(output_dir / heads_name, quality=95)
            source_meta = selection.get(stem, {})
            records.append({
                "image_name": image_name,
                "source_member": image_member,
                "image_width": original.width,
                "image_height": original.height,
                "image_sha256": sha256_bytes(image_payload),
                "label_present": label_present,
                "label_member": label_member,
                "annotation_count": len(boxes),
                "boxes": [asdict(box) for box in boxes],
                "issues": issues,
                "clean_preview": clean_name,
                "boxed_preview": boxed_name,
                "head_crops_preview": heads_name,
                "audit_status": "REVIEW_REQUIRED",
                "completion_confirmed": "UNKNOWN",
                "combined_label": source_meta.get("combined_label", ""),
                "source_split": source_meta.get("split", ""),
                "track_id": source_meta.get("track_id", ""),
            })

    orphan_labels = sorted(
        member for stem, (member, _) in labels_by_stem.items() if stem not in images_by_stem
    )
    train_stems = {PurePosixPath(entry).stem.casefold() for entry in train_entries}
    train_missing_images = sorted(stem for stem in train_stems if stem not in images_by_stem)
    source_missing_from_train = sorted(stem for stem in images_by_stem if stem not in train_stems)
    totals = {
        "source_images": len(records),
        "train_entries": len(train_entries),
        "annotated_images": sum(record["label_present"] for record in records),
        "unlabelled_images": sum(not record["label_present"] for record in records),
        "boxes": sum(record["annotation_count"] for record in records),
        "class_counts": {str(class_id): counts[class_id] for class_id in classes},
        "geometry_issue_count": len(all_issues),
    }
    mapping_verified = classes == EXPECTED_CLASSES
    semantic_path = output_dir / "semantic_observations.csv"
    semantic_observations: dict[str, list[dict[str, str]]] = {}
    if semantic_path.exists():
        with semantic_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                semantic_observations.setdefault(row["image_name"], []).append(row)
    audit_payload = {
        "status": "FROZEN_NO_GO_FOR_TRAINING",
        "task_id": 2679773,
        "annotation_zip": str(annotation_zip),
        "annotation_zip_sha256": annotation_zip_sha256,
        "source_images_zip": str(source_images_zip),
        "archive_structure": {
            "members": annotation_members,
            "data_yaml_member": yaml_member,
            "label_members": label_members,
            "train_member": train_member,
        },
        "actual_classes": classes,
        "expected_classes": EXPECTED_CLASSES,
        "mapping_matches_expected": mapping_verified,
        "mapping_action": "NO_REMAP_REQUIRED" if mapping_verified else "MANUAL_REVIEW_BEFORE_REMAP",
        "totals": totals,
        "orphan_labels": orphan_labels,
        "train_missing_images": train_missing_images,
        "source_missing_from_train": source_missing_from_train,
        "issues": all_issues,
        "records": records,
        "interpretation": {
            "unlabelled_images_are_negative": False,
            "label_file_implies_complete_review": False,
            "all_images_require_user_confirmation": True,
        },
    }
    (output_dir / "audit.json").write_text(json.dumps(audit_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(
        output_dir / "class_statistics.csv",
        ["class_id", "class_name", "bbox_count", "mapping_matches_expected"],
        [
            {
                "class_id": class_id,
                "class_name": name,
                "bbox_count": counts[class_id],
                "mapping_matches_expected": mapping_verified,
            }
            for class_id, name in classes.items()
        ],
    )
    _write_csv(
        output_dir / "review_status.csv",
        [
            "image_name", "source_member", "label_present", "annotation_count", "combined_label",
            "source_split", "track_id", "audit_status", "completion_confirmed", "semantic_quality",
            "missing_annotation_review", "reviewer_decision", "notes",
        ],
        [
            {
                **record,
                "label_present": "YES" if record["label_present"] else "NO",
                "semantic_quality": "",
                "missing_annotation_review": "REVIEW_REQUIRED",
                "reviewer_decision": "",
                "notes": "",
            }
            for record in records
        ],
    )
    _write_html(
        output_dir / "index.html",
        records=records,
        classes=classes,
        mapping_verified=mapping_verified,
        totals=totals,
        semantic_observations=semantic_observations,
    )
    return audit_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-root", type=Path, default=Path("data/raw/helmet_cvat_pilot"))
    parser.add_argument("--images-zip", type=Path, default=Path("reports/helmet_pilot_cvat_images.zip"))
    parser.add_argument("--selection-csv", type=Path, default=Path("reports/helmet_pilot_selection.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/helmet_cvat_pilot_review"))
    return parser


def main() -> int:
    args = build_parser().parse_args()
    annotation_zip = discover_single_annotation_zip(args.annotation_root)
    result = audit(annotation_zip, args.images_zip, args.selection_csv, args.output_dir)
    print(json.dumps({
        "annotation_zip": str(annotation_zip),
        "mapping_matches_expected": result["mapping_matches_expected"],
        "totals": result["totals"],
        "output": str(args.output_dir / "index.html"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

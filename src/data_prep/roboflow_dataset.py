from __future__ import annotations

import argparse
import csv
import hashlib
import html
import math
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .common import DataValidationError, file_sha256, stable_json_sha256, write_json


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RAW_SPLITS = {"train": "train", "val": "valid", "test": "test"}


def load_roboflow_yaml(path: str | Path) -> dict[str, Any]:
    yaml_path = Path(path)
    with yaml_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise DataValidationError(f"Dataset YAML must contain a mapping: {yaml_path}")
    names_raw = raw.get("names")
    if isinstance(names_raw, list):
        names = {index: str(value) for index, value in enumerate(names_raw)}
    elif isinstance(names_raw, dict):
        names = {int(key): str(value) for key, value in names_raw.items()}
    else:
        raise DataValidationError("data.yaml names must be a list or mapping")
    if sorted(names) != list(range(len(names))):
        raise DataValidationError(f"Class ids in data.yaml must be contiguous from 0; got {sorted(names)}")
    nc = int(raw.get("nc", len(names)))
    if nc != len(names):
        raise DataValidationError(f"data.yaml nc={nc} does not match {len(names)} names")

    base = yaml_path.parent
    configured_paths: dict[str, dict[str, Any]] = {}
    for split in ("train", "val", "test"):
        value = raw.get(split)
        if not isinstance(value, str) or not value.strip():
            configured_paths[split] = {"raw": value, "resolved": None, "exists": False}
            continue
        candidate = Path(value)
        if not candidate.is_absolute():
            configured_root = raw.get("path")
            if configured_root:
                root = Path(configured_root)
                if not root.is_absolute():
                    root = base / root
            else:
                root = base
            candidate = root / candidate
        resolved = candidate.resolve()
        configured_paths[split] = {
            "raw": value,
            "resolved": str(resolved),
            "exists": resolved.is_dir(),
        }
    return {
        "path": str(yaml_path.resolve()),
        "nc": nc,
        "names": names,
        "configured_paths": configured_paths,
        "roboflow": raw.get("roboflow") or {},
        "raw": raw,
    }


def parse_yolo_label_line(line: str, *, class_count: int) -> tuple[int, tuple[float, float, float, float]]:
    class_id, bbox = parse_yolo_label_components(line, class_count=class_count)
    x_center, y_center, width, height = bbox
    tolerance = 1e-6
    if x_center - width / 2 < -tolerance or x_center + width / 2 > 1 + tolerance:
        raise DataValidationError("bbox crosses the horizontal image boundary")
    if y_center - height / 2 < -tolerance or y_center + height / 2 > 1 + tolerance:
        raise DataValidationError("bbox crosses the vertical image boundary")
    return class_id, bbox


def parse_yolo_label_components(line: str, *, class_count: int) -> tuple[int, tuple[float, float, float, float]]:
    """Parse a finite YOLO row while allowing a positive box to cross an image edge."""
    parts = line.split()
    if len(parts) != 5:
        raise DataValidationError(f"expected 5 values, got {len(parts)}")
    try:
        values = [float(value) for value in parts]
    except ValueError as exc:
        raise DataValidationError("all label values must be numeric") from exc
    if not all(math.isfinite(value) for value in values):
        raise DataValidationError("label contains NaN or infinity")
    if not values[0].is_integer():
        raise DataValidationError(f"class id must be an integer, got {parts[0]!r}")
    class_id = int(values[0])
    if class_id < 0 or class_id >= class_count:
        raise DataValidationError(f"class id {class_id} is outside [0, {class_count - 1}]")
    x_center, y_center, width, height = values[1:]
    if not 0.0 <= x_center <= 1.0 or not 0.0 <= y_center <= 1.0:
        raise DataValidationError("bbox center is outside [0, 1]")
    if not 0.0 < width <= 1.0 or not 0.0 < height <= 1.0:
        raise DataValidationError("bbox width/height is outside (0, 1]")
    return class_id, (x_center, y_center, width, height)


def clip_yolo_bbox(bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    """Clip a YOLO-normalized box through its corner representation."""
    x_center, y_center, width, height = bbox
    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2
    clipped_x1 = max(0.0, min(1.0, x1))
    clipped_y1 = max(0.0, min(1.0, y1))
    clipped_x2 = max(0.0, min(1.0, x2))
    clipped_y2 = max(0.0, min(1.0, y2))
    original_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    clipped_area = max(0.0, clipped_x2 - clipped_x1) * max(0.0, clipped_y2 - clipped_y1)
    area_removed_fraction = 1.0 if original_area <= 0 else max(0.0, min(1.0, 1.0 - clipped_area / original_area))
    clipped_yolo = None
    if clipped_area > 0:
        clipped_yolo = (
            (clipped_x1 + clipped_x2) / 2,
            (clipped_y1 + clipped_y2) / 2,
            clipped_x2 - clipped_x1,
            clipped_y2 - clipped_y1,
        )
    return {
        "original_yolo": list(bbox),
        "original_corners_normalized": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "clipped_yolo": list(clipped_yolo) if clipped_yolo is not None else None,
        "clipped_corners_normalized": {
            "x1": clipped_x1,
            "y1": clipped_y1,
            "x2": clipped_x2,
            "y2": clipped_y2,
        },
        "original_area_normalized": original_area,
        "clipped_area_normalized": clipped_area,
        "area_removed_fraction": area_removed_fraction,
        "area_removed_percent": area_removed_fraction * 100.0,
        "dropped_empty": clipped_yolo is None,
    }


def _image_hashes(image_path: Path, image: np.ndarray) -> tuple[str, str]:
    exact = file_sha256(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = resized[:, 1:] > resized[:, :-1]
    packed = np.packbits(bits.reshape(-1)).tobytes().hex()
    return exact, packed


def _source_key(path: Path) -> str:
    return path.stem.split(".rf.", 1)[0].casefold()


def _cross_split_groups(groups: dict[str, list[dict[str, str]]]) -> list[dict[str, Any]]:
    output = []
    for key, entries in groups.items():
        splits = sorted({entry["split"] for entry in entries})
        if len(splits) > 1:
            output.append({"key": key, "splits": splits, "files": entries})
    return sorted(output, key=lambda item: (-len(item["files"]), item["key"]))


def audit_roboflow_dataset(
    dataset_root: str | Path,
    *,
    inspect_images: bool = True,
) -> dict[str, Any]:
    root = Path(dataset_root)
    config = load_roboflow_yaml(root / "data.yaml")
    names: dict[int, str] = config["names"]
    split_reports: dict[str, Any] = {}
    all_class_counts: Counter[int] = Counter()
    all_image_class_counts: Counter[int] = Counter()
    exact_hashes: dict[str, list[dict[str, str]]] = defaultdict(list)
    perceptual_hashes: dict[str, list[dict[str, str]]] = defaultdict(list)
    source_keys: dict[str, list[dict[str, str]]] = defaultdict(list)
    filenames: dict[str, list[dict[str, str]]] = defaultdict(list)
    all_issues = Counter()

    for split, raw_name in RAW_SPLITS.items():
        image_dir = root / raw_name / "images"
        label_dir = root / raw_name / "labels"
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise DataValidationError(f"Missing Roboflow split directories for {split}: {image_dir}, {label_dir}")
        images = sorted(
            (path for path in image_dir.iterdir() if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS),
            key=lambda path: path.name.casefold(),
        )
        labels = sorted(label_dir.glob("*.txt"), key=lambda path: path.name.casefold())
        image_by_stem = {path.stem.casefold(): path for path in images}
        label_by_stem = {path.stem.casefold(): path for path in labels}
        duplicate_image_stems = len(images) - len(image_by_stem)
        duplicate_label_stems = len(labels) - len(label_by_stem)
        missing_labels = sorted(set(image_by_stem) - set(label_by_stem))
        orphan_labels = sorted(set(label_by_stem) - set(image_by_stem))

        class_bbox_counts: Counter[int] = Counter()
        class_image_counts: Counter[int] = Counter()
        resolutions: Counter[str] = Counter()
        image_widths: list[int] = []
        image_heights: list[int] = []
        empty_labels = 0
        bbox_count = 0
        small_object_count = 0
        malformed_rows: list[dict[str, Any]] = []
        invalid_bbox_rows: list[dict[str, Any]] = []
        unexpected_class_rows: list[dict[str, Any]] = []
        duplicate_rows: list[dict[str, Any]] = []
        corrupt_images: list[str] = []

        for image_path in images:
            entry = {"split": split, "file": image_path.name}
            filenames[image_path.name.casefold()].append(entry)
            source_keys[_source_key(image_path)].append(entry)
            if inspect_images:
                image = cv2.imread(str(image_path))
                if image is None:
                    corrupt_images.append(image_path.name)
                    continue
                height, width = image.shape[:2]
                resolutions[f"{width}x{height}"] += 1
                image_widths.append(width)
                image_heights.append(height)
                exact, perceptual = _image_hashes(image_path, image)
                exact_hashes[exact].append(entry)
                perceptual_hashes[perceptual].append({**entry, "sha256": exact})

        for label_path in labels:
            lines = label_path.read_text(encoding="utf-8-sig").splitlines()
            non_empty = [(number, line.strip()) for number, line in enumerate(lines, start=1) if line.strip()]
            if not non_empty:
                empty_labels += 1
                continue
            classes_in_image: set[int] = set()
            seen: set[tuple[float, ...]] = set()
            for line_number, line in non_empty:
                parts = line.split()
                try:
                    numeric = tuple(float(value) for value in parts)
                except ValueError:
                    numeric = ()
                if numeric and numeric in seen:
                    duplicate_rows.append({"file": label_path.name, "line": line_number, "value": line})
                if numeric:
                    seen.add(numeric)
                if len(parts) != 5:
                    malformed_rows.append(
                        {"file": label_path.name, "line": line_number, "reason": f"expected 5 values, got {len(parts)}", "value": line}
                    )
                    continue
                try:
                    raw_values = [float(value) for value in parts]
                except ValueError:
                    malformed_rows.append(
                        {"file": label_path.name, "line": line_number, "reason": "non-numeric value", "value": line}
                    )
                    continue
                if not all(math.isfinite(value) for value in raw_values) or not raw_values[0].is_integer():
                    malformed_rows.append(
                        {"file": label_path.name, "line": line_number, "reason": "non-finite value or non-integer class", "value": line}
                    )
                    continue
                class_id = int(raw_values[0])
                bbox_count += 1
                class_bbox_counts[class_id] += 1
                classes_in_image.add(class_id)
                if class_id not in names:
                    unexpected_class_rows.append(
                        {"file": label_path.name, "line": line_number, "class_id": class_id, "value": line}
                    )
                    continue
                try:
                    _parsed_class, (_x, _y, width, height) = parse_yolo_label_line(line, class_count=len(names))
                    if width * height < 0.01:
                        small_object_count += 1
                except DataValidationError as exc:
                    invalid_bbox_rows.append(
                        {"file": label_path.name, "line": line_number, "class_id": class_id, "reason": str(exc), "value": line}
                    )
            class_image_counts.update(classes_in_image)

        split_report = {
            "raw_directory": raw_name,
            "image_count": len(images),
            "label_file_count": len(labels),
            "bbox_count": bbox_count,
            "class_ids": sorted(class_bbox_counts),
            "class_bbox_counts": dict(sorted(class_bbox_counts.items())),
            "class_image_counts": dict(sorted(class_image_counts.items())),
            "empty_label_files": empty_labels,
            "missing_label_count": len(missing_labels),
            "missing_labels": missing_labels[:100],
            "orphan_label_count": len(orphan_labels),
            "orphan_labels": orphan_labels[:100],
            "duplicate_image_stem_count": duplicate_image_stems,
            "duplicate_label_stem_count": duplicate_label_stems,
            "duplicate_annotation_count": len(duplicate_rows),
            "duplicate_annotations": duplicate_rows[:100],
            "malformed_row_count": len(malformed_rows),
            "malformed_rows": malformed_rows[:100],
            "unexpected_class_count": len(unexpected_class_rows),
            "unexpected_class_rows": unexpected_class_rows[:100],
            "invalid_bbox_count": len(invalid_bbox_rows),
            "invalid_bbox_rows": invalid_bbox_rows[:100],
            "corrupt_image_count": len(corrupt_images),
            "corrupt_images": corrupt_images[:100],
            "resolution_counts": dict(resolutions.most_common()),
            "resolution_summary": {
                "unique_sizes": len(resolutions),
                "min_width": min(image_widths) if image_widths else None,
                "max_width": max(image_widths) if image_widths else None,
                "median_width": float(np.median(image_widths)) if image_widths else None,
                "min_height": min(image_heights) if image_heights else None,
                "max_height": max(image_heights) if image_heights else None,
                "median_height": float(np.median(image_heights)) if image_heights else None,
            },
            "small_object_count_area_below_1_percent": small_object_count,
        }
        split_reports[split] = split_report
        all_class_counts.update(class_bbox_counts)
        all_image_class_counts.update(class_image_counts)
        all_issues.update(
            {
                "missing_labels": len(missing_labels),
                "orphan_labels": len(orphan_labels),
                "duplicate_annotations": len(duplicate_rows),
                "malformed_rows": len(malformed_rows),
                "unexpected_classes": len(unexpected_class_rows),
                "invalid_bboxes": len(invalid_bbox_rows),
                "corrupt_images": len(corrupt_images),
            }
        )

    exact_groups = _cross_split_groups(exact_hashes)
    filename_groups = _cross_split_groups(filenames)
    source_groups = _cross_split_groups(source_keys)
    perceptual_groups_all = _cross_split_groups(perceptual_hashes)
    perceptual_groups = []
    for group in perceptual_groups_all:
        if len({entry.get("sha256") for entry in group["files"]}) > 1:
            perceptual_groups.append(group)

    observed = set(all_class_counts)
    numeric_ids = set(range(0, 5))
    named_ids = set(range(5, 10))
    if observed & numeric_ids and observed & named_ids:
        mapping_case = "B"
        mapping_status = "REVIEW_REQUIRED"
        mapping_reason = "Both raw ID groups 0-4 and 5-9 occur in real annotations; automatic 5-class remapping is unsafe."
    elif observed and observed <= named_ids:
        mapping_case = "A"
        mapping_status = "VISUAL_CONFIRMATION_REQUIRED"
        mapping_reason = "Only IDs 5-9 occur; 5-to-0 remapping is a candidate but still requires visual confirmation."
    elif observed and observed <= numeric_ids:
        mapping_case = "C"
        mapping_status = "BLOCKED"
        mapping_reason = "Only numeric-name IDs 0-4 occur; their semantics cannot be inferred from order."
    else:
        mapping_case = "UNKNOWN"
        mapping_status = "BLOCKED"
        mapping_reason = "Observed class IDs do not match one of the expected cases."

    class_table = []
    for class_id, class_name in names.items():
        row = {"class_id": class_id, "class_name": class_name}
        for split in RAW_SPLITS:
            row[f"{split}_bbox"] = int(split_reports[split]["class_bbox_counts"].get(class_id, 0))
            row[f"{split}_images"] = int(split_reports[split]["class_image_counts"].get(class_id, 0))
        row["total_bbox"] = int(all_class_counts.get(class_id, 0))
        row["total_images"] = int(all_image_class_counts.get(class_id, 0))
        class_table.append(row)

    configured_paths_valid = all(item["exists"] for item in config["configured_paths"].values())
    content_error_count = sum(all_issues.values())
    nonzero_class_counts = [count for count in all_class_counts.values() if count > 0]
    status = "ERROR" if content_error_count or not configured_paths_valid else "WARNING" if exact_groups or source_groups or perceptual_groups else "OK"
    report = {
        "schema_version": 1,
        "status": status,
        "dataset": "Roboflow Helmet v4",
        "dataset_root": str(root.resolve()),
        "source": config["roboflow"],
        "data_yaml": {
            "path": config["path"],
            "nc": config["nc"],
            "names": config["names"],
            "configured_paths": config["configured_paths"],
            "all_configured_paths_exist": configured_paths_valid,
        },
        "totals": {
            "images": sum(item["image_count"] for item in split_reports.values()),
            "label_files": sum(item["label_file_count"] for item in split_reports.values()),
            "bboxes": sum(item["bbox_count"] for item in split_reports.values()),
            "class_bbox_counts": dict(sorted(all_class_counts.items())),
            "class_image_counts": dict(sorted(all_image_class_counts.items())),
            "issue_counts": dict(all_issues),
            "class_imbalance": {
                "largest_class_count": max(nonzero_class_counts) if nonzero_class_counts else 0,
                "smallest_nonzero_class_count": min(nonzero_class_counts) if nonzero_class_counts else 0,
                "largest_to_smallest_ratio": (
                    max(nonzero_class_counts) / min(nonzero_class_counts) if nonzero_class_counts else None
                ),
            },
        },
        "splits": split_reports,
        "class_table": class_table,
        "mapping_decision": {
            "case": mapping_case,
            "status": mapping_status,
            "normalization_allowed": False,
            "reason": mapping_reason,
            "observed_class_ids": sorted(observed),
            "numeric_name_ids_0_to_4_present": sorted(observed & numeric_ids),
            "named_ids_5_to_9_present": sorted(observed & named_ids),
        },
        "leakage_checks": {
            "exact_filename_cross_split_group_count": len(filename_groups),
            "exact_filename_cross_split_groups": filename_groups[:200],
            "exact_content_cross_split_group_count": len(exact_groups),
            "exact_content_cross_split_groups": exact_groups[:200],
            "roboflow_source_key_cross_split_group_count": len(source_groups),
            "roboflow_source_key_cross_split_groups": source_groups[:200],
            "perceptual_hash_cross_split_candidate_count": len(perceptual_groups),
            "perceptual_hash_cross_split_candidates": perceptual_groups[:200],
            "near_duplicate_method": "64-bit difference hash equality; candidates require manual confirmation",
        },
        "quality_limits": {
            "occlusion": "UNVERIFIED_AUTOMATICALLY; review previews manually",
            "wrong_semantic_class": "UNVERIFIED_AUTOMATICALLY; especially raw classes named 0-4",
            "source_provenance": "Roboflow export metadata does not establish capture-group independence",
        },
        "fingerprints": {
            "data_yaml_sha256": file_sha256(root / "data.yaml"),
            "class_table_sha256": stable_json_sha256(class_table),
        },
    }
    return report


def write_class_table_csv(path: str | Path, report: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "class_id",
        "class_name",
        "train_bbox",
        "val_bbox",
        "test_bbox",
        "total_bbox",
        "train_images",
        "val_images",
        "test_images",
        "total_images",
    ]
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["class_table"])


def _read_valid_rows(label_path: Path, class_count: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    rows = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(parse_yolo_label_line(line, class_count=class_count))
        except DataValidationError:
            parts = line.split()
            if len(parts) == 5:
                try:
                    values = [float(value) for value in parts]
                    if values[0].is_integer() and 0 <= int(values[0]) < class_count:
                        rows.append((int(values[0]), tuple(values[1:])))  # type: ignore[arg-type]
                except ValueError:
                    pass
    return rows


def _find_image(image_dir: Path, stem: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    matches = [path for path in image_dir.glob(f"{stem}.*") if path.suffix.casefold() in IMAGE_EXTENSIONS]
    return matches[0] if len(matches) == 1 else None


def _draw_preview(
    image_path: Path,
    rows: list[tuple[int, tuple[float, float, float, float]]],
    names: dict[int, str],
    *,
    focus_class: int | None = None,
) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise DataValidationError(f"Unreadable image: {image_path}")
    height, width = image.shape[:2]
    for class_id, (xc, yc, bw, bh) in rows:
        x1 = max(0, min(width - 1, int(round((xc - bw / 2) * width))))
        y1 = max(0, min(height - 1, int(round((yc - bh / 2) * height))))
        x2 = max(0, min(width - 1, int(round((xc + bw / 2) * width))))
        y2 = max(0, min(height - 1, int(round((yc + bh / 2) * height))))
        is_focus = focus_class is None or class_id == focus_class
        color = (0, 255, 255) if is_focus and focus_class is not None else (150, 150, 150)
        if focus_class is None:
            color = ((37 * class_id) % 255, (97 * class_id + 80) % 255, (173 * class_id + 40) % 255)
        thickness = 3 if is_focus and focus_class is not None else 1
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        caption = f"{class_id}: {names[class_id]}"
        cv2.putText(image, caption, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, thickness)
    return image


def _contact_sheet(items: list[tuple[str, Path]], destination: Path) -> None:
    if not items:
        return
    tile_width, tile_height, header_height = 360, 240, 30
    tiles = []
    for caption, path in items:
        image = cv2.imread(str(path))
        if image is None:
            continue
        scale = min(tile_width / image.shape[1], tile_height / image.shape[0])
        resized = cv2.resize(image, (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))))
        tile = np.zeros((tile_height + header_height, tile_width, 3), dtype=np.uint8)
        y_offset = header_height + (tile_height - resized.shape[0]) // 2
        x_offset = (tile_width - resized.shape[1]) // 2
        tile[y_offset : y_offset + resized.shape[0], x_offset : x_offset + resized.shape[1]] = resized
        cv2.putText(tile, caption[:52], (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(tile)
    if not tiles:
        return
    columns = min(3, len(tiles))
    rows = math.ceil(len(tiles) / columns)
    blank = np.zeros_like(tiles[0])
    while len(tiles) < rows * columns:
        tiles.append(blank.copy())
    sheet = np.vstack([np.hstack(tiles[index : index + columns]) for index in range(0, len(tiles), columns)])
    cv2.imwrite(str(destination), sheet)


def render_targeted_previews(
    dataset_root: str | Path,
    output_dir: str | Path,
    *,
    per_class: int = 3,
    multi_object_per_split: int = 4,
) -> dict[str, Any]:
    root = Path(dataset_root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = load_roboflow_yaml(root / "data.yaml")
    names: dict[int, str] = config["names"]
    candidates: dict[tuple[str, int], list[tuple[tuple[int, int, str], Path, list[Any]]]] = defaultdict(list)
    multi_candidates: dict[str, list[tuple[int, Path, list[Any]]]] = defaultdict(list)

    for split, raw_name in RAW_SPLITS.items():
        image_dir = root / raw_name / "images"
        for label_path in sorted((root / raw_name / "labels").glob("*.txt"), key=lambda path: path.name.casefold()):
            rows = _read_valid_rows(label_path, len(names))
            image_path = _find_image(image_dir, label_path.stem)
            if image_path is None:
                continue
            present = sorted({class_id for class_id, _bbox in rows})
            score = (-len(present), -len(rows), image_path.name.casefold())
            for class_id in present:
                candidates[(split, class_id)].append((score, image_path, rows))
            if len(rows) >= 3:
                multi_candidates[split].append((-len(rows), image_path, rows))

    manifest_entries = []
    sheets: dict[int, list[tuple[str, Path]]] = defaultdict(list)
    used: set[tuple[str, str, str, int | None]] = set()

    def emit(category: str, split: str, image_path: Path, rows: list[Any], focus_class: int | None = None) -> None:
        key = (category, split, image_path.name, focus_class)
        if key in used:
            return
        used.add(key)
        rendered = _draw_preview(image_path, rows, names, focus_class=focus_class)
        short_hash = hashlib.sha256(f"{split}/{image_path.name}".encode("utf-8")).hexdigest()[:10]
        class_token = f"class_{focus_class}" if focus_class is not None else "multi"
        destination = output / f"{split}_{class_token}_{short_hash}.jpg"
        if not cv2.imwrite(str(destination), rendered):
            raise OSError(f"Could not write preview: {destination}")
        classes = sorted({class_id for class_id, _bbox in rows})
        entry = {
            "category": category,
            "split": split,
            "source_file": image_path.name,
            "preview_file": destination.name,
            "focus_class": focus_class,
            "classes": classes,
            "object_count": len(rows),
        }
        manifest_entries.append(entry)
        if focus_class is not None:
            sheets[focus_class].append((f"{split} | {image_path.name}", destination))

    for class_id in names:
        for split in RAW_SPLITS:
            for _score, image_path, rows in sorted(candidates[(split, class_id)])[:per_class]:
                emit("per_class", split, image_path, rows, class_id)
    for split, items in multi_candidates.items():
        for _negative_count, image_path, rows in sorted(items, key=lambda item: (item[0], item[1].name.casefold()))[:multi_object_per_split]:
            emit("multi_object", split, image_path, rows)

    contact_sheets = []
    for class_id, items in sheets.items():
        destination = output / f"contact_sheet_class_{class_id}_{names[class_id]}.jpg"
        _contact_sheet(items, destination)
        if destination.exists():
            contact_sheets.append(destination.name)

    html_lines = ["<!doctype html><meta charset='utf-8'><title>Roboflow Helmet v4 previews</title>", "<h1>Roboflow Helmet v4 targeted label previews</h1>"]
    for sheet in contact_sheets:
        html_lines.append(f"<h2>{html.escape(sheet)}</h2><img src='{html.escape(sheet)}' style='max-width:100%'>")
    (output / "index.html").write_text("\n".join(html_lines), encoding="utf-8")
    manifest = {
        "dataset_root": str(root.resolve()),
        "selection": "deterministic; each class in each split plus highest-object-count examples",
        "entries": manifest_entries,
        "contact_sheets": contact_sheets,
    }
    write_json(output / "preview_manifest.json", manifest)
    return manifest


def validate_explicit_mapping(mapping_config: dict[str, Any], observed_ids: set[int]) -> tuple[dict[int, int], dict[int, str]]:
    if mapping_config.get("mapping_verified") is not True:
        raise DataValidationError("Mapping file must contain mapping_verified: true after manual semantic review")
    raw_mapping = mapping_config.get("raw_to_final") or {}
    mapping = {int(key): int(value) for key, value in raw_mapping.items()}
    if set(mapping) != observed_ids:
        raise DataValidationError(
            f"Mapping must cover every observed class exactly; missing={sorted(observed_ids - set(mapping))}, "
            f"unexpected={sorted(set(mapping) - observed_ids)}"
        )
    raw_names = mapping_config.get("final_names") or {}
    if isinstance(raw_names, list):
        final_names = {index: str(value) for index, value in enumerate(raw_names)}
    else:
        final_names = {int(key): str(value) for key, value in raw_names.items()}
    if sorted(final_names) != list(range(len(final_names))):
        raise DataValidationError("final_names ids must be contiguous from 0")
    unknown_targets = sorted(set(mapping.values()) - set(final_names))
    if unknown_targets:
        raise DataValidationError(f"Mapping references unknown final ids: {unknown_targets}")
    if len(set(mapping.values())) < len(mapping) and mapping_config.get("allow_many_to_one") is not True:
        raise DataValidationError("Many-to-one remapping requires allow_many_to_one: true and explicit justification")
    if not str(mapping_config.get("reason", "")).strip():
        raise DataValidationError("Mapping file must document a non-empty reason")
    return mapping, final_names


def remap_label_text(text: str, mapping: dict[int, int], *, raw_class_count: int) -> tuple[str, Counter[int]]:
    output_lines = []
    counts: Counter[int] = Counter()
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        class_id, _bbox = parse_yolo_label_line(line, class_count=raw_class_count)
        if class_id not in mapping:
            raise DataValidationError(f"Line {line_number}: no mapping for raw class {class_id}")
        parts = line.split()
        final_id = mapping[class_id]
        output_lines.append(" ".join([str(final_id), *parts[1:]]))
        counts[class_id] += 1
    return "\n".join(output_lines) + ("\n" if output_lines else ""), counts


def load_correction_manifest(
    path: str | Path,
    *,
    raw_class_count: int,
    block_unresolved: bool = True,
) -> dict[str, Any]:
    """Load exact, line-addressed semantic corrections for the processed copy only."""
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle) or {}
    if manifest.get("raw_dataset_unchanged") is not True:
        raise DataValidationError("Correction manifest must declare raw_dataset_unchanged: true")
    entries = manifest.get("entries") or []
    if not isinstance(entries, list):
        raise DataValidationError("Correction manifest entries must be a list")

    by_file: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()
    unresolved: list[dict[str, Any]] = []
    approved = 0
    for position, raw_entry in enumerate(entries, start=1):
        if not isinstance(raw_entry, dict):
            raise DataValidationError(f"Correction entry {position} must be a mapping")
        entry = dict(raw_entry)
        split = str(entry.get("split", ""))
        label_filename = str(entry.get("label_filename", ""))
        try:
            line_number = int(entry.get("annotation_line"))
            old_class = int(entry.get("old_class"))
        except (TypeError, ValueError) as exc:
            raise DataValidationError(
                f"Correction entry {position} needs integer annotation_line and old_class"
            ) from exc
        if split not in RAW_SPLITS:
            raise DataValidationError(f"Correction entry {position} has unsupported split {split!r}")
        if not label_filename or Path(label_filename).name != label_filename:
            raise DataValidationError(f"Correction entry {position} has an invalid label_filename")
        if line_number < 1 or not 0 <= old_class < raw_class_count:
            raise DataValidationError(f"Correction entry {position} has an invalid line or old class")
        key = (split, label_filename, line_number)
        if key in seen:
            raise DataValidationError(f"Duplicate correction target: {split}/{label_filename}:{line_number}")
        seen.add(key)

        status = str(entry.get("approval_status", ""))
        action = str(entry.get("action", ""))
        if status == "APPROVED_FOR_PROCESSED":
            if action not in {"RELABEL_CLASS", "DELETE"}:
                raise DataValidationError(
                    f"Approved correction {split}/{label_filename}:{line_number} has unsupported action {action!r}"
                )
            if action == "RELABEL_CLASS":
                try:
                    new_class = int(entry.get("new_class"))
                except (TypeError, ValueError) as exc:
                    raise DataValidationError(
                        f"Approved relabel {split}/{label_filename}:{line_number} needs integer new_class"
                    ) from exc
                if not 0 <= new_class < raw_class_count or new_class == old_class:
                    raise DataValidationError(
                        f"Approved relabel {split}/{label_filename}:{line_number} has invalid new_class"
                    )
                entry["new_class"] = new_class
            approved += 1
            entry["annotation_line"] = line_number
            entry["old_class"] = old_class
            by_file[(split, label_filename)].append(entry)
        else:
            unresolved.append(entry)

    should_block = bool(
        (manifest.get("policy") or {}).get("unresolved_entries_block_normalization", True)
    )
    if block_unresolved and should_block and unresolved:
        statuses = Counter(str(item.get("approval_status", "MISSING")) for item in unresolved)
        detail = ", ".join(f"{key}={value}" for key, value in sorted(statuses.items()))
        raise DataValidationError(
            f"Correction manifest has {len(unresolved)} unresolved annotation(s) ({detail}); "
            "resolve them before normalization"
        )
    for items in by_file.values():
        items.sort(key=lambda item: item["annotation_line"])
    manifest["path"] = str(manifest_path.resolve())
    manifest["approved_entry_count"] = approved
    manifest["unresolved_entry_count"] = len(unresolved)
    manifest["approved_entries_by_file"] = by_file
    return manifest


def apply_corrections_to_label_text(
    text: str,
    entries: list[dict[str, Any]],
    *,
    raw_class_count: int,
    split: str,
    source_file: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Apply approved corrections while verifying the exact raw row has not drifted."""
    by_line = {int(entry["annotation_line"]): entry for entry in entries}
    lines = text.splitlines()
    missing = sorted(set(by_line) - set(range(1, len(lines) + 1)))
    if missing:
        raise DataValidationError(f"Correction targets missing line(s) in {source_file}: {missing}")
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        entry = by_line.get(line_number)
        if entry is None:
            continue
        original = line.strip()
        expected = str(entry.get("original_annotation", "")).strip()
        if expected and original != expected:
            raise DataValidationError(
                f"Correction source drift at {split}/{source_file}:{line_number}; raw row no longer matches manifest"
            )
        class_id, _bbox = parse_yolo_label_components(original, class_count=raw_class_count)
        if class_id != int(entry["old_class"]):
            raise DataValidationError(
                f"Correction old_class mismatch at {split}/{source_file}:{line_number}: "
                f"manifest={entry['old_class']}, raw={class_id}"
            )
        action = str(entry["action"])
        new_line: str | None
        new_class: int | None
        if action == "RELABEL_CLASS":
            new_class = int(entry["new_class"])
            parts = original.split()
            new_line = " ".join([str(new_class), *parts[1:]])
            lines[line_number - 1] = new_line
        elif action == "DELETE":
            new_class = None
            new_line = None
            lines[line_number - 1] = ""
        else:  # Protected by load_correction_manifest; retained as a defensive check.
            raise DataValidationError(f"Unsupported approved correction action: {action}")
        events.append(
            {
                "split": split,
                "file": source_file,
                "line": line_number,
                "action": action,
                "old_class": class_id,
                "new_class": new_class,
                "original_annotation": original,
                "processed_annotation": new_line,
                "reason": str(entry.get("reason", "")),
                "approval_status": str(entry.get("approval_status")),
            }
        )
    suffix = "\n" if text.endswith(("\n", "\r")) else ""
    return "\n".join(lines) + suffix, events


def load_bbox_policy(path: str | Path) -> dict[str, Any]:
    policy_path = Path(path)
    with policy_path.open("r", encoding="utf-8") as handle:
        policy = yaml.safe_load(handle) or {}
    if policy.get("policy_verified") is not True:
        raise DataValidationError("BBox policy must contain policy_verified: true")
    if policy.get("mode") != "clip_to_image":
        raise DataValidationError("Only bbox policy mode clip_to_image is supported")
    if policy.get("empty_box_action") != "drop_and_log":
        raise DataValidationError("BBox policy empty_box_action must be drop_and_log")
    threshold = float(policy.get("manual_review_area_loss_threshold", 0.05))
    if not 0.0 <= threshold <= 1.0:
        raise DataValidationError("manual_review_area_loss_threshold must be within [0, 1]")
    policy["manual_review_area_loss_threshold"] = threshold
    policy["path"] = str(policy_path.resolve())
    notes_value = policy.get("semantic_review_notes")
    if notes_value:
        notes_path = Path(str(notes_value))
        if not notes_path.is_absolute():
            notes_path = policy_path.parent / notes_path
        if not notes_path.is_file():
            raise DataValidationError(f"BBox semantic review notes do not exist: {notes_path}")
        with notes_path.open("r", encoding="utf-8") as handle:
            notes_config = yaml.safe_load(handle) or {}
        policy["semantic_review_notes_path"] = str(notes_path.resolve())
        policy["semantic_review_events"] = notes_config.get("bbox_events") or {}
    return policy


def _pixel_corners(corners: dict[str, float], image_size: tuple[int, int] | None) -> dict[str, float] | None:
    if image_size is None:
        return None
    width, height = image_size
    return {
        "x1": corners["x1"] * width,
        "y1": corners["y1"] * height,
        "x2": corners["x2"] * width,
        "y2": corners["y2"] * height,
    }


def remap_label_text_with_clipping(
    text: str,
    mapping: dict[int, int],
    *,
    raw_class_count: int,
    source_file: str,
    image_size: tuple[int, int] | None,
    area_loss_manual_review_threshold: float,
) -> tuple[str, Counter[int], list[dict[str, Any]], int]:
    """Remap labels and clip only rows that cross the normalized image boundary."""
    output_lines: list[str] = []
    counts: Counter[int] = Counter()
    events: list[dict[str, Any]] = []
    written = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        class_id, bbox = parse_yolo_label_components(line, class_count=raw_class_count)
        if class_id not in mapping:
            raise DataValidationError(f"Line {line_number}: no mapping for raw class {class_id}")
        counts[class_id] += 1
        try:
            parse_yolo_label_line(line, class_count=raw_class_count)
            parts = line.split()
            output_lines.append(" ".join([str(mapping[class_id]), *parts[1:]]))
            written += 1
            continue
        except DataValidationError as exc:
            if "boundary" not in str(exc):
                raise DataValidationError(f"{source_file}, line {line_number}: {exc}") from exc

        clipping = clip_yolo_bbox(bbox)
        clipping.update(
            {
                "file": source_file,
                "line": line_number,
                "raw_class_id": class_id,
                "final_class_id": mapping[class_id],
                "reason": "bbox crossed normalized image boundary; clipped through corner coordinates",
                "original_line": line,
                "image_width": image_size[0] if image_size else None,
                "image_height": image_size[1] if image_size else None,
                "original_corners_pixels": _pixel_corners(clipping["original_corners_normalized"], image_size),
                "clipped_corners_pixels": _pixel_corners(clipping["clipped_corners_normalized"], image_size),
            }
        )
        clipping["requires_manual_review"] = bool(
            clipping["dropped_empty"]
            or clipping["area_removed_fraction"] >= area_loss_manual_review_threshold
        )
        events.append(clipping)
        if clipping["dropped_empty"]:
            continue
        clipped_values = [f"{value:.12g}" for value in clipping["clipped_yolo"]]
        output_lines.append(" ".join([str(mapping[class_id]), *clipped_values]))
        written += 1
    return "\n".join(output_lines) + ("\n" if output_lines else ""), counts, events, written


def _link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def normalize_with_verified_mapping(
    dataset_root: str | Path,
    output_dir: str | Path,
    mapping_path: str | Path,
    bbox_policy_path: str | Path | None = None,
    correction_manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(dataset_root)
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory must be absent or empty: {output}")
    config = load_roboflow_yaml(root / "data.yaml")
    mapping_file = Path(mapping_path)
    with mapping_file.open("r", encoding="utf-8") as handle:
        mapping_config = yaml.safe_load(handle) or {}
    if mapping_config.get("mapping_verified") is not True:
        raise DataValidationError(
            "Normalization is locked: mapping_verified must be true after manual review"
        )
    bbox_policy = load_bbox_policy(bbox_policy_path) if bbox_policy_path is not None else None
    observed_ids: set[int] = set()
    for raw_name in RAW_SPLITS.values():
        for label_path in (root / raw_name / "labels").glob("*.txt"):
            for line in label_path.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    class_id, _bbox = parse_yolo_label_components(line, class_count=config["nc"])
                    observed_ids.add(class_id)
    correction_manifest = (
        load_correction_manifest(correction_manifest_path, raw_class_count=config["nc"])
        if correction_manifest_path is not None
        else None
    )
    if correction_manifest is not None:
        for entries in correction_manifest.get("approved_entries_by_file", {}).values():
            for entry in entries:
                if entry["action"] == "RELABEL_CLASS":
                    observed_ids.add(int(entry["new_class"]))
    mapping, final_names = validate_explicit_mapping(mapping_config, observed_ids)
    corrections_by_file = (
        correction_manifest.get("approved_entries_by_file", {}) if correction_manifest else {}
    )

    prepared_labels: list[dict[str, Any]] = []
    clipping_events: list[dict[str, Any]] = []
    correction_events: list[dict[str, Any]] = []
    source_raw_counts: Counter[int] = Counter()
    raw_counts: Counter[int] = Counter()
    split_counts: dict[str, dict[str, int]] = {}
    for split, raw_name in RAW_SPLITS.items():
        images = [path for path in (root / raw_name / "images").iterdir() if path.suffix.casefold() in IMAGE_EXTENSIONS]
        labels = list((root / raw_name / "labels").glob("*.txt"))
        written_annotations = 0
        for label_path in labels:
            source_text = label_path.read_text(encoding="utf-8-sig")
            for source_line in source_text.splitlines():
                if source_line.strip():
                    source_class, _bbox = parse_yolo_label_components(
                        source_line, class_count=config["nc"]
                    )
                    source_raw_counts[source_class] += 1
            file_corrections = corrections_by_file.get((split, label_path.name), [])
            if file_corrections:
                source_text, applied = apply_corrections_to_label_text(
                    source_text,
                    file_corrections,
                    raw_class_count=config["nc"],
                    split=split,
                    source_file=label_path.name,
                )
                correction_events.extend(applied)
            events: list[dict[str, Any]] = []
            if bbox_policy is None:
                remapped, counts = remap_label_text(source_text, mapping, raw_class_count=config["nc"])
                written = sum(counts.values())
            else:
                remapped, counts, events, written = remap_label_text_with_clipping(
                    source_text,
                    mapping,
                    raw_class_count=config["nc"],
                    source_file=label_path.name,
                    image_size=None,
                    area_loss_manual_review_threshold=bbox_policy["manual_review_area_loss_threshold"],
                )
                if events:
                    image_path = _find_image(root / raw_name / "images", label_path.stem)
                    if image_path is None:
                        raise DataValidationError(f"Cannot locate image for clipped label: {label_path}")
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise DataValidationError(f"Cannot read image for clipped label: {image_path}")
                    height, width = image.shape[:2]
                    remapped, counts, events, written = remap_label_text_with_clipping(
                        source_text,
                        mapping,
                        raw_class_count=config["nc"],
                        source_file=label_path.name,
                        image_size=(width, height),
                        area_loss_manual_review_threshold=bbox_policy["manual_review_area_loss_threshold"],
                    )
                    for event in events:
                        event_key = f"{event['file']}:{event['line']}"
                        semantic_note = (bbox_policy.get("semantic_review_events") or {}).get(event_key) or {}
                        semantic_status = str(semantic_note.get("status", "PENDING_USER_REVIEW"))
                        correction_key = (split, event["file"], event["line"])
                        approved_correction_keys = {
                            (item["split"], item["file"], item["line"])
                            for item in correction_events
                        }
                        semantic_ok = semantic_status == "VISUALLY_ACCEPTABLE_FOR_CLIPPING" or (
                            semantic_status == "CORRECTION_APPROVED_FOR_PROCESSED"
                            and correction_key in approved_correction_keys
                        )
                        event.update(
                            {
                                "event_key": event_key,
                                "split": split,
                                "image_file": image_path.name,
                                "raw_class_name": config["names"][event["raw_class_id"]],
                                "final_class_name": final_names[event["final_class_id"]],
                                "semantic_review_status": semantic_status,
                                "semantic_review_note": str(semantic_note.get("note", "")),
                                "requires_manual_review_semantic": not semantic_ok,
                            }
                        )
                    clipping_events.extend(events)
            prepared_labels.append(
                {"split": split, "source": label_path, "text": remapped, "written": written}
            )
            raw_counts.update(counts)
            written_annotations += written
        split_counts[split] = {"images": len(images), "labels": len(labels), "annotations": written_annotations}

    expected_corrections = int(correction_manifest.get("approved_entry_count", 0)) if correction_manifest else 0
    if len(correction_events) != expected_corrections:
        raise DataValidationError(
            f"Applied {len(correction_events)} of {expected_corrections} approved corrections; "
            "at least one manifest filename was not found"
        )

    manual_review_events = [
        event
        for event in clipping_events
        if event["requires_manual_review"] or event.get("requires_manual_review_semantic", False)
    ]
    area_review_events = [event for event in clipping_events if event["requires_manual_review"]]
    semantic_review_events = [
        event for event in clipping_events if event.get("requires_manual_review_semantic", False)
    ]
    area_approved = bool(bbox_policy and bbox_policy.get("manual_review_approved", False))
    semantic_approved = bool(bbox_policy and bbox_policy.get("semantic_review_approved", False))
    if (area_review_events and not area_approved) or (semantic_review_events and not semantic_approved):
        raise DataValidationError(
            f"BBox clipping has {len(area_review_events)} area-loss and {len(semantic_review_events)} semantic "
            "event(s) requiring manual review; resolve them in the review notes before normalization"
        )

    transfer_modes: Counter[str] = Counter()
    for split, raw_name in RAW_SPLITS.items():
        destination_images = output / "images" / split
        destination_images.mkdir(parents=True, exist_ok=True)
        for image_path in (root / raw_name / "images").iterdir():
            if image_path.suffix.casefold() in IMAGE_EXTENSIONS:
                transfer_modes[_link_or_copy(image_path, destination_images / image_path.name)] += 1
    for item in prepared_labels:
        destination = output / "labels" / item["split"] / item["source"].name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(item["text"], encoding="utf-8", newline="\n")

    data_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(final_names),
        "names": final_names,
        "source": {
            "dataset": "Roboflow Helmet v4",
            "url": config["roboflow"].get("url"),
            "license": config["roboflow"].get("license"),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "data.yaml").open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(data_yaml, handle, sort_keys=False, allow_unicode=True)
    report = {
        "status": "COMPLETED",
        "source_root": str(root.resolve()),
        "output_root": str(output.resolve()),
        "mapping_file": str(mapping_file.resolve()),
        "mapping_reason": mapping_config["reason"],
        "raw_to_final": mapping,
        "final_names": final_names,
        "source_raw_annotation_counts": dict(sorted(source_raw_counts.items())),
        "processed_raw_annotation_counts": dict(sorted(raw_counts.items())),
        "raw_annotation_counts": dict(sorted(raw_counts.items())),
        "annotations_written": sum(raw_counts.values()),
        "split_counts": split_counts,
        "image_transfer_modes": dict(transfer_modes),
        "bbox_policy": {
            "mode": bbox_policy["mode"] if bbox_policy else "reject_out_of_bounds",
            "policy_file": bbox_policy.get("path") if bbox_policy else None,
            "clipped_annotation_count": len(clipping_events),
            "dropped_empty_count": sum(bool(event["dropped_empty"]) for event in clipping_events),
            "manual_review_count": len(manual_review_events),
            "area_review_count": len(area_review_events),
            "semantic_review_count": len(semantic_review_events),
            "max_area_removed_percent": max(
                (event["area_removed_percent"] for event in clipping_events), default=0.0
            ),
        },
        "corrections": {
            "manifest_file": correction_manifest.get("path") if correction_manifest else None,
            "applied_count": len(correction_events),
            "relabel_count": sum(event["action"] == "RELABEL_CLASS" for event in correction_events),
            "deleted_count": sum(event["action"] == "DELETE" for event in correction_events),
        },
    }
    write_json(output / "mapping_report.json", report)
    if bbox_policy is not None:
        write_json(
            output / "bbox_clipping_audit.json",
            {
                "schema_version": 1,
                "policy": bbox_policy,
                "summary": report["bbox_policy"],
                "events": clipping_events,
            },
        )
    if correction_manifest is not None:
        write_json(
            output / "annotation_correction_audit.json",
            {
                "schema_version": 1,
                "manifest_file": correction_manifest["path"],
                "summary": report["corrections"],
                "events": correction_events,
            },
        )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit, preview, or explicitly normalize a Roboflow YOLO dataset.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit_parser = subparsers.add_parser("audit")
    audit_parser.add_argument("--dataset", type=Path, required=True)
    audit_parser.add_argument("--output", type=Path, default=Path("reports/roboflow_v4_audit.json"))
    audit_parser.add_argument("--class-table", type=Path, default=Path("reports/roboflow_v4_class_table.csv"))
    audit_parser.add_argument("--skip-image-content", action="store_true")

    preview_parser = subparsers.add_parser("preview")
    preview_parser.add_argument("--dataset", type=Path, required=True)
    preview_parser.add_argument("--output", type=Path, default=Path("reports/roboflow_v4_previews"))
    preview_parser.add_argument("--per-class", type=int, default=3)
    preview_parser.add_argument("--multi-object-per-split", type=int, default=4)

    normalize_parser = subparsers.add_parser("normalize")
    normalize_parser.add_argument("--dataset", type=Path, required=True)
    normalize_parser.add_argument("--output", type=Path, default=Path("data/yolo_roboflow_v4"))
    normalize_parser.add_argument("--mapping", type=Path, required=True)
    normalize_parser.add_argument("--bbox-policy", type=Path)
    normalize_parser.add_argument("--corrections", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "audit":
            report = audit_roboflow_dataset(args.dataset, inspect_images=not args.skip_image_content)
            write_json(args.output, report)
            write_class_table_csv(args.class_table, report)
            print(
                f"Audited {report['totals']['images']} images and {report['totals']['bboxes']} bboxes; "
                f"mapping case={report['mapping_decision']['case']}, status={report['status']}"
            )
            return 1 if report["status"] == "ERROR" else 0
        if args.command == "preview":
            manifest = render_targeted_previews(
                args.dataset,
                args.output,
                per_class=args.per_class,
                multi_object_per_split=args.multi_object_per_split,
            )
            print(f"Wrote {len(manifest['entries'])} targeted previews to {args.output}")
            return 0
        report = normalize_with_verified_mapping(
            args.dataset,
            args.output,
            args.mapping,
            args.bbox_policy,
            args.corrections,
        )
        print(f"Normalized {report['annotations_written']} annotations into {args.output}")
        return 0
    except DataValidationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

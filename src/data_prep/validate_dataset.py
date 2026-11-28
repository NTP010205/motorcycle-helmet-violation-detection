from __future__ import annotations

import argparse
import math
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import yaml

from .build_dataset import parse_frame_stem
from .common import DataValidationError, read_json, write_json
from .split_dataset import SPLIT_NAMES, validate_split


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def validate_yolo_line(line: str, class_count: int) -> tuple[int, tuple[float, float, float, float]]:
    parts = line.split()
    if len(parts) != 5:
        raise DataValidationError(f"Expected 5 values, got {len(parts)}")
    try:
        class_value = float(parts[0])
        coordinates = tuple(float(value) for value in parts[1:])
    except ValueError as exc:
        raise DataValidationError("All YOLO label values must be numeric") from exc
    if not class_value.is_integer():
        raise DataValidationError(f"Class id must be an integer, got {parts[0]!r}")
    class_id = int(class_value)
    if class_id < 0 or class_id >= class_count:
        raise DataValidationError(f"Class id {class_id} is outside [0, {class_count - 1}]")
    if not all(math.isfinite(value) for value in coordinates):
        raise DataValidationError("YOLO coordinates must be finite")
    xc, yc, width, height = coordinates
    if not 0.0 <= xc <= 1.0 or not 0.0 <= yc <= 1.0:
        raise DataValidationError(f"Center must be normalized: {coordinates}")
    if not 0.0 < width <= 1.0 or not 0.0 < height <= 1.0:
        raise DataValidationError(f"Width/height must be in (0, 1]: {coordinates}")
    tolerance = 1e-6
    if xc - width / 2 < -tolerance or xc + width / 2 > 1 + tolerance:
        raise DataValidationError(f"Box exceeds horizontal image bounds: {coordinates}")
    if yc - height / 2 < -tolerance or yc + height / 2 > 1 + tolerance:
        raise DataValidationError(f"Box exceeds vertical image bounds: {coordinates}")
    return class_id, coordinates  # type: ignore[return-value]


def validate_dataset(
    dataset_dir: str | Path,
    *,
    split_manifest: str | Path | None = None,
    conversion_report: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(dataset_dir)
    data_yaml_path = root / "data.yaml"
    if not data_yaml_path.exists():
        raise DataValidationError(f"Missing dataset YAML: {data_yaml_path}")
    with data_yaml_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    names = {int(key): str(value) for key, value in (config.get("names") or {}).items()}
    if sorted(names) != list(range(len(names))):
        raise DataValidationError(f"Invalid class mapping in {data_yaml_path}")

    messages: list[dict[str, Any]] = []
    statistics: dict[str, Any] = {
        "images": {},
        "labels": {},
        "empty_labels": {},
        "objects_by_class": {},
    }
    global_names: set[str] = set()
    all_annotations = 0
    for split in SPLIT_NAMES:
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            messages.append({"level": "ERROR", "code": "MISSING_DIRECTORY", "split": split})
            continue
        images = sorted(path for path in image_dir.iterdir() if path.suffix.casefold() in IMAGE_EXTENSIONS)
        labels = sorted(label_dir.glob("*.txt"))
        statistics["images"][split] = len(images)
        statistics["labels"][split] = len(labels)
        empty_count = 0
        class_counts: Counter[int] = Counter()
        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        for image in images:
            normalized_name = image.name.casefold()
            if normalized_name in global_names:
                messages.append({"level": "ERROR", "code": "DUPLICATE_FILENAME", "path": str(image)})
            global_names.add(normalized_name)
            if cv2.imread(str(image)) is None:
                messages.append({"level": "ERROR", "code": "UNREADABLE_IMAGE", "path": str(image)})
        for missing in sorted(image_stems - label_stems):
            messages.append({"level": "ERROR", "code": "MISSING_LABEL", "split": split, "stem": missing})
        for orphan in sorted(label_stems - image_stems):
            messages.append({"level": "ERROR", "code": "ORPHAN_LABEL", "split": split, "stem": orphan})
        for label in labels:
            try:
                lines = label.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError) as exc:
                messages.append({"level": "ERROR", "code": "UNREADABLE_LABEL", "path": str(label), "reason": str(exc)})
                continue
            non_empty = [line for line in lines if line.strip()]
            if not non_empty:
                empty_count += 1
                continue
            seen_lines: set[str] = set()
            for line_number, line in enumerate(non_empty, start=1):
                if line in seen_lines:
                    messages.append({"level": "WARNING", "code": "DUPLICATE_LABEL_ROW", "path": str(label), "line": line_number})
                seen_lines.add(line)
                try:
                    class_id, _coordinates = validate_yolo_line(line, len(names))
                    class_counts[class_id] += 1
                    all_annotations += 1
                except DataValidationError as exc:
                    messages.append({"level": "ERROR", "code": "INVALID_LABEL", "path": str(label), "line": line_number, "reason": str(exc)})
        statistics["empty_labels"][split] = empty_count
        if empty_count:
            messages.append({"level": "INFO", "code": "EMPTY_LABEL_FILES", "split": split, "count": empty_count})
        statistics["objects_by_class"][split] = {
            names[class_id]: class_counts.get(class_id, 0) for class_id in names
        }
        messages.append({"level": "INFO", "code": "SPLIT_COUNTS", "split": split, "images": len(images), "objects": sum(class_counts.values())})

    if split_manifest:
        try:
            payload = read_json(split_manifest)
            if payload.get("status") != "READY":
                raise DataValidationError(
                    f"Split manifest status is {payload.get('status')!r}, expected 'READY'"
                )
            splits = {name: [int(value) for value in payload.get(name, [])] for name in SPLIT_NAMES}
            validate_split(splits)
            expected_split = {video_id: split for split, ids in splits.items() for video_id in ids}
            for actual_split in SPLIT_NAMES:
                image_dir = root / "images" / actual_split
                if not image_dir.is_dir():
                    continue
                for image in image_dir.iterdir():
                    if image.suffix.casefold() not in IMAGE_EXTENSIONS:
                        continue
                    try:
                        video_id, _frame = parse_frame_stem(image.stem)
                    except DataValidationError as exc:
                        messages.append({"level": "ERROR", "code": "INVALID_FRAME_NAME", "path": str(image), "reason": str(exc)})
                        continue
                    if expected_split.get(video_id) != actual_split:
                        messages.append(
                            {
                                "level": "ERROR",
                                "code": "WRONG_SPLIT",
                                "path": str(image),
                                "expected": expected_split.get(video_id),
                                "actual": actual_split,
                            }
                        )
        except (DataValidationError, OSError, ValueError) as exc:
            messages.append({"level": "ERROR", "code": "INVALID_SPLIT_MANIFEST", "reason": str(exc)})
    if conversion_report:
        conversion = read_json(conversion_report)
        expected = int(conversion.get("written_annotations", -1))
        if expected >= 0 and expected != all_annotations:
            messages.append({"level": "ERROR", "code": "ANNOTATION_COUNT_MISMATCH", "before_build": expected, "after_build": all_annotations})

    error_count = sum(message["level"] == "ERROR" for message in messages)
    warning_count = sum(message["level"] == "WARNING" for message in messages)
    return {
        "status": "ERROR" if error_count else "OK",
        "error_count": error_count,
        "warning_count": warning_count,
        "class_names": names,
        "annotation_count": all_annotations,
        "statistics": statistics,
        "messages": messages,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a built YOLO dataset before training.")
    parser.add_argument("--dataset", type=Path, default=Path("data/yolo_roboflow_v4"))
    parser.add_argument("--splits", type=Path, help="Optional legacy video split manifest")
    parser.add_argument("--conversion-report", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/dataset_validation.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = validate_dataset(
        args.dataset,
        split_manifest=args.splits,
        conversion_report=args.conversion_report,
    )
    write_json(args.output, report)
    print(f"Dataset validation: {report['status']} ({report['error_count']} errors, {report['warning_count']} warnings)")
    print(f"Report: {args.output}")
    return 1 if report["error_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())


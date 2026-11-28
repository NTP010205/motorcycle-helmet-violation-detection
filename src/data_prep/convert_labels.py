from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2

from .common import (
    Annotation,
    DataValidationError,
    load_class_profile,
    parse_annotation_file,
    read_json,
    write_json,
)


def bbox_to_yolo(
    bb_left: float,
    bb_top: float,
    bb_width: float,
    bb_height: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    values = (bb_left, bb_top, bb_width, bb_height)
    if not all(math.isfinite(value) for value in values):
        raise DataValidationError("Bounding-box values must be finite")
    if image_width <= 0 or image_height <= 0:
        raise DataValidationError("Image dimensions must be positive")
    if bb_width <= 0 or bb_height <= 0:
        raise DataValidationError("Bounding-box width and height must be positive")

    x1 = max(0.0, min(bb_left, float(image_width)))
    y1 = max(0.0, min(bb_top, float(image_height)))
    x2 = max(0.0, min(bb_left + bb_width, float(image_width)))
    y2 = max(0.0, min(bb_top + bb_height, float(image_height)))
    if x2 <= x1 or y2 <= y1:
        raise DataValidationError("Bounding box has no area after clipping to image bounds")

    result = (
        ((x1 + x2) / 2.0) / image_width,
        ((y1 + y2) / 2.0) / image_height,
        (x2 - x1) / image_width,
        (y2 - y1) / image_height,
    )
    if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in result):
        raise DataValidationError(f"Invalid normalized bounding box: {result}")
    if result[2] <= 0.0 or result[3] <= 0.0:
        raise DataValidationError(f"Normalized width/height must be positive: {result}")
    return result


def frame_stem(video_id: int, frame: int) -> str:
    if video_id < 1 or frame < 1:
        raise DataValidationError("Video and frame indexes must start at 1")
    return f"video_{video_id:03d}_frame_{frame:06d}"


def _find_frame(frames_dir: Path, video_id: int, frame: int) -> Path:
    stem = frame_stem(video_id, frame)
    candidates = [path for path in frames_dir.glob(f"{stem}.*") if path.suffix.casefold() in {".jpg", ".jpeg", ".png"}]
    if len(candidates) != 1:
        raise DataValidationError(f"Expected exactly one image for {stem}, found {len(candidates)}")
    return candidates[0]


def convert_annotations(
    annotations: list[Annotation],
    frames_dir: str | Path,
    output_dir: str | Path,
    class_config: str | Path,
    *,
    profile_name: str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    profile = load_class_profile(class_config, profile_name)
    frames_root = Path(frames_dir)
    labels_root = Path(output_dir)
    labels_root.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[int, int], list[Annotation]] = defaultdict(list)
    for annotation in annotations:
        grouped[(annotation.video_id, annotation.frame)].append(annotation)

    report: dict[str, Any] = {
        "profile": profile.name,
        "input_annotations": len(annotations),
        "written_annotations": 0,
        "skipped_annotations": 0,
        "clipped_annotations": 0,
        "clipped_rows": [],
        "errors": [],
        "label_files": 0,
    }
    for (video_id, frame), rows in sorted(grouped.items()):
        try:
            image_path = _find_frame(frames_root, video_id, frame)
            image = cv2.imread(str(image_path))
            if image is None:
                raise DataValidationError(f"Unreadable image: {image_path}")
            height, width = image.shape[:2]
        except DataValidationError as exc:
            if strict:
                raise
            report["errors"].append({"video_id": video_id, "frame": frame, "reason": str(exc)})
            report["skipped_annotations"] += len(rows)
            continue

        output_lines: list[str] = []
        for row in rows:
            try:
                yolo_id = profile.yolo_id(row.class_id)
                needs_clipping = (
                    row.bb_left < 0
                    or row.bb_top < 0
                    or row.bb_left + row.bb_width > width
                    or row.bb_top + row.bb_height > height
                )
                xc, yc, bw, bh = bbox_to_yolo(
                    row.bb_left, row.bb_top, row.bb_width, row.bb_height, width, height
                )
                if needs_clipping:
                    report["clipped_annotations"] += 1
                    report["clipped_rows"].append(
                        {
                            "file": row.source_file,
                            "line": row.source_line,
                            "original_bbox": [row.bb_left, row.bb_top, row.bb_width, row.bb_height],
                            "image_size": [width, height],
                        }
                    )
                output_lines.append(f"{yolo_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            except DataValidationError as exc:
                if strict:
                    raise DataValidationError(
                        f"{row.source_file}:{row.source_line}: {exc}"
                    ) from exc
                report["errors"].append(
                    {"file": row.source_file, "line": row.source_line, "reason": str(exc)}
                )
                report["skipped_annotations"] += 1
                continue
        label_path = labels_root / f"{frame_stem(video_id, frame)}.txt"
        label_path.write_text("\n".join(output_lines) + ("\n" if output_lines else ""), encoding="utf-8")
        report["written_annotations"] += len(output_lines)
        report["label_files"] += 1
    if report["written_annotations"] + report["skipped_annotations"] != report["input_annotations"]:
        raise RuntimeError("Internal conversion accounting error: not all annotations were written or reported")
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert AI City annotations to YOLO labels.")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    parser.add_argument("--profile", choices=("aicity_2023_7", "aicity_2024_9"))
    parser.add_argument("--schema", help="Explicit comma-separated column order for headerless extended files")
    parser.add_argument("--skip-invalid", action="store_true", help="Report invalid rows instead of failing fast")
    parser.add_argument("--report", type=Path, default=Path("reports/conversion_report.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    annotations, parse_errors = parse_annotation_file(
        args.annotations, schema=args.schema, strict=not args.skip_invalid
    )
    report = convert_annotations(
        annotations,
        args.frames,
        args.output,
        args.classes,
        profile_name=args.profile,
        strict=not args.skip_invalid,
    )
    report["parse_errors"] = parse_errors
    write_json(args.report, report)
    print(f"Converted {report['written_annotations']} annotations into {report['label_files']} label files")
    if report["errors"] or parse_errors:
        print(f"Skipped {report['skipped_annotations'] + len(parse_errors)} invalid annotations; see {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

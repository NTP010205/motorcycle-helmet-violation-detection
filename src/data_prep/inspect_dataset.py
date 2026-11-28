from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .common import (
    DataValidationError,
    build_video_manifest,
    file_sha256,
    load_class_profile,
    parse_annotation_file,
    write_json,
)


def probe_video(path: str | Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError(
            "ffprobe was not found on PATH. Install FFmpeg, reopen the shell, and verify with `ffprobe -version`."
        )
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:format=duration",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {completed.stderr.strip()}")
    payload = json.loads(completed.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {path}")
    stream = streams[0]
    duration = stream.get("duration") or (payload.get("format") or {}).get("duration")
    return {
        "codec": stream.get("codec_name"),
        "width": _optional_int(stream.get("width")),
        "height": _optional_int(stream.get("height")),
        "avg_frame_rate": stream.get("avg_frame_rate"),
        "r_frame_rate": stream.get("r_frame_rate"),
        "frame_count": _optional_int(stream.get("nb_frames")),
        "duration_s": _optional_float(duration),
    }


def _optional_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def audit_dataset(
    video_dir: str | Path,
    annotation_path: str | Path,
    *,
    schema: str | None = None,
    class_config: str | Path | None = None,
    profile_name: str | None = None,
    skip_invalid: bool = False,
    probe: bool = True,
    frames_dir: str | Path | None = None,
) -> dict[str, Any]:
    manifest = build_video_manifest(video_dir)
    if not manifest:
        raise DataValidationError(f"No supported video files found in {video_dir}")
    annotations, parse_errors = parse_annotation_file(
        annotation_path, schema=schema, strict=not skip_invalid
    )
    video_ids = {entry["video_id"] for entry in manifest}
    class_counts = Counter(annotation.class_id for annotation in annotations)
    per_video: dict[int, Counter[int]] = defaultdict(Counter)
    frames_by_video: dict[int, set[int]] = defaultdict(set)
    duplicates: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    invalid_boxes: list[dict[str, Any]] = []
    out_of_bounds_boxes: list[dict[str, Any]] = []
    missing_video_refs: list[dict[str, Any]] = []
    for annotation in annotations:
        per_video[annotation.video_id][annotation.class_id] += 1
        frames_by_video[annotation.video_id].add(annotation.frame)
        if annotation.identity() in seen:
            duplicates.append(annotation.to_dict())
        seen.add(annotation.identity())
        if annotation.bb_width <= 0 or annotation.bb_height <= 0:
            invalid_boxes.append({**annotation.to_dict(), "reason": "non-positive width or height"})
        if annotation.video_id not in video_ids:
            missing_video_refs.append(annotation.to_dict())

    declared: set[int] = set()
    selected_profile: str | None = None
    if class_config:
        profile = load_class_profile(class_config, profile_name)
        selected_profile = profile.name
        declared = set(profile.declared_original_ids)
    observed = set(class_counts)
    unknown_classes = sorted(observed - declared) if declared else []
    empty_classes = sorted(declared - observed) if declared else []

    probe_errors: list[dict[str, str]] = []
    for entry in manifest:
        entry["sha256"] = file_sha256(entry["path"])
        entry["annotation_frames"] = len(frames_by_video.get(entry["video_id"], set()))
        entry["object_count"] = sum(per_video.get(entry["video_id"], {}).values())
        entry["class_counts"] = dict(sorted(per_video.get(entry["video_id"], {}).items()))
        if probe:
            try:
                entry.update(probe_video(entry["path"]))
            except RuntimeError as exc:
                probe_errors.append({"filename": entry["filename"], "reason": str(exc)})

    manifest_by_id = {int(entry["video_id"]): entry for entry in manifest}
    for annotation in annotations:
        video = manifest_by_id.get(annotation.video_id)
        if not video or video.get("width") is None or video.get("height") is None:
            continue
        width, height = int(video["width"]), int(video["height"])
        if (
            annotation.bb_left < 0
            or annotation.bb_top < 0
            or annotation.bb_left + annotation.bb_width > width
            or annotation.bb_top + annotation.bb_height > height
        ):
            out_of_bounds_boxes.append(
                {**annotation.to_dict(), "image_width": width, "image_height": height}
            )

    missing_frame_refs: list[dict[str, Any]] = []
    frames_root = Path(frames_dir) if frames_dir else None
    for entry in manifest:
        video_id = int(entry["video_id"])
        frame_count = entry.get("frame_count")
        for frame in sorted(frames_by_video.get(video_id, set())):
            reason = None
            if frame_count is not None and frame > int(frame_count):
                reason = f"annotation frame {frame} exceeds probed frame count {frame_count}"
            if frames_root is not None:
                expected_stem = f"video_{video_id:03d}_frame_{frame:06d}"
                matches = list(frames_root.glob(f"{expected_stem}.*"))
                if not matches:
                    reason = f"extracted image is missing for {expected_stem}"
            if reason:
                missing_frame_refs.append({"video_id": video_id, "frame": frame, "reason": reason})

    first_column_count = None
    with Path(annotation_path).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if row and any(value.strip() for value in row):
                first_column_count = len(row)
                break

    report = {
        "status": (
            "ERROR"
            if missing_video_refs or missing_frame_refs or invalid_boxes or duplicates or parse_errors or unknown_classes or probe_errors
            else "WARNING"
            if out_of_bounds_boxes
            else "OK"
        ),
        "sorting_rule": "case-insensitive natural alphanumeric order by filename; video_id is 1-based position",
        "video_count": len(manifest),
        "videos": manifest,
        "annotation_file": str(Path(annotation_path).resolve()),
        "annotation_sha256": file_sha256(annotation_path),
        "annotation_count": len(annotations),
        "annotation_format": {
            "first_non_empty_row_column_count": first_column_count,
            "track_id_present": any(row.track_id is not None for row in annotations),
            "schema_source": "header_or_explicit" if first_column_count != 7 else "canonical_7_or_header",
        },
        "class_profile": selected_profile,
        "declared_classes": sorted(declared),
        "observed_classes": sorted(observed),
        "empty_classes": empty_classes,
        "unknown_classes": unknown_classes,
        "class_counts": dict(sorted(class_counts.items())),
        "duplicate_rows": duplicates,
        "duplicate_count": len(duplicates),
        "invalid_boxes": invalid_boxes,
        "invalid_box_count": len(invalid_boxes),
        "out_of_bounds_boxes": out_of_bounds_boxes,
        "out_of_bounds_box_count": len(out_of_bounds_boxes),
        "videos_without_annotations": [
            entry["video_id"] for entry in manifest if not frames_by_video.get(int(entry["video_id"]))
        ],
        "missing_video_references": missing_video_refs,
        "missing_video_reference_count": len(missing_video_refs),
        "missing_frame_references": missing_frame_refs,
        "missing_frame_reference_count": len(missing_frame_refs),
        "parse_errors": parse_errors,
        "probe_errors": probe_errors,
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit AI City Track 5 videos and annotations.")
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--schema", help="Explicit schema for a headerless non-standard annotation file")
    parser.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    parser.add_argument("--profile", choices=("aicity_2023_7", "aicity_2024_9"), required=True)
    parser.add_argument("--skip-invalid", action="store_true")
    parser.add_argument("--skip-probe", action="store_true", help="Skip ffprobe metadata (not recommended for real audit)")
    parser.add_argument("--frames", type=Path, help="Optional extracted-frame directory for reference checks")
    parser.add_argument("--output", type=Path, default=Path("reports/data_audit.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = audit_dataset(
        args.videos,
        args.annotations,
        schema=args.schema,
        class_config=args.classes,
        profile_name=args.profile,
        skip_invalid=args.skip_invalid,
        probe=not args.skip_probe,
        frames_dir=args.frames,
    )
    write_json(args.output, report)
    print(f"Audited {report['video_count']} videos and {report['annotation_count']} annotations")
    print(f"Status: {report['status']}; report: {args.output}")
    return 1 if report["status"] == "ERROR" else 0


if __name__ == "__main__":
    raise SystemExit(main())


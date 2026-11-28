from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path
from typing import Any

import yaml

from .common import DataValidationError, load_class_profile, read_json, write_json
from .split_dataset import SPLIT_NAMES, validate_split


FRAME_PATTERN = re.compile(r"^video_(?P<video_id>\d+)_frame_(?P<frame>\d+)$", re.IGNORECASE)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_frame_stem(stem: str) -> tuple[int, int]:
    match = FRAME_PATTERN.fullmatch(stem)
    if not match:
        raise DataValidationError(
            f"Frame {stem!r} does not match video_<id>_frame_<1-based-frame>"
        )
    video_id = int(match.group("video_id"))
    frame = int(match.group("frame"))
    if video_id < 1 or frame < 1:
        raise DataValidationError(f"Frame indexes must start at 1: {stem}")
    return video_id, frame


def _transfer(source: Path, destination: Path, mode: str) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(source, destination)
        return "copy"
    if mode == "hardlink":
        os.link(source, destination)
        return "hardlink"
    if mode == "symlink":
        destination.symlink_to(source.resolve())
        return "symlink"
    if mode != "auto":
        raise DataValidationError(f"Unsupported transfer mode: {mode}")
    for candidate in ("hardlink", "symlink", "copy"):
        try:
            return _transfer(source, destination, candidate)
        except OSError:
            if destination.exists() or destination.is_symlink():
                destination.unlink()
    raise RuntimeError(f"Could not transfer {source} to {destination}")


def _prepare_destination(output: Path, overwrite: bool) -> None:
    generated = [output / kind / split for kind in ("images", "labels") for split in SPLIT_NAMES]
    non_empty = [path for path in generated if path.exists() and any(path.iterdir())]
    if non_empty and not overwrite:
        raise FileExistsError(
            f"Generated dataset directories are not empty: {non_empty}. Use --overwrite to rebuild them."
        )
    if overwrite:
        for path in generated:
            if path.exists():
                shutil.rmtree(path)
    for path in generated:
        path.mkdir(parents=True, exist_ok=True)


def build_dataset(
    frames_dir: str | Path,
    labels_dir: str | Path,
    split_manifest: str | Path,
    output_dir: str | Path,
    class_config: str | Path,
    *,
    profile_name: str | None = None,
    mode: str = "auto",
    overwrite: bool = False,
) -> dict[str, Any]:
    frames_root = Path(frames_dir)
    labels_root = Path(labels_dir)
    output = Path(output_dir)
    profile = load_class_profile(class_config, profile_name)
    split_payload = read_json(split_manifest)
    if split_payload.get("status") != "READY":
        raise DataValidationError(
            f"Split manifest status is {split_payload.get('status')!r}, expected 'READY'"
        )
    splits = {name: [int(value) for value in split_payload.get(name, [])] for name in SPLIT_NAMES}
    validate_split(splits)
    split_for_video = {video_id: name for name, values in splits.items() for video_id in values}
    if not split_for_video:
        raise DataValidationError("Split manifest contains no videos")

    frames = sorted(
        (path for path in frames_root.iterdir() if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS),
        key=lambda path: path.name.casefold(),
    )
    if not frames:
        raise DataValidationError(f"No images found in {frames_root}")
    frame_stems = [path.stem.casefold() for path in frames]
    if len(frame_stems) != len(set(frame_stems)):
        raise DataValidationError("Two or more frame images share the same stem")
    frame_stem_set = set(frame_stems)
    source_labels = [path for path in labels_root.glob("*.txt") if path.is_file()]
    orphan_labels = sorted(path.name for path in source_labels if path.stem.casefold() not in frame_stem_set)
    if orphan_labels:
        raise DataValidationError(f"Labels without matching frames: {orphan_labels[:20]}")
    estimated_bytes = sum(path.stat().st_size for path in frames)
    if mode == "copy":
        free = shutil.disk_usage(output.parent if output.parent.exists() else Path.cwd()).free
        if free < int(estimated_bytes * 1.1):
            raise OSError(f"Insufficient free space for copy mode: need about {estimated_bytes}, have {free}")

    _prepare_destination(output, overwrite)
    report: dict[str, Any] = {
        "profile": profile.name,
        "mode_requested": mode,
        "transfer_modes_used": {},
        "image_counts": {name: 0 for name in SPLIT_NAMES},
        "label_counts": {name: 0 for name in SPLIT_NAMES},
        "empty_label_counts": {name: 0 for name in SPLIT_NAMES},
        "annotation_count": 0,
    }
    used_names: set[str] = set()
    transfer_modes: dict[str, int] = {}
    for image in frames:
        video_id, _frame = parse_frame_stem(image.stem)
        if video_id not in split_for_video:
            raise DataValidationError(f"Frame {image.name} belongs to video {video_id}, absent from split manifest")
        if image.name.casefold() in used_names:
            raise DataValidationError(f"Duplicate image filename: {image.name}")
        used_names.add(image.name.casefold())
        split = split_for_video[video_id]
        image_destination = output / "images" / split / image.name
        used_mode = _transfer(image, image_destination, mode)
        transfer_modes[used_mode] = transfer_modes.get(used_mode, 0) + 1
        report["image_counts"][split] += 1

        source_label = labels_root / f"{image.stem}.txt"
        label_destination = output / "labels" / split / f"{image.stem}.txt"
        if source_label.exists():
            shutil.copy2(source_label, label_destination)
            text = source_label.read_text(encoding="utf-8")
            report["annotation_count"] += sum(1 for line in text.splitlines() if line.strip())
            if not text.strip():
                report["empty_label_counts"][split] += 1
        else:
            label_destination.touch()
            report["empty_label_counts"][split] += 1
        report["label_counts"][split] += 1

    report["transfer_modes_used"] = transfer_modes
    data_yaml = {
        "path": str(output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": profile.names,
    }
    with (output / "data.yaml").open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(data_yaml, handle, sort_keys=False, allow_unicode=True)
    write_json(output / "build_report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a split Ultralytics YOLO dataset.")
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--output", type=Path, default=Path("data/yolo"))
    parser.add_argument("--classes", type=Path, default=Path("configs/classes.yaml"))
    parser.add_argument("--profile", choices=("aicity_2023_7", "aicity_2024_9"))
    parser.add_argument("--mode", choices=("auto", "copy", "hardlink", "symlink"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_dataset(
        args.frames,
        args.labels,
        args.splits,
        args.output,
        args.classes,
        profile_name=args.profile,
        mode=args.mode,
        overwrite=args.overwrite,
    )
    print(f"Built YOLO dataset in {args.output}: {report['image_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


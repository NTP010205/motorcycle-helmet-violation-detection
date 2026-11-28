from __future__ import annotations

import argparse
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .common import DataValidationError, build_video_manifest, write_json


def _ffprobe_frame_count(video: Path) -> int | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    completed = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(video),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        return None
    try:
        return int(completed.stdout.strip())
    except ValueError:
        return None


def extract_video(
    video: str | Path,
    output_dir: str | Path,
    video_id: int,
    *,
    overwrite: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install FFmpeg, reopen the shell, and verify with `ffmpeg -version`."
        )
    source = Path(video)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    pattern = destination / f"video_{video_id:03d}_frame_%06d.jpg"
    existing = sorted(destination.glob(f"video_{video_id:03d}_frame_*.jpg"))
    if existing and not overwrite:
        raise FileExistsError(
            f"Found {len(existing)} existing frames for video {video_id}; use --overwrite to replace them"
        )
    if overwrite:
        for path in existing:
            path.unlink()

    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source), "-map", "0:v:0"]
    if limit is not None:
        if limit < 1:
            raise DataValidationError("--limit must be positive")
        command.extend(["-frames:v", str(limit)])
    # -vsync 0 is supported by widely deployed FFmpeg versions and avoids timestamp-driven frame duplication/drop.
    command.extend(["-vsync", "0", "-start_number", "1", "-q:v", "2", str(pattern)])
    completed = subprocess.run(command, check=False, capture_output=True, text=True, encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {source}: {completed.stderr.strip()}")
    outputs = sorted(destination.glob(f"video_{video_id:03d}_frame_*.jpg"))
    expected = min(_ffprobe_frame_count(source) or len(outputs), limit) if limit else _ffprobe_frame_count(source)
    if expected is not None and len(outputs) != expected:
        raise RuntimeError(
            f"Frame count mismatch for {source.name}: ffprobe={expected}, extracted={len(outputs)}"
        )
    return {
        "video_id": video_id,
        "filename": source.name,
        "output_count": len(outputs),
        "expected_count": expected,
        "first_frame": outputs[0].name if outputs else None,
        "last_frame": outputs[-1].name if outputs else None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract 1-based, deterministic frames with FFmpeg.")
    parser.add_argument("--input", type=Path, required=True, help="One video file or a directory of videos")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Maximum frames per video for a smoke test")
    parser.add_argument("--report", type=Path, default=Path("reports/frame_extraction.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise DataValidationError("--workers must be at least 1")
    if args.input.is_file():
        items = [{"video_id": 1, "filename": args.input.name, "path": str(args.input.resolve())}]
    else:
        items = build_video_manifest(args.input)
    if not items:
        raise DataValidationError(f"No videos found at {args.input}")
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                extract_video,
                item["path"],
                args.output,
                item["video_id"],
                overwrite=args.overwrite,
                limit=args.limit,
            ): item
            for item in items
        }
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: item["video_id"])
    write_json(
        args.report,
        {
            "status": "OK",
            "frame_index_origin": 1,
            "timestamp_sync": "ffmpeg -vsync 0; no output FPS conversion",
            "videos": results,
        },
    )
    print(f"Extracted {sum(item['output_count'] for item in results)} frames from {len(results)} videos")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


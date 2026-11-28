from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

from src.detector.detect import FIVE_CLASS_NAMES


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_checkpoint(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    model = YOLO(str(path))
    names = {int(key): str(value) for key, value in model.names.items()}
    if model.task != "detect":
        raise ValueError(f"Expected detect checkpoint, got task={model.task!r}")
    if names != FIVE_CLASS_NAMES:
        raise ValueError(f"Checkpoint names mismatch: {names}")
    return {
        "status": "PASS",
        "model_status": "EXPERIMENTAL_MODEL_PRODUCTION_NOT_READY",
        "checkpoint": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "task": model.task,
        "class_count": len(names),
        "names": names,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect the TV1 experimental checkpoint.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = inspect_checkpoint(args.checkpoint)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

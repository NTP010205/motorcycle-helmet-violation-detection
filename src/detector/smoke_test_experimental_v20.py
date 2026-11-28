from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np

from src.detector.detect import FIVE_CLASS_NAMES, HelmetDetector, detect


EXPECTED_FIELDS = {"label", "conf", "x1", "y1", "x2", "y2"}


def run_smoke(image_path: Path) -> dict:
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(f"OpenCV could not decode image: {image_path}")
    original = frame.copy()
    detections = detect(frame, conf=0.25)
    if not np.array_equal(frame, original):
        raise AssertionError("detect() modified the caller's BGR frame")
    for detection in detections:
        if set(detection) != EXPECTED_FIELDS:
            raise AssertionError(f"Unexpected output fields: {sorted(detection)}")
        if detection["label"] not in FIVE_CLASS_NAMES.values():
            raise AssertionError(f"Unexpected label: {detection['label']}")
        numeric = [detection[key] for key in ("conf", "x1", "y1", "x2", "y2")]
        if not all(isinstance(value, float) and math.isfinite(value) for value in numeric):
            raise AssertionError(f"Non-finite/non-float output: {detection}")

    empty_detections = detect(np.zeros((64, 64, 3), dtype=np.uint8), conf=1.0)
    if empty_detections != []:
        raise AssertionError(f"Expected no detections at conf=1.0, got {empty_detections}")

    invalid_frame_error = None
    try:
        detect(np.zeros((64, 64), dtype=np.uint8))
    except ValueError as exc:
        invalid_frame_error = str(exc)
    if not invalid_frame_error:
        raise AssertionError("Invalid grayscale frame did not raise ValueError")

    missing_checkpoint_error = None
    with tempfile.TemporaryDirectory() as directory:
        missing = Path(directory) / "missing.pt"
        try:
            HelmetDetector(weights=missing, class_names=FIVE_CLASS_NAMES)
        except FileNotFoundError as exc:
            missing_checkpoint_error = str(exc)
    if not missing_checkpoint_error:
        raise AssertionError("Missing checkpoint did not raise FileNotFoundError")

    return {
        "status": "PASS",
        "model_status": "EXPERIMENTAL_MODEL_PRODUCTION_NOT_READY",
        "input": {"path": str(image_path), "shape_bgr": list(frame.shape), "dtype": str(frame.dtype)},
        "real_inference": {
            "conf": 0.25,
            "detection_count": len(detections),
            "detections": detections,
            "output_fields": sorted(EXPECTED_FIELDS),
            "input_frame_preserved": True,
        },
        "no_detection_case": {"conf": 1.0, "result": empty_detections},
        "invalid_frame_case": {"exception": "ValueError", "message": invalid_frame_error},
        "missing_checkpoint_case": {
            "exception": "FileNotFoundError",
            "message": missing_checkpoint_error,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the real TV1 V20 checkpoint.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run_smoke(args.image)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

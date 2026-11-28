from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from src.detector.detect import detect


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the real TV1 experimental YOLOv8m checkpoint on one image."
    )
    parser.add_argument("image", type=Path, help="Input image read by OpenCV as BGR")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    frame = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if frame is None:
        raise FileNotFoundError(f"OpenCV could not decode image: {args.image}")
    detections = detect(frame, conf=args.conf)
    payload = {
        "status": "EXPERIMENTAL_MODEL_PRODUCTION_NOT_READY",
        "image": str(args.image),
        "shape_bgr": list(frame.shape),
        "conf_threshold": args.conf,
        "detections": detections,
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import math
import platform
import time
from pathlib import Path
from typing import Any

import cv2

from src.data_prep.common import DataValidationError, write_json


def _sync_cuda(torch_module: Any, device: str | None) -> None:
    if torch_module.cuda.is_available() and (device is None or str(device).lower() != "cpu"):
        torch_module.cuda.synchronize()


def benchmark(model: Any, images_dir: Path, *, imgsz: int, conf: float, device: str | None, warmup: int, iterations: int) -> dict[str, Any]:
    images = sorted(
        path for path in images_dir.iterdir() if path.suffix.casefold() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    if not images:
        raise DataValidationError(f"No benchmark images found in {images_dir}")
    frames = []
    for path in images[: max(warmup, iterations)]:
        frame = cv2.imread(str(path))
        if frame is None:
            raise DataValidationError(f"Unreadable benchmark image: {path}")
        frames.append(frame)
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for detector benchmarking") from exc
    kwargs = {"imgsz": imgsz, "conf": conf, "verbose": False}
    if device is not None:
        kwargs["device"] = device
    for index in range(warmup):
        model.predict(source=frames[index % len(frames)], **kwargs)
    _sync_cuda(torch, device)
    elapsed: list[float] = []
    for index in range(iterations):
        frame = frames[index % len(frames)]
        _sync_cuda(torch, device)
        start = time.perf_counter()
        model.predict(source=frame, **kwargs)
        _sync_cuda(torch, device)
        elapsed.append((time.perf_counter() - start) * 1000.0)
    mean_ms = sum(elapsed) / len(elapsed)
    return {
        "latency_ms_per_frame": mean_ms,
        "fps": 1000.0 / mean_ms if mean_ms > 0 else math.inf,
        "frames_measured": iterations,
        "warmup_frames": warmup,
        "timing_scope": "host image already decoded; includes Ultralytics preprocessing, inference, NMS/postprocessing, and CUDA synchronization",
    }


def evaluate(
    weights: Path,
    data_yaml: Path,
    benchmark_dir: Path,
    *,
    imgsz: int,
    device: str | None,
    conf: float,
    warmup: int,
    iterations: int,
    split: str,
) -> dict[str, Any]:
    if not weights.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {weights}")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")
    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics/PyTorch are required for evaluation") from exc
    model = YOLO(str(weights))
    val_kwargs: dict[str, Any] = {"data": str(data_yaml), "split": split, "imgsz": imgsz, "plots": False}
    if device is not None:
        val_kwargs["device"] = device
    metrics = model.val(**val_kwargs)
    names = {int(key): str(value) for key, value in getattr(metrics, "names", getattr(model, "names", {})).items()}
    box = metrics.box
    ap50 = getattr(box, "ap50", [])
    evaluated_class_ids = [int(value) for value in getattr(box, "ap_class_index", range(len(ap50)))]
    per_class: dict[str, float | None] = {class_name: None for class_name in names.values()}
    for position, class_id in enumerate(evaluated_class_ids):
        if position < len(ap50):
            per_class[names.get(class_id, str(class_id))] = float(ap50[position])
    result = {
        "status": "COMPLETED",
        "model": str(weights.resolve()),
        "data": str(data_yaml.resolve()),
        "device": device or "auto",
        "imgsz": imgsz,
        "split": split,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "AP50_by_class": per_class,
        "ultralytics_version": ultralytics.__version__,
        "pytorch_version": torch.__version__,
        "python_version": platform.python_version(),
    }
    result.update(
        benchmark(
            model,
            benchmark_dir,
            imgsz=imgsz,
            conf=conf,
            device=device,
            warmup=warmup,
            iterations=iterations,
        )
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a real trained detector and benchmark multiple frames.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/yolo_roboflow_v4/data.yaml"))
    parser.add_argument("--benchmark-images", type=Path, default=Path("data/yolo_roboflow_v4/images/val"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.warmup < 1 or args.iterations < 2:
        raise DataValidationError("Use at least 1 warm-up and 2 measured frames")
    report = evaluate(
        args.weights,
        args.data,
        args.benchmark_images,
        imgsz=args.imgsz,
        device=args.device,
        conf=args.conf,
        warmup=args.warmup,
        iterations=args.iterations,
        split=args.split,
    )
    write_json(args.output, report)
    print(f"Evaluation saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

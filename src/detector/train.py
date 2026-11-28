from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import platform
import random
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.data_prep.common import DataValidationError, read_json, write_json


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def hardware_info() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"torch_available": False, "cuda_available": False, "gpus": []}
    gpus = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            gpus.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": int(properties.total_memory),
                    "capability": [int(properties.major), int(properties.minor)],
                }
            )
    return {"torch_available": True, "cuda_available": torch.cuda.is_available(), "gpus": gpus}


def load_training_config(path: str | Path, experiment: str | None = None) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    experiments = raw.pop("experiments", {}) or {}
    if experiment:
        if experiment not in experiments:
            raise DataValidationError(f"Unknown experiment {experiment!r}; choose from {sorted(experiments)}")
        raw.update(experiments[experiment] or {})
    augmentation = raw.pop("augmentation", {}) or {}
    raw.update(augmentation)
    return raw


def verify_validation_report(path: str | Path) -> None:
    report_path = Path(path)
    if not report_path.is_file():
        raise DataValidationError(
            f"Dataset validation report is missing: {report_path}. Run validate_dataset before training."
        )
    report = read_json(report_path)
    if report.get("status") != "OK" or int(report.get("error_count", 0)) != 0:
        raise DataValidationError(f"Dataset validation did not pass: {report_path}")


def _run_id(name: str) -> str:
    stamp = dt.datetime.now().astimezone().strftime("%Y%m%dT%H%M%S%z")
    return f"{name}_{stamp}"


def train(config: dict[str, Any], *, resume_checkpoint: str | Path | None = None) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics/PyTorch are not installed; install a compatible PyTorch build and requirements.txt") from exc

    seed = int(config.get("seed", 42))
    set_reproducible_seed(seed)
    resume_path = Path(resume_checkpoint) if resume_checkpoint else None
    if resume_path and not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    model_source = str(resume_path or config.pop("model", "yolov8m.pt"))
    model = YOLO(model_source)
    train_args = dict(config)
    train_args.pop("resume", None)
    train_args.pop("dataset_version", None)
    train_args.pop("split_manifest", None)
    if resume_path:
        train_args["resume"] = True
    return_value = model.train(**train_args)
    save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", ""))
    return {
        "result_type": type(return_value).__name__,
        "save_dir": str(save_dir) if str(save_dir) else None,
        "best_checkpoint": str(save_dir / "weights" / "best.pt") if save_dir else None,
        "last_checkpoint": str(save_dir / "weights" / "last.pt") if save_dir else None,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the TV1 YOLOv8m detector (does not run unless invoked).")
    parser.add_argument("--config", type=Path, default=Path("configs/detector.yaml"))
    parser.add_argument("--experiment", choices=("m640", "m960"), default="m960")
    parser.add_argument("--resume", type=Path, help="Path to last.pt; restores optimizer/scheduler/epoch")
    parser.add_argument("--validation-report", type=Path, default=Path("reports/dataset_validation.json"))
    parser.add_argument("--epochs", type=int, help="Override epochs; use 1 for an explicit smoke test")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--device")
    parser.add_argument("--metadata-dir", type=Path, default=Path("reports/experiments"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    verify_validation_report(args.validation_report)
    config = load_training_config(args.config, args.experiment)
    for key in ("epochs", "batch", "device"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    if int(config.get("epochs", 0)) < 1:
        raise DataValidationError("epochs must be positive")
    run_id = _run_id(str(config.get("name", args.experiment)))
    metadata_path = args.metadata_dir / f"{run_id}.json"
    metadata: dict[str, Any] = {
        "run_id": run_id,
        "date": dt.datetime.now().astimezone().isoformat(),
        "status": "STARTED",
        "model": config.get("model"),
        "dataset_version": config.get("dataset_version"),
        "split_manifest": config.get("split_manifest"),
        "seed": config.get("seed"),
        "imgsz": config.get("imgsz"),
        "epochs": config.get("epochs"),
        "batch_size": config.get("batch"),
        "device": config.get("device"),
        "ultralytics_version": package_version("ultralytics"),
        "pytorch_version": package_version("torch"),
        "python_version": platform.python_version(),
        "hardware": hardware_info(),
        "config": config,
        "resume_checkpoint": str(args.resume) if args.resume else None,
        "precision": None,
        "recall": None,
        "mAP50": None,
        "latency_ms": None,
        "fps": None,
        "notes": "Metrics remain null until evaluate.py runs on this run's checkpoint.",
    }
    write_json(metadata_path, metadata)
    try:
        outcome = train(dict(config), resume_checkpoint=args.resume)
        metadata.update(outcome)
        metadata["status"] = "COMPLETED"
    except Exception as exc:
        metadata["status"] = "FAILED"
        metadata["failure"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        if "out of memory" in str(exc).casefold():
            metadata["failure"]["guidance"] = "Reduce batch size first; then consider imgsz. Do not silently switch to YOLOv8n."
        write_json(metadata_path, metadata)
        raise
    write_json(metadata_path, metadata)
    print(f"Training completed; metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


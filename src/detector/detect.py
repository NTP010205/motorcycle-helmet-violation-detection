from __future__ import annotations

import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

from src.data_prep.common import DataValidationError, load_class_profile


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = Path(
    os.environ.get(
        "HELMET_DETECTOR_WEIGHTS",
        str(PROJECT_ROOT / "weights" / "det_v1_experimental_v20.pt"),
    )
)
DEFAULT_CLASSES = Path(
    os.environ.get(
        "HELMET_CLASSES_CONFIG",
        str(PROJECT_ROOT / "configs" / "classes_experimental_v20.yaml"),
    )
)
DEFAULT_PROFILE = os.environ.get("HELMET_CLASS_PROFILE") or "helmet_smart_crop_experimental_v20"
FIVE_CLASS_NAMES = {
    0: "motorcycle",
    1: "pillion_helmet",
    2: "pillion_no_helmet",
    3: "rider_helmet",
    4: "rider_no_helmet",
}


def _as_numpy(value: Any) -> np.ndarray:
    current = value
    if hasattr(current, "detach"):
        current = current.detach()
    if hasattr(current, "cpu"):
        current = current.cpu()
    if hasattr(current, "numpy"):
        current = current.numpy()
    return np.asarray(current)


def _validate_frame(frame: Any) -> np.ndarray:
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame must be an OpenCV BGR NumPy array")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"frame must have shape (height, width, 3), got {frame.shape}")
    if frame.shape[0] < 1 or frame.shape[1] < 1:
        raise ValueError("frame dimensions must be non-zero")
    if not np.issubdtype(frame.dtype, np.number):
        raise TypeError(f"frame must use a numeric dtype, got {frame.dtype}")
    if np.issubdtype(frame.dtype, np.floating) and not np.isfinite(frame).all():
        raise ValueError("frame contains NaN or infinite values")
    return frame


class HelmetDetector:
    """Lazy, reusable Ultralytics detector with a plain-Python output contract."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        *,
        class_config: str | Path = DEFAULT_CLASSES,
        profile_name: str | None = DEFAULT_PROFILE,
        imgsz: int = 960,
        device: str | int | None = None,
        model: Any | None = None,
        class_names: dict[int, str] | None = None,
    ) -> None:
        self.weights = Path(weights)
        self.imgsz = imgsz
        self.device = device
        self._model = model
        self._lock = threading.Lock()
        if model is None and not self.weights.is_file():
            raise FileNotFoundError(
                f"Trained helmet checkpoint not found: {self.weights}. "
                "Set HELMET_DETECTOR_WEIGHTS or call configure_detector() with a real fine-tuned checkpoint. "
                "A COCO-pretrained model is not used as a silent fallback."
            )
        if class_names is None:
            self.class_names = load_class_profile(class_config, profile_name).names
        else:
            self.class_names = {int(key): str(value) for key, value in class_names.items()}
        if sorted(self.class_names) != list(range(len(self.class_names))):
            raise DataValidationError("Detector class ids must be contiguous from 0")

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                if "YOLO_CONFIG_DIR" not in os.environ:
                    candidates = (
                        PROJECT_ROOT / ".ultralytics",
                        Path(tempfile.gettempdir()) / "tv1_ultralytics",
                    )
                    for candidate in candidates:
                        try:
                            candidate.mkdir(parents=True, exist_ok=True)
                        except OSError:
                            continue
                        os.environ["YOLO_CONFIG_DIR"] = str(candidate)
                        break
                    else:
                        raise RuntimeError("Could not create a writable Ultralytics config directory")
                try:
                    from ultralytics import YOLO
                except ImportError as exc:
                    raise RuntimeError(
                        "Ultralytics is required for real inference. Install project dependencies first."
                    ) from exc
                self._model = YOLO(str(self.weights))
                model_names = getattr(self._model, "names", None)
                if model_names:
                    normalized = {int(key): str(value) for key, value in model_names.items()}
                    if normalized != self.class_names:
                        raise DataValidationError(
                            f"Checkpoint class names {normalized} do not match configured names {self.class_names}"
                        )
        return self._model

    def detect(self, frame: np.ndarray, conf: float = 0.25) -> list[dict[str, float | str]]:
        source = _validate_frame(frame)
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(float(conf)):
            raise TypeError("conf must be a finite number")
        if not 0.0 <= float(conf) <= 1.0:
            raise ValueError("conf must be between 0 and 1")
        model = self._load_model()
        kwargs: dict[str, Any] = {
            "source": source.copy(),
            "imgsz": self.imgsz,
            "conf": float(conf),
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        results = model.predict(**kwargs)
        if not results:
            return []
        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return []
        xyxy = _as_numpy(boxes.xyxy).reshape(-1, 4)
        confidences = _as_numpy(boxes.conf).reshape(-1)
        classes = _as_numpy(boxes.cls).reshape(-1)
        if not (len(xyxy) == len(confidences) == len(classes)):
            raise RuntimeError("Model returned inconsistent detection tensor lengths")
        height, width = source.shape[:2]
        detections: list[dict[str, float | str]] = []
        for coordinates, confidence, class_value in zip(xyxy, confidences, classes, strict=True):
            class_float = float(class_value)
            if not math.isfinite(class_float) or not class_float.is_integer():
                raise RuntimeError(f"Model returned invalid class id: {class_value!r}")
            class_id = int(class_float)
            if class_id not in self.class_names:
                raise RuntimeError(f"Model returned class id {class_id}, absent from configured class mapping")
            score = float(confidence)
            coords = [float(value) for value in coordinates]
            if not math.isfinite(score) or not all(math.isfinite(value) for value in coords):
                raise RuntimeError("Model returned NaN or infinite detection values")
            if not 0.0 <= score <= 1.0:
                raise RuntimeError(f"Model returned confidence outside [0, 1]: {score}")
            x1 = max(0.0, min(coords[0], float(width)))
            y1 = max(0.0, min(coords[1], float(height)))
            x2 = max(0.0, min(coords[2], float(width)))
            y2 = max(0.0, min(coords[3], float(height)))
            if x2 <= x1 or y2 <= y1:
                raise RuntimeError(f"Model returned an invalid box after clipping: {coords}")
            detections.append(
                {
                    "label": self.class_names[class_id],
                    "conf": score,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
        return detections


_default_detector: HelmetDetector | None = None
_default_lock = threading.Lock()


def configure_detector(
    weights: str | Path,
    *,
    class_config: str | Path = DEFAULT_CLASSES,
    profile_name: str | None = DEFAULT_PROFILE,
    imgsz: int = 960,
    device: str | int | None = None,
    class_names: dict[int, str] | None = None,
) -> HelmetDetector:
    """Configure and cache the process-wide detector used by detect(frame)."""
    global _default_detector
    detector = HelmetDetector(
        weights,
        class_config=class_config,
        profile_name=profile_name,
        imgsz=imgsz,
        device=device,
        class_names=class_names,
    )
    with _default_lock:
        _default_detector = detector
    return detector


def _get_default_detector() -> HelmetDetector:
    global _default_detector
    if _default_detector is None:
        with _default_lock:
            if _default_detector is None:
                _default_detector = HelmetDetector()
    return _default_detector


def detect(frame: np.ndarray, conf: float = 0.25) -> list[dict[str, float | str]]:
    """Detect helmet-domain objects in one OpenCV BGR frame."""
    return _get_default_detector().detect(frame, conf=conf)


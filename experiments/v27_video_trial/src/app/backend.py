"""Lazy TV4 connection to the explicit TV1-TV3 V22 safety adapter."""
from __future__ import annotations

import importlib.util
import os
import threading
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = ROOT
DETECTOR_WEIGHTS = ROOT / "weights" / "det_v1_experimental_v20.pt"
HEAD_WEIGHTS = ROOT / "weights" / "head_best_calibrated.pt"
RECOVERY_WEIGHTS = ROOT / "weights" / "yolov8n.pt"
CLASS_CONFIG = CODE_ROOT / "configs" / "classes_experimental_v20.yaml"
ASSOCIATION_CONFIG = CODE_ROOT / "configs" / "association.yaml"
INTEGRATION_CONFIG = CODE_ROOT / "configs" / "integration_v22.yaml"
RUNTIME_ROOT = ROOT / "ui_outputs" / "runtime"

_DEPENDENCIES = {
    "numpy": "NumPy",
    "PIL": "Pillow",
    "yaml": "PyYAML",
    "cv2": "OpenCV",
    "torch": "PyTorch",
    "torchvision": "torchvision",
    "ultralytics": "Ultralytics",
}


class BackendUnavailable(RuntimeError):
    """The UI can stay available while the real model is unavailable."""


def backend_diagnostics() -> list[str]:
    """Check files and import availability without importing ML libraries.

    This is a preflight check, not proof that installed binary packages work.
    Initialization and inference errors are still surfaced by the UI.
    """
    problems = []
    for path in (
        DETECTOR_WEIGHTS,
        HEAD_WEIGHTS,
        CLASS_CONFIG,
        ASSOCIATION_CONFIG,
        INTEGRATION_CONFIG,
    ):
        if not path.is_file():
            problems.append(f"Thiếu tệp bàn giao: {path}")
    for module, label in _DEPENDENCIES.items():
        try:
            available = importlib.util.find_spec(module) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            available = False
        if not available:
            problems.append(f"Chưa tìm thấy thư viện {label} ({module}) trong Python đang chạy.")
    return problems


def backend_handoff_warnings() -> list[str]:
    """Non-fatal integration warnings, including optional recovery availability."""
    warnings = []
    missing = CODE_ROOT / "requirements-experimental-v20.txt"
    if not missing.is_file():
        warnings.append(
            "Thiếu requirements-experimental-v20.txt. Cần khôi phục tệp môi trường "
            "TV1 V20 trước khi bàn giao."
        )
    if not RECOVERY_WEIGHTS.is_file():
        warnings.append(
            "Person recovery và vehicle cross-check không khả dụng vì thiếu "
            "weights/yolov8n.pt. Kết quả thiếu bằng chứng sẽ giữ REVIEW."
        )
    return warnings


def _create_backend_resources():
    """Initialize verified checkpoints and the explicit V22 safety adapter."""
    problems = backend_diagnostics()
    if problems:
        raise BackendUnavailable("Chưa thể chạy mô hình thật. " + " ".join(problems))

    # Keep library-generated settings in the UI's writable output directory.
    # This is a runtime output location, not a model/recognition configuration.
    settings_root = RUNTIME_ROOT / "ultralytics"
    settings_root.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(settings_root)

    import yaml
    from src.detector.detect import HelmetDetector
    from src.head_cls import HeadClassifier
    from src.association.recovery import PersonRecovery
    from src.integration import IntegratedPipeline
    from src.integration.vehicle_crosscheck import VehicleCrossChecker

    class_config = yaml.safe_load(CLASS_CONFIG.read_text(encoding="utf-8"))
    profile = class_config["active_profile"]
    integration = yaml.safe_load(INTEGRATION_CONFIG.read_text(encoding="utf-8"))
    detector_settings = integration["detector"]
    head_settings = integration["head_classifier"]
    recovery_settings = integration["person_recovery"]
    vehicle_settings = integration["vehicle_crosscheck"]
    semantic_settings = integration["semantic_safety"]
    configured_detector = (ROOT / detector_settings["weights"]).resolve()
    configured_head = (ROOT / head_settings["weights"]).resolve()
    configured_recovery = (ROOT / recovery_settings["weights"]).resolve()
    if configured_detector != DETECTOR_WEIGHTS.resolve():
        raise BackendUnavailable("Cấu hình detector không trỏ tới checkpoint TV1 V20 bắt buộc.")
    if configured_head != HEAD_WEIGHTS.resolve():
        raise BackendUnavailable("Cấu hình TV2 không trỏ tới checkpoint head đã xác minh.")
    detector = HelmetDetector(
        DETECTOR_WEIGHTS,
        class_config=CLASS_CONFIG,
        profile_name=profile,
        imgsz=int(detector_settings["imgsz"]),
        device=str(detector_settings["device"]),
    )
    classifier = HeadClassifier(HEAD_WEIGHTS, str(head_settings["device"]))
    recovery = None
    recovery_error = None
    recovery_enabled = bool(recovery_settings.get("enabled", True))
    if recovery_enabled:
        if configured_recovery.is_file():
            try:
                recovery = PersonRecovery(
                    configured_recovery,
                    str(recovery_settings["device"]),
                    int(recovery_settings["imgsz"]),
                    float(recovery_settings["confidence"]),
                )
            except Exception as exc:
                recovery_error = f"{type(exc).__name__}: {exc}"
        else:
            recovery_error = f"Missing checkpoint: {configured_recovery}"
    vehicle_crosschecker = None
    vehicle_error = None
    vehicle_enabled = bool(vehicle_settings.get("enabled", True))
    if vehicle_enabled:
        if recovery is None:
            vehicle_error = recovery_error or "COCO model unavailable"
        else:
            try:
                vehicle_crosschecker = VehicleCrossChecker(
                    recovery.model,
                    device=str(recovery_settings["device"]),
                    imgsz=int(recovery_settings["imgsz"]),
                    inference_confidence=float(vehicle_settings["inference_confidence"]),
                    conflict_min_confidence=float(vehicle_settings["conflict_min_confidence"]),
                    overlap_iomin=float(vehicle_settings["overlap_iomin"]),
                    confidence_margin_over_motorcycle=float(
                        vehicle_settings["confidence_margin_over_motorcycle"]
                    ),
                )
            except Exception as exc:
                vehicle_error = f"{type(exc).__name__}: {exc}"
    return IntegratedPipeline(
        detector,
        classifier,
        recovery=recovery,
        recovery_enabled=recovery_enabled,
        recovery_weights=configured_recovery,
        recovery_error=recovery_error,
        vehicle_crosschecker=vehicle_crosschecker,
        vehicle_crosscheck_enabled=vehicle_enabled,
        vehicle_crosscheck_error=vehicle_error,
        head_crop_ratio=float(head_settings["primary_head_crop_ratio"]),
        head_min_crop_pixels=int(head_settings["min_crop_pixels"]),
        head_confirmation_min_confidence=float(
            head_settings["confirmation_min_confidence"]
        ),
        role_min_confidence=float(semantic_settings["role_min_detector_confidence"]),
        helmet_min_confidence=float(
            semantic_settings["helmet_min_detector_confidence"]
        ),
    )


class Backend:
    """A shared resource; serialize calls because model prediction is mutable."""

    def __init__(self):
        self._lock = threading.RLock()
        try:
            self._pipeline = _create_backend_resources()
        except BackendUnavailable:
            raise
        except Exception as exc:
            raise BackendUnavailable(
                "Không khởi tạo được mô hình bàn giao. Cần kiểm tra môi trường "
                f"ML với TV1–TV3. Chi tiết: {type(exc).__name__}: {exc}"
            ) from exc

    def analyze(self, frame, frame_index: int = 1, fps: float = 1.0) -> dict:
        """Pass the original BGR image/index/FPS through without relabeling."""
        with self._lock:
            return self._pipeline.analyze(frame, frame_index=frame_index, fps=fps, conf=0.25)

    def status(self) -> dict:
        """Expose recovery readiness without performing inference."""
        return self._pipeline.status()


@st.cache_resource(show_spinner=False)
def get_backend() -> Backend:
    """Load once per app process; a failed load is not replaced with demo data."""
    return Backend()

"""YOLOv8m training, evaluation, and inference integration."""

from .detect import FIVE_CLASS_NAMES, HelmetDetector, configure_detector, detect

__all__ = ["FIVE_CLASS_NAMES", "HelmetDetector", "configure_detector", "detect"]


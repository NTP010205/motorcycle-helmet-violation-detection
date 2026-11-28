"""TV3: ghép người với xe và xác định các trường hợp nghi vấn."""
from .logic import AssociationConfig, associate_detections, iou, load_config

__all__ = ["AssociationConfig", "associate_detections", "iou", "load_config"]

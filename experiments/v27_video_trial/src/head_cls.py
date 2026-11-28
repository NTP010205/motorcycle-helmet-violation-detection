"""Public TV2 API. Input: OpenCV BGR uint8; output: helmet/conf/probabilities."""
from __future__ import annotations

import os
import math
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from src.tv2.model import device_from_name, load_checkpoint, transform

ROOT = Path(__file__).resolve().parents[1]


class HeadClassifier:
    def __init__(self, weights=None, device='auto'):
        self.weights = Path(weights or os.environ.get('HELMET_HEAD_WEIGHTS', ROOT/'runs/tv2/head/best.pt'))
        self.device = device_from_name(device)
        self.model, self.metadata = load_checkpoint(self.weights, self.device)
        self.preprocess = transform(self.metadata['image_size'])
        self.threshold = float(self.metadata.get('threshold', .5))
        self.crop_ratio = float(self.metadata.get('crop_ratio', .42))

    def __call__(self, crop):
        import torch
        if not isinstance(crop, np.ndarray) or crop.ndim != 3 or crop.shape[2] != 3 or crop.size == 0:
            raise ValueError('crop phải là ảnh BGR numpy (H,W,3), không rỗng.')
        if crop.dtype != np.uint8:
            raise TypeError('crop phải có dtype uint8 trong [0,255].')
        rgb = Image.fromarray(np.ascontiguousarray(crop[:, :, ::-1]))
        tensor = self.preprocess(rgb).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probability = float(self.model(tensor).softmax(1)[0, 1].item())
        if not math.isfinite(probability):
            raise ValueError('Model trả xác suất NaN/Inf. Kiểm tra checkpoint/huấn luyện.')
        helmet = probability < self.threshold
        return {'helmet': bool(helmet), 'conf': float(1-probability if helmet else probability),
                'p_no_helmet': probability, 'p_helmet': 1-probability}


_classifier = None
_lock = threading.Lock()


def configure_head_classifier(weights, device='auto'):
    global _classifier
    classifier = HeadClassifier(weights, device)
    with _lock:
        _classifier = classifier
    return classifier


def classify_head(crop):
    global _classifier
    if _classifier is None:
        with _lock:
            if _classifier is None:
                _classifier = HeadClassifier()
    return _classifier(crop)

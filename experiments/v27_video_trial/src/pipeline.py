"""TV3: API analyze(frame) để TV4 gọi từ giao diện.

Lưu ý: video nên truyền frame_index (đếm từ 1) và fps lấy từ OpenCV.
Cùng một người ở nhiều frame chưa được deduplicate/tracking.
"""
from __future__ import annotations

import math
from typing import Callable, Mapping, Sequence
import numpy as np
from src.association import AssociationConfig, associate_detections


def analyze(
    frame: np.ndarray,
    *,
    frame_index: int = 1,
    fps: float = 10.0,
    conf: float = 0.25,
    detector: Callable[..., Sequence[Mapping]] | None = None,
    head_classifier: Callable[[np.ndarray], Mapping] | None = None,
    config: AssociationConfig | None = None,
) -> dict:
    """Ảnh BGR -> kết quả giống hợp đồng JSON của kế hoạch.

    detector=None: gọi thật src.detector.detect của Phát.
    head_classifier=None: tầng 3 của Huy CHƯA được gọi (không dùng phân loại giả).
    Truyền detector=... chỉ dành cho unit tests hoặc phân tích ground truth.
    """
    if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 1:
        raise ValueError("frame_index must be an integer >= 1")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a finite number > 0")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not 0 <= conf <= 1:
        raise ValueError("conf must be within [0, 1]")
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("frame must have BGR shape (H,W,3)")
    if detector is None:
        from src.detector import detect
        detector = detect
    detections = detector(frame, conf=conf)
    result = associate_detections(detections, frame=frame, config=config, head_classifier=head_classifier)
    return {"frame": frame_index,
            "timestamp_s": round((frame_index - 1) / float(fps), 6),
            **result}


class VideoAnalyzer:
    """Tiện ích cho TV4: đếm frame riêng từng video, không dùng counter toàn cục."""
    def __init__(self, *, fps: float = 10.0, conf: float = 0.25,
                 detector: Callable | None = None, head_classifier: Callable | None = None):
        if not isinstance(fps, (int, float)) or fps <= 0 or not math.isfinite(fps):
            raise ValueError("fps must be positive")
        self.fps = float(fps)
        self.conf = conf
        self.detector = detector
        self.head_classifier = head_classifier
        self.frame_index = 0

    def analyze(self, frame: np.ndarray) -> dict:
        # Chỉ tăng số thứ tự nếu xử lý thành công.
        next_idx = self.frame_index + 1
        result = analyze(frame, frame_index=next_idx, fps=self.fps,
                         conf=self.conf, detector=self.detector,
                         head_classifier=self.head_classifier)
        self.frame_index = next_idx
        return result

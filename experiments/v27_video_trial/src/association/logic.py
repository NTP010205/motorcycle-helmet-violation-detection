"""TV3 — Ghép đối tượng bằng hình học, không huấn luyện lại detector TV1.

Các nhãn do configs/association.yaml định nghĩa, phải khớp 5 nhãn TV1.
Đây là heuristic thử nghiệm, không phải bằng chứng xác minh danh tính/người vi phạm.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CFG = _ROOT / "configs" / "association.yaml"


@dataclass(frozen=True)
class AssociationConfig:
    motorcycle_label: str
    rider_labels: dict[str, tuple[str, bool]]
    min_match_score: float
    min_horizontal_overlap_ratio: float
    max_horizontal_gap_bike_width: float
    min_foot_y_relative_to_bike: float
    max_foot_y_relative_to_bike: float
    ambiguity_margin: float
    review_confidence_low: float
    review_confidence_high: float
    head_crop_height_ratio: float
    head_confirmation_min_conf: float
    duplicate_bike_iou: float = 0.62
    duplicate_bike_conf_gap: float = 0.12
    duplicate_rider_iou: float = 0.62


@lru_cache(maxsize=8)
def load_config(path: str | Path = _DEFAULT_CFG) -> AssociationConfig:
    """Đọc cấu hình nhãn/tham số; không hard-code class ID của YOLO."""
    cfg_path = Path(path)
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("association config must be a mapping")
    roles = data["rider_labels"]
    if not isinstance(roles, dict) or not roles:
        raise ValueError("rider_labels must be a nonempty mapping")
    rider_labels: dict[str, tuple[str, bool]] = {}
    for label, entry in roles.items():
        if not isinstance(entry, dict) or entry.get("role") not in ("driver", "p0", "p1", "p2"):
            raise ValueError(f"Invalid role for label: {label}")
        if not isinstance(entry.get("helmet"), bool):
            raise ValueError(f"helmet must be boolean for label: {label}")
        rider_labels[str(label)] = (entry["role"], entry["helmet"])
    config = AssociationConfig(
        motorcycle_label=str(data["motorcycle_label"]),
        rider_labels=rider_labels,
        min_match_score=float(data["min_match_score"]),
        min_horizontal_overlap_ratio=float(data["min_horizontal_overlap_ratio"]),
        max_horizontal_gap_bike_width=float(data["max_horizontal_gap_bike_width"]),
        min_foot_y_relative_to_bike=float(data["min_foot_y_relative_to_bike"]),
        max_foot_y_relative_to_bike=float(data["max_foot_y_relative_to_bike"]),
        ambiguity_margin=float(data["ambiguity_margin"]),
        review_confidence_low=float(data["review_confidence_low"]),
        review_confidence_high=float(data["review_confidence_high"]),
        head_crop_height_ratio=float(data["head_crop_height_ratio"]),
        head_confirmation_min_conf=float(data["head_confirmation_min_conf"]),
        duplicate_bike_iou=float(data.get("duplicate_bike_iou", 0.62)),
        duplicate_bike_conf_gap=float(data.get("duplicate_bike_conf_gap", 0.12)),
        duplicate_rider_iou=float(data.get("duplicate_rider_iou", 0.62)),
    )
    if not (0.0 <= config.min_match_score <= 1.0 and
            0.0 <= config.min_horizontal_overlap_ratio <= 1.0 and
            0.0 <= config.ambiguity_margin <= 1.0 and
            0.0 <= config.review_confidence_low <= config.review_confidence_high <= 1.0 and
            0.0 < config.head_crop_height_ratio <= 1.0 and
            0.0 <= config.head_confirmation_min_conf <= 1.0 and
            config.max_horizontal_gap_bike_width >= 0.0 and
            config.min_foot_y_relative_to_bike < config.max_foot_y_relative_to_bike and
            0.0 < config.duplicate_bike_iou <= 1.0 and
            0.0 <= config.duplicate_bike_conf_gap <= 1.0 and
            0.0 < config.duplicate_rider_iou <= 1.0):
        raise ValueError("Invalid numeric association thresholds")
    if config.motorcycle_label in config.rider_labels:
        raise ValueError("motorcycle label must not be a rider label")
    return config


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection-over-union của 2 hộp [x1,y1,x2,y2]."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2-x1) * max(0.0, y2-y1)
    aa = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    bb = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    union = aa + bb - intersection
    return intersection / union if union > 0 else 0.0


def _parse_detection(item: Mapping[str, Any], cfg: AssociationConfig, width: int, height: int) -> dict:
    if not isinstance(item, Mapping):
        raise TypeError("Each detection must be a dictionary")
    needed = {"label", "conf", "x1", "y1", "x2", "y2"}
    if not needed.issubset(item):
        raise ValueError(f"Missing detection keys: {sorted(needed - set(item))}")
    label = item["label"]
    allowed = {cfg.motorcycle_label, *cfg.rider_labels.keys()}
    if not isinstance(label, str) or label not in allowed:
        raise ValueError(f"Unknown detection label {label!r}. Check configs/association.yaml")
    raw = [item[k] for k in ("x1", "y1", "x2", "y2")]
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in raw):
        raise ValueError("Bounding box coordinates must be finite numbers")
    conf = item["conf"]
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not 0 <= conf <= 1:
        raise ValueError("Confidence must be in [0, 1]")
    x1, y1, x2, y2 = (float(v) for v in raw)
    x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
    y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid detection bbox: {raw}")
    return {"label": label, "conf": float(conf), "bbox": [x1, y1, x2, y2]}


def _match_score(person: Sequence[float], bike: Sequence[float], cfg: AssociationConfig) -> float | None:
    """Hộp người thường NẰM TRÊN hộp xe, vì vậy IoU đơn thuần là chưa đủ."""
    px1, py1, px2, py2 = person
    bx1, by1, bx2, by2 = bike
    pw, bw, bh = px2-px1, bx2-bx1, by2-by1
    if pw <= 0 or bw <= 0 or bh <= 0:
        return None
    px = (px1 + px2) / 2.0
    bx = (bx1 + bx2) / 2.0
    horiz_overlap = max(0.0, min(px2, bx2) - max(px1, bx1))
    overlap_ratio = horiz_overlap / min(pw, bw)
    horizontal_gap = max(0.0, bx1-px2, px1-bx2) / bw
    if overlap_ratio < cfg.min_horizontal_overlap_ratio and horizontal_gap > cfg.max_horizontal_gap_bike_width:
        return None
    if overlap_ratio < cfg.min_horizontal_overlap_ratio and horizontal_gap > 0.02:
        return None
    # Người thường có chân sát phần trên xe. Không bắt buộc điểm chân nằm hẳn trong bbox xe.
    foot_relative_y = (py2 - by1) / bh
    if not cfg.min_foot_y_relative_to_bike <= foot_relative_y <= cfg.max_foot_y_relative_to_bike:
        return None
    # Tránh gán từ quá xa theo phương ngang dù các hộp lớn trùng nhau một phần.
    lateral = max(0.0, bx1-px, px-bx2) / bw
    if lateral > cfg.max_horizontal_gap_bike_width + 0.10:
        return None
    alignment = max(0.0, 1.0 - abs(px-bx) / (0.85 * bw))
    vertical = max(0.0, 1.0 - abs(foot_relative_y - 0.20) / 1.10)
    score = (0.50 * overlap_ratio + 0.25 * vertical + 0.15 * alignment +
             0.10 * min(1.0, iou(person, bike) * 4.0))
    return float(min(1.0, max(0.0, score))) if score >= cfg.min_match_score else None


def _head_check(frame: np.ndarray, bbox: Sequence[float], cfg: AssociationConfig,
                classifier: Callable[[np.ndarray], Mapping[str, Any]]) -> dict:
    """Xem lại crop đầu, KHÔNG tự động đảo kết luận YOLO nếu hai mô hình trái nhau."""
    x1, y1, x2, y2 = bbox
    left, top, right = int(x1), int(y1), int(math.ceil(x2))
    bottom = min(frame.shape[0], int(math.ceil(y1 + (y2-y1) * cfg.head_crop_height_ratio)))
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return {"status": "invalid_crop"}
    try:
        res = classifier(crop.copy())
        if not isinstance(res, Mapping) or not isinstance(res.get("helmet"), (bool, np.bool_)):
            raise ValueError("classify_head(crop) must return {helmet: bool, conf: float}")
        conf = res.get("conf")
        if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not 0 <= conf <= 1:
            raise ValueError("Invalid classifier confidence")
        return {"status": "ok", "helmet": bool(res["helmet"]), "conf": float(conf)}
    except Exception as exc:
        return {"status": "error", "message": str(exc)[:200]}


def _same_object(a: Sequence[float], b: Sequence[float], overlap_threshold: float) -> bool:
    """Bảo thủ: IoU cao VÀ tâm gần nhau, tránh trộn hai xe chạy song song."""
    if iou(a, b) < overlap_threshold:
        return False
    aw, ah = a[2]-a[0], a[3]-a[1]
    bw, bh = b[2]-b[0], b[3]-b[1]
    dx = abs((a[0]+a[2])-(b[0]+b[2])) / 2
    dy = abs((a[1]+a[3])-(b[1]+b[3])) / 2
    return dx <= 0.22*min(aw, bw) and dy <= 0.22*min(ah, bh)


def _deduplicate(items: list[dict], cfg: AssociationConfig, *, bikes: bool) -> tuple[list[dict], list[dict], dict[int, list[str]]]:
    """NMS hậu xử lý, KHÔNG thay đổi TV1. Trả mục bị bỏ để debug.

    Rider trùng kể cả nhãn có/không mũ nếu cùng vai trò. Bất đồng phải REVIEW.
    Bike chỉ loại khi 2 hộp trùng, có khác biệt confidence rõ ràng; trường hợp
    hai xe thực sự chồng nhau được giữ khi chứng cứ không đủ mạnh.
    """
    sorted_items = sorted(items, key=lambda x: -x["conf"])
    retained: list[dict] = []
    dropped: list[dict] = []
    warnings: dict[int, list[str]] = {}
    for item in sorted_items:
        match_idx = None
        for j, prev in enumerate(retained):
            if bikes:
                # Hai xe song song cùng độ tin cậy có thể rất gần nhau.
                if prev["conf"] - item["conf"] < cfg.duplicate_bike_conf_gap:
                    continue
                thr = cfg.duplicate_bike_iou
            else:
                if cfg.rider_labels[prev["label"]][0] != cfg.rider_labels[item["label"]][0]:
                    continue
                thr = cfg.duplicate_rider_iou
            if _same_object(item["bbox"], prev["bbox"], thr):
                match_idx = j
                break
        if match_idx is None:
            retained.append(item)
        else:
            prev = retained[match_idx]
            reason = "duplicate_motorcycle" if bikes else "duplicate_rider"
            dropped.append({**item, "reason": reason, "kept_bbox": prev["bbox"]})
            if not bikes and cfg.rider_labels[item["label"]][1] != cfg.rider_labels[prev["label"]][1]:
                warnings.setdefault(match_idx, []).append("conflicting_helmet_predictions")
    return retained, dropped, warnings


def _hungarian_max(weights: list[list[float]]) -> list[int]:
    """Ghép tối ưu tổng điểm O(N²M), thuần Python; M>=N. Mỗi người có cột
    ảo 'không ghép', nên không bị ép vào xe không phù hợp.

    Trả index cột được chọn cho từng dòng. Thuật toán thế năng Hungarian.
    """
    if not weights:
        return []
    n, m = len(weights), len(weights[0])
    if m < n or any(len(row) != m for row in weights):
        raise ValueError("Hungarian requires a rectangular N x M matrix with M >= N")
    u, v = [0.0]*(n+1), [0.0]*(m+1)
    p, way = [0]*(m+1), [0]*(m+1)
    for i in range(1, n+1):
        p[0] = i
        j0 = 0
        minv = [float("inf")]*(m+1)
        used = [False]*(m+1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], float("inf"), 0
            for j in range(1, m+1):
                if used[j]:
                    continue
                cur = -weights[i0-1][j-1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j], way[j] = cur, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(m+1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = [-1]*n
    for j in range(1, m+1):
        if p[j]:
            out[p[j]-1] = j-1
    return out


def associate_detections(
    detections: Sequence[Mapping[str, Any]],
    *,
    frame: np.ndarray,
    config: AssociationConfig | None = None,
    head_classifier: Callable[[np.ndarray], Mapping[str, Any]] | None = None,
) -> dict:
    """TV3 V2: khử trùng có kiểm soát + tối ưu ghép toàn cục theo vai trò.

    Giữ API bikes/unassigned_riders. Bổ sung suppressed_detections và verdict
    để giải thích kết quả. TV1 không được thay đổi; 0 hộp người thì không thể
    khôi phục danh tính hoặc xác định mũ bảo hiểm.
    """
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("frame must have BGR shape (H,W,3)")
    cfg = config or load_config()
    height, width = frame.shape[:2]
    parsed = [_parse_detection(item, cfg, width, height) for item in detections]
    bike_raw = [p for p in parsed if p["label"] == cfg.motorcycle_label]
    rider_raw = [p for p in parsed if p["label"] in cfg.rider_labels]
    bike_items, dropped_bikes, _ = _deduplicate(bike_raw, cfg, bikes=True)
    people, dropped_people, rider_warnings = _deduplicate(rider_raw, cfg, bikes=False)
    output_bikes: list[dict] = [
        {"bbox": p["bbox"], "conf": p["conf"], "violation": False,
         "needs_review": False, "riders": [], "review_reasons": []}
        for p in bike_items
    ]
    # Mỗi role được tối ưu riêng: mỗi xe tối đa một driver, một p1...
    # Không còn lỗi hai người dồn vào xe A dù B là phương án khả thi.
    assignments: dict[int, int] = {}
    reasons: dict[int, str] = {}
    ambiguities: dict[int, bool] = {}
    roles = {cfg.rider_labels[p["label"]][0] for p in people}
    for role in sorted(roles):
        indices = [i for i, p in enumerate(people) if cfg.rider_labels[p["label"]][0] == role]
        n_bikes = len(bike_items)
        weights: list[list[float]] = []
        raw_scores: dict[int, list[float | None]] = {}
        for i in indices:
            p = people[i]
            scores = [_match_score(p["bbox"], bike["bbox"], cfg) for bike in bike_items]
            raw_scores[i] = scores
            # Một cột riêng 'unassigned' cho mỗi người. -1e3 là cặp không hợp lệ.
            weights.append([
                (0.85 * sc + 0.10 * p["conf"] + 0.05 * bike_items[j]["conf"])
                if sc is not None else -1000.0
                for j, sc in enumerate(scores)
            ] + [0.0]*len(indices))
        chosen = _hungarian_max(weights)
        for row, selected in enumerate(chosen):
            i = indices[row]
            scores = raw_scores[i]
            if selected < n_bikes and scores[selected] is not None:
                assignments[i] = selected
                viable = sorted((s for s in scores if s is not None), reverse=True)
                # Ambiguity phải dựa trên hai lựa chọn TỐT NHẤT, kể cả khi
                # phép tối ưu gán người sang xe có điểm thấp hơn.
                ambiguities[i] = (len(viable) > 1 and
                                  viable[0]-viable[1] <= cfg.ambiguity_margin)
                if viable and scores[selected] < viable[0] - cfg.ambiguity_margin:
                    ambiguities[i] = True
            else:
                reasons[i] = ("role_conflict" if any(s is not None for s in scores)
                              else "no_matching_motorcycle")

    # Theo dõi warnings của rider sau khi đã dedup.
    for i, bike_idx in assignments.items():
        p = people[i]
        role, helmet = cfg.rider_labels[p["label"]]
        bike = output_bikes[bike_idx]
        rider = {"role": role, "helmet": helmet, "conf": p["conf"], "bbox": p["bbox"]}
        if head_classifier is not None:
            head = _head_check(frame, p["bbox"], cfg, head_classifier)
            rider["head_check"] = head
            if head["status"] != "ok":
                bike["review_reasons"].append("head_check_unavailable")
            elif head["conf"] >= cfg.head_confirmation_min_conf and head["helmet"] != helmet:
                bike["review_reasons"].append("head_model_disagreement")
        bike["riders"].append(rider)
        if not helmet:
            bike["violation"] = True
        if p["conf"] <= cfg.review_confidence_high:
            bike["review_reasons"].append("low_or_borderline_confidence")
        if ambiguities.get(i):
            bike["review_reasons"].append("ambiguous_bike_match")
        for reason in rider_warnings.get(i, []):
            bike["review_reasons"].append(reason)

    unassigned = []
    for i, p in enumerate(people):
        if i in assignments:
            continue
        role, helmet = cfg.rider_labels[p["label"]]
        unassigned.append({"role": role, "helmet": helmet, "conf": p["conf"],
                           "bbox": p["bbox"], "reason": reasons.get(i, "no_matching_motorcycle")})
    for bike in output_bikes:
        roles_seen = {r["role"] for r in bike["riders"]}
        if not roles_seen:
            bike["review_reasons"].append("no_rider_detected")
        if "p1" in roles_seen and "driver" not in roles_seen:
            bike["review_reasons"].append("missing_driver")
        if "p2" in roles_seen and "p1" not in roles_seen:
            bike["review_reasons"].append("missing_p1")
        if "p0" in roles_seen and "driver" not in roles_seen:
            bike["review_reasons"].append("missing_driver")
        bike["riders"].sort(key=lambda r: {"driver": 0, "p0": 1, "p1": 2, "p2": 3}[r["role"]])
        bike["review_reasons"] = sorted(set(bike["review_reasons"]))
        bike["needs_review"] = bool(bike["review_reasons"])
        bike["verdict"] = ("review" if bike["needs_review"] else
                           "suspected_violation" if bike["violation"] else "no_violation_detected")
    return {"bikes": output_bikes, "unassigned_riders": unassigned,
            "suppressed_detections": dropped_bikes+dropped_people}

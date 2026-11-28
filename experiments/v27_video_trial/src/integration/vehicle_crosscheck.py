"""COCO vehicle evidence used only to flag conflicts with TV1 motorcycle boxes."""
from __future__ import annotations

import math
from typing import Any

from src.detector.geometry import prediction_items


COCO_VEHICLES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def intersection_over_minimum(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denominator = min(area_a, area_b)
    return intersection / denominator if denominator > 0 else 0.0


class VehicleCrossChecker:
    """Reuse the loaded COCO model; never delete or relabel a TV1 detection."""

    def __init__(
        self,
        model,
        *,
        device="cpu",
        imgsz=640,
        inference_confidence=0.25,
        conflict_min_confidence=0.55,
        overlap_iomin=0.50,
        confidence_margin_over_motorcycle=0.10,
    ):
        self.model = model
        self.device = device
        self.imgsz = int(imgsz)
        self.inference_confidence = float(inference_confidence)
        self.conflict_min_confidence = float(conflict_min_confidence)
        self.overlap_iomin = float(overlap_iomin)
        self.confidence_margin_over_motorcycle = float(confidence_margin_over_motorcycle)
        if getattr(model, "names", {}).get(3) != "motorcycle":
            raise ValueError("Vehicle cross-check requires an original COCO checkpoint.")

    def detect(self, frame) -> tuple[list[dict[str, Any]], int]:
        prediction = self.model.predict(
            frame,
            conf=self.inference_confidence,
            classes=sorted(COCO_VEHICLES),
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        rows, discarded = prediction_items(
            prediction, frame.shape[1], frame.shape[0], set(COCO_VEHICLES)
        )
        evidence = []
        for row in rows:
            confidence = float(row["conf"])
            if not math.isfinite(confidence):
                raise ValueError("COCO vehicle confidence is not finite.")
            evidence.append(
                {
                    "class_id": int(row["class_id"]),
                    "label": COCO_VEHICLES[int(row["class_id"])],
                    "conf": confidence,
                    "bbox": list(row["bbox"]),
                    "source": "coco_vehicle_crosscheck",
                }
            )
        return evidence, discarded

    def assess(self, tv1_bbox, evidence) -> dict[str, Any]:
        matches = []
        for item in evidence:
            overlap = intersection_over_minimum(tv1_bbox, item["bbox"])
            if overlap >= self.overlap_iomin:
                matches.append({**item, "overlap_iomin": overlap})
        matches.sort(key=lambda item: item["conf"], reverse=True)
        motorcycle = max(
            (item for item in matches if item["label"] == "motorcycle"),
            key=lambda item: item["conf"],
            default=None,
        )
        conflict = max(
            (item for item in matches if item["label"] in {"bicycle", "car", "bus", "truck"}),
            key=lambda item: item["conf"],
            default=None,
        )
        motorcycle_conf = motorcycle["conf"] if motorcycle else 0.0
        is_conflict = bool(
            conflict
            and conflict["conf"] >= self.conflict_min_confidence
            and conflict["conf"] >= motorcycle_conf + self.confidence_margin_over_motorcycle
        )
        if is_conflict:
            status = "VEHICLE_CLASS_CONFLICT"
        elif motorcycle:
            status = "MOTORCYCLE_SUPPORTED"
        elif matches:
            status = "INCONCLUSIVE"
        else:
            status = "NO_MATCH"
        return {
            "status": status,
            "policy": "REVIEW_ONLY",
            "tv1_label_preserved": "motorcycle",
            "evidence": matches,
            "best_motorcycle": motorcycle,
            "best_conflict": conflict,
        }


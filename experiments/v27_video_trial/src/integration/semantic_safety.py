"""Conservative fusion for TV1 head boxes, TV2 checks and TV3 roles."""
from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np


def _head_label(role: str, helmet: bool) -> str | None:
    if role == "driver":
        return "rider_helmet" if helmet else "rider_no_helmet"
    if role == "p1":
        return "pillion_helmet" if helmet else "pillion_no_helmet"
    return None


def classify_tv1_head_box(
    frame: np.ndarray,
    bbox,
    classifier,
    *,
    crop_ratio: float = 0.42,
    min_crop_pixels: int = 12,
) -> dict[str, Any]:
    """Classify the trained top-ratio crop of an explicit TV1 head-region box."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in bbox)
    left = max(0, int(math.floor(x1)))
    top = max(0, int(math.floor(y1)))
    right = min(width, int(math.ceil(x2)))
    bottom = min(height, int(math.ceil(y1 + (y2 - y1) * crop_ratio)))
    crop_bbox = [left, top, right, bottom]
    crop_width, crop_height = right - left, bottom - top
    quality = {
        "crop_width": crop_width,
        "crop_height": crop_height,
        "min_required_pixels": int(min_crop_pixels),
        "geometry_sufficient": crop_width >= min_crop_pixels and crop_height >= min_crop_pixels,
    }
    if not quality["geometry_sufficient"]:
        return {
            "status": "insufficient_visual_evidence",
            "helmet": None,
            "conf": None,
            "crop_bbox": crop_bbox,
            "quality": quality,
            "provenance": "tv1_head_bbox_geometry_gate",
        }
    crop = np.ascontiguousarray(frame[top:bottom, left:right])
    grayscale = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    quality.update(
        {
            "luma_mean": float(grayscale.mean()),
            "luma_std": float(grayscale.std()),
            "laplacian_variance": float(cv2.Laplacian(grayscale, cv2.CV_64F).var()),
            "quality_note": "Reported for review; no unvalidated blur threshold is applied.",
        }
    )
    try:
        prediction = classifier(crop.copy())
        if not isinstance(prediction, Mapping) or not isinstance(
            prediction.get("helmet"), (bool, np.bool_)
        ):
            raise ValueError("TV2 must return helmet: bool")
        confidence = prediction.get("conf")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("TV2 confidence must be finite within [0,1]")
        return {
            "status": "ok",
            "helmet": bool(prediction["helmet"]),
            "conf": float(confidence),
            "p_helmet": prediction.get("p_helmet"),
            "p_no_helmet": prediction.get("p_no_helmet"),
            "crop_bbox": crop_bbox,
            "quality": quality,
            "provenance": "tv2_head_classifier_on_tv1_head_bbox",
        }
    except Exception as exc:
        return {
            "status": "error",
            "helmet": None,
            "conf": None,
            "message": f"{type(exc).__name__}: {exc}"[:240],
            "crop_bbox": crop_bbox,
            "quality": quality,
            "provenance": "tv2_head_classifier_on_tv1_head_bbox",
        }


def recovered_head_unavailable(person_bbox) -> dict[str, Any]:
    return {
        "status": "head_locator_unavailable",
        "helmet": None,
        "conf": None,
        "person_bbox": list(person_bbox),
        "provenance": "coco_person_bbox_only_tv2_not_run",
        "reason": (
            "COCO recovery supplies a full-person bbox, not a verified head bbox. "
            "A fixed top-ratio crop is not accepted as head localization."
        ),
    }


def add_primary_head_checks(
    result: dict,
    frame: np.ndarray,
    classifier,
    *,
    crop_ratio: float,
    min_crop_pixels: int,
) -> None:
    people = [rider for bike in result.get("bikes", []) for rider in bike.get("riders", [])]
    people.extend(result.get("unassigned_riders", []))
    for person in people:
        person["head_check"] = classify_tv1_head_box(
            frame,
            person["bbox"],
            classifier,
            crop_ratio=crop_ratio,
            min_crop_pixels=min_crop_pixels,
        )


def resolve_semantics(
    result: dict,
    *,
    role_min_confidence: float,
    helmet_min_confidence: float,
    head_confirmation_min_confidence: float,
) -> dict:
    """Preserve raw detector facts while exposing conservative resolved fields."""
    for bike in result.get("bikes", []):
        original_reasons = set(bike.get("review_reasons") or [])
        bike["detector_violation"] = bool(bike.get("violation"))
        crosscheck = bike.get("vehicle_crosscheck") or {"status": "UNAVAILABLE"}
        vehicle_conflict = crosscheck.get("status") == "VEHICLE_CLASS_CONFLICT"
        if vehicle_conflict:
            original_reasons.add("vehicle_class_conflict")

        for rider in bike.get("riders", []):
            detector_role = rider.get("role")
            detector_helmet = rider.get("helmet")
            detector_conf = float(rider.get("conf", 0.0))
            rider.update(
                {
                    "source": rider.get("source") or "tv1_primary",
                    "detector_role": detector_role,
                    "detector_helmet": detector_helmet,
                    "detector_conf": detector_conf,
                    "detector_label": _head_label(detector_role, detector_helmet),
                }
            )
            reasons = set(rider.get("review_reasons") or [])
            role_reliable = (
                detector_conf >= role_min_confidence
                and "ambiguous_bike_match" not in original_reasons
                and not vehicle_conflict
            )
            helmet_reliable = detector_conf >= helmet_min_confidence and not vehicle_conflict
            head = rider.get("head_check") or {"status": "unavailable"}
            if head.get("status") != "ok":
                reasons.add("head_check_unavailable")
            else:
                head_conf = float(head["conf"])
                if head_conf < head_confirmation_min_confidence:
                    reasons.add("head_check_low_confidence")
                if bool(head["helmet"]) != bool(detector_helmet):
                    reasons.add("head_model_disagreement")
                    helmet_reliable = False

            if not role_reliable:
                reasons.add("role_unverified")
            if not helmet_reliable:
                reasons.add("helmet_status_unverified")
            rider["role"] = detector_role if role_reliable else "unknown"
            rider["helmet"] = detector_helmet if helmet_reliable else None
            rider["needs_review"] = bool(reasons)
            rider["review_reasons"] = sorted(reasons)
            rider["semantic_resolution"] = {
                "role": "RESOLVED" if role_reliable else "UNKNOWN",
                "helmet": "RESOLVED" if helmet_reliable else "UNKNOWN",
                "tv1_preserved": True,
                "tv2_overrode_tv1": False,
            }
            original_reasons.update(reasons)

        for rider in bike.get("recovered_riders", []):
            rider["role"] = "unknown"
            rider["helmet"] = None
            rider["needs_review"] = True
            reasons = set(rider.get("review_reasons") or [])
            reasons.update({"recovered_person_role_unverified", "head_locator_unavailable"})
            rider["review_reasons"] = sorted(reasons)
            original_reasons.update(reasons)

        bike["violation"] = any(
            rider.get("role") not in (None, "unknown") and rider.get("helmet") is False
            for rider in bike.get("riders", [])
        )
        unresolved = any(
            rider.get("role") in (None, "unknown") or rider.get("helmet") is None
            for rider in bike.get("riders", []) + bike.get("recovered_riders", [])
        )
        if unresolved:
            original_reasons.add("semantic_evidence_incomplete")
        bike["review_reasons"] = sorted(original_reasons)
        bike["needs_review"] = bool(original_reasons)
        bike["verdict"] = (
            "review"
            if bike["needs_review"]
            else "suspected_violation"
            if bike["violation"]
            else "no_violation_detected"
        )

    for person in result.get("unassigned_riders", []):
        detector_role = person.get("role")
        detector_helmet = person.get("helmet")
        person.update(
            {
                "source": person.get("source") or "tv1_primary",
                "detector_role": detector_role,
                "detector_helmet": detector_helmet,
                "detector_conf": person.get("conf"),
                "detector_label": _head_label(detector_role, detector_helmet),
                "role": "unknown",
                "helmet": None,
                "needs_review": True,
                "review_reasons": sorted(
                    set(person.get("review_reasons") or [])
                    | {"no_unambiguous_bike", "role_unverified"}
                ),
            }
        )
    result["semantic_policy"] = {
        "tv1_raw_preserved": True,
        "tv2_overrides_tv1": False,
        "low_confidence_becomes_unknown": True,
        "recovered_head_requires_locator": True,
        "violation_requires_known_role_and_helmet": True,
    }
    return result


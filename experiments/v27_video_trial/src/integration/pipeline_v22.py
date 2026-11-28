"""V22 safety integration without changing TV1 or either trained checkpoint."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.association.recovery import recover_people
from src.integration.semantic_safety import add_primary_head_checks, resolve_semantics
from src.pipeline import analyze


class IntegratedPipeline:
    def __init__(
        self,
        detector,
        classifier,
        *,
        recovery=None,
        recovery_enabled=True,
        recovery_weights: str | Path | None = None,
        recovery_error: str | None = None,
        vehicle_crosschecker=None,
        vehicle_crosscheck_enabled=True,
        vehicle_crosscheck_error: str | None = None,
        head_crop_ratio=0.42,
        head_min_crop_pixels=12,
        head_confirmation_min_confidence=0.75,
        role_min_confidence=0.60,
        helmet_min_confidence=0.60,
    ):
        self.detector = detector
        self.classifier = classifier
        self.recovery = recovery
        self.recovery_enabled = bool(recovery_enabled)
        self.recovery_weights = str(recovery_weights) if recovery_weights is not None else None
        self.recovery_error = recovery_error
        self.vehicle_crosschecker = vehicle_crosschecker
        self.vehicle_crosscheck_enabled = bool(vehicle_crosscheck_enabled)
        self.vehicle_crosscheck_error = vehicle_crosscheck_error
        self.head_crop_ratio = float(head_crop_ratio)
        self.head_min_crop_pixels = int(head_min_crop_pixels)
        self.head_confirmation_min_confidence = float(head_confirmation_min_confidence)
        self.role_min_confidence = float(role_min_confidence)
        self.helmet_min_confidence = float(helmet_min_confidence)

    @property
    def recovery_available(self):
        return self.recovery_enabled and self.recovery is not None

    @property
    def vehicle_crosscheck_available(self):
        return self.vehicle_crosscheck_enabled and self.vehicle_crosschecker is not None

    def status(self) -> dict[str, Any]:
        recovery_status = (
            "DISABLED_BY_CONFIG"
            if not self.recovery_enabled
            else "UNAVAILABLE"
            if self.recovery is None
            else "READY"
        )
        vehicle_status = (
            "DISABLED_BY_CONFIG"
            if not self.vehicle_crosscheck_enabled
            else "UNAVAILABLE"
            if self.vehicle_crosschecker is None
            else "READY"
        )
        return {
            "recovery": {
                "enabled": self.recovery_enabled,
                "available": self.recovery_available,
                "status": recovery_status,
                "weights": self.recovery_weights,
                "error": self.recovery_error,
                "role_policy": "UNKNOWN",
                "verdict_policy": "REVIEW",
                "head_policy": "REQUIRE_VERIFIED_HEAD_LOCATOR",
            },
            "vehicle_crosscheck": {
                "enabled": self.vehicle_crosscheck_enabled,
                "available": self.vehicle_crosscheck_available,
                "status": vehicle_status,
                "error": self.vehicle_crosscheck_error,
                "policy": "REVIEW_ONLY",
            },
        }

    @staticmethod
    def _all_primary(result):
        return [r for b in result.get("bikes", []) for r in b.get("riders", [])] + list(
            result.get("unassigned_riders", [])
        )

    def _set_no_recovery_coverage(self, result, state):
        for bike in result.get("bikes", []):
            bike.setdefault("recovered_riders", [])
            if not bike.get("riders"):
                reasons = set(bike.get("review_reasons") or [])
                reasons.add("person_recovery_unavailable")
                bike["review_reasons"] = sorted(reasons)
        result.setdefault("recovered_unassigned_people", [])
        people = self._all_primary(result)
        result["coverage"] = {
            "primary_people": len(people),
            "recovered_people": 0,
            "head_calls_ok": sum(p.get("head_check", {}).get("status") == "ok" for p in people),
            "head_crops_unavailable": sum(
                p.get("head_check", {}).get("status") != "ok" for p in people
            ),
            "recovery_duplicates_discarded": 0,
            "assessment": "recovery_unavailable",
            "recovery_roles_verified": False,
        }
        result["recovery"] = state

    def _run_vehicle_crosscheck(self, frame, result):
        state = self.status()["vehicle_crosscheck"]
        discarded = 0
        evidence = []
        if self.vehicle_crosscheck_available:
            try:
                evidence, discarded = self.vehicle_crosschecker.detect(frame)
                for bike in result.get("bikes", []):
                    bike["vehicle_crosscheck"] = self.vehicle_crosschecker.assess(
                        bike["bbox"], evidence
                    )
            except Exception as exc:
                state.update(
                    {
                        "available": False,
                        "status": "INFERENCE_ERROR",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        if state["status"] != "READY":
            for bike in result.get("bikes", []):
                bike["vehicle_crosscheck"] = {
                    "status": state["status"],
                    "policy": "REVIEW_ONLY",
                    "tv1_label_preserved": "motorcycle",
                    "evidence": [],
                }
                reasons = set(bike.get("review_reasons") or [])
                reasons.add("vehicle_crosscheck_unavailable")
                bike["review_reasons"] = sorted(reasons)
        result["vehicle_crosscheck"] = {
            **state,
            "detections": evidence,
            "discarded_zero_area_boxes": discarded,
        }
        return discarded

    def analyze(self, frame, *, frame_index=1, fps=1.0, conf=0.25):
        result = analyze(
            frame,
            detector=self.detector.detect,
            head_classifier=None,
            frame_index=frame_index,
            fps=fps,
            conf=conf,
        )
        add_primary_head_checks(
            result,
            frame,
            self.classifier,
            crop_ratio=self.head_crop_ratio,
            min_crop_pixels=self.head_min_crop_pixels,
        )
        result["tv2"] = {
            "enabled": True,
            "policy": "review_no_override",
            "primary_head_source": "tv1_head_bbox",
            "recovered_head_policy": "require_verified_head_locator",
            "crop_ratio": self.head_crop_ratio,
            "no_helmet_threshold": self.classifier.threshold,
        }

        recovery_discarded = 0
        recovery_state = self.status()["recovery"]
        if self.recovery_available:
            try:
                proposals, recovered_bikes, recovery_discarded = self.recovery.detect(
                    frame, result["bikes"]
                )
                if not result["bikes"]:
                    for bike in recovered_bikes:
                        result["bikes"].append(
                            {
                                "bbox": bike["bbox"],
                                "conf": bike["conf"],
                                "source": "coco_motorcycle_recovery",
                                "riders": [],
                                "violation": False,
                                "needs_review": True,
                                "verdict": "review",
                                "review_reasons": ["motorcycle_recovered_not_primary"],
                            }
                        )
                result = recover_people(
                    result,
                    frame,
                    proposals,
                    self.classifier,
                    classify_recovered=False,
                    primary_boxes_are_heads=True,
                )
                for bike in result.get("bikes", []):
                    for person in bike.get("recovered_riders", []):
                        person.update(
                            {"origin": "recovered", "role": "unknown", "helmet": None}
                        )
                for person in result.get("recovered_unassigned_people", []):
                    person.update({"origin": "recovered", "role": "unknown", "helmet": None})
            except Exception as exc:
                recovery_state.update(
                    {
                        "available": False,
                        "status": "INFERENCE_ERROR",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                self._set_no_recovery_coverage(result, recovery_state)
        else:
            self._set_no_recovery_coverage(result, recovery_state)

        result["recovery"] = recovery_state
        result["tv2"].update(
            {
                "person_recovery_enabled": self.recovery_enabled,
                "person_recovery_available": recovery_state["available"],
                "person_recovery_weights": self.recovery_weights,
            }
        )
        vehicle_discarded = self._run_vehicle_crosscheck(frame, result)
        resolve_semantics(
            result,
            role_min_confidence=self.role_min_confidence,
            helmet_min_confidence=self.helmet_min_confidence,
            head_confirmation_min_confidence=self.head_confirmation_min_confidence,
        )
        result["discarded_zero_area_boxes"] = {
            "tv1": getattr(self.detector, "last_discarded_boxes", 0),
            "recovery": recovery_discarded,
            "vehicle_crosscheck": vehicle_discarded,
        }
        return result


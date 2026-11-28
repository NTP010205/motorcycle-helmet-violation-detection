from __future__ import annotations

import hashlib
import inspect
import json
import unittest
from pathlib import Path

from src.data_prep.common import load_class_profile
from src.detector.detect import (
    DEFAULT_CLASSES,
    DEFAULT_PROFILE,
    DEFAULT_WEIGHTS,
    FIVE_CLASS_NAMES,
    detect,
)


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CHECKPOINT_SHA256 = "70e6051c40609dd61496351fb88fdaf279bf1334f60040950307eed8d6f5506b"


class DetectorExperimentalV20Tests(unittest.TestCase):
    def test_public_api_signature_is_unchanged(self) -> None:
        signature = inspect.signature(detect)
        self.assertEqual(list(signature.parameters), ["frame", "conf"])
        self.assertEqual(signature.parameters["conf"].default, 0.25)

    def test_default_checkpoint_is_the_verified_experimental_file(self) -> None:
        self.assertTrue(DEFAULT_WEIGHTS.is_file())
        digest = hashlib.sha256(DEFAULT_WEIGHTS.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_CHECKPOINT_SHA256)

    def test_default_profile_has_exact_five_class_contract(self) -> None:
        profile = load_class_profile(DEFAULT_CLASSES, DEFAULT_PROFILE)
        self.assertEqual(profile.names, FIVE_CLASS_NAMES)

    def test_test_split_marks_unsupported_class_as_null(self) -> None:
        evaluation = json.loads(
            (ROOT / "artifacts" / "evaluation_summary_V19.json").read_text(encoding="utf-8")
        )
        unsupported = evaluation["test"]["per_class"]["rider_no_helmet"]
        self.assertEqual(unsupported["support"], 0)
        self.assertIsNone(unsupported["precision"])
        self.assertIsNone(unsupported["recall"])
        self.assertIsNone(unsupported["mAP50"])
        self.assertIsNone(unsupported["mAP50_95"])


if __name__ == "__main__":
    unittest.main()

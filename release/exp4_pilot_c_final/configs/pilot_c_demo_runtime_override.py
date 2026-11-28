"""Reference runtime override for testing EXP4 Pilot C in an isolated demo copy.

Do NOT overwrite experiments/v29_video_ab_demo/runtime.py or V25 defaults
without explicit owner approval and independent TEST certification.
"""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
DEMO_DIR = REPO_ROOT / "experiments/v29_video_ab_demo"
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

import runtime  # noqa: E402

PILOT_C_WEIGHTS = Path(__file__).resolve().parents[1] / "weights/best.pt"
PILOT_C_SHA256 = "403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378"

def register_pilot_c(make_default: bool = False) -> None:
    """Register PILOT_C in-process; keeps V25 default unless make_default=True."""
    runtime.MODEL_PATHS["PILOT_C"] = PILOT_C_WEIGHTS
    runtime.MODEL_HASHES["PILOT_C"] = PILOT_C_SHA256
    if make_default:
        runtime.DEFAULT_MODEL = "PILOT_C"

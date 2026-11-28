"""Verify V22 still contains the exact TV1 V20 source/model baseline."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "reports/tests/verify_handoff.json"
EXPECTED = {
    "weights/det_v1_experimental_v20.pt": "70e6051c40609dd61496351fb88fdaf279bf1334f60040950307eed8d6f5506b",
    "weights/head_best_calibrated.pt": "4aa72920b51fc41078ebd2eae24605350e6fbb1677a552d9e12ae25ca5845c29",
    "weights/yolov8n.pt": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
}
TV1_FILES = [
    "src/__init__.py",
    "src/data_prep/__init__.py",
    "src/data_prep/common.py",
    "src/detector/__init__.py",
    "src/detector/detect.py",
    "src/detector/demo_experimental_v20.py",
    "src/detector/inspect_checkpoint_v20.py",
    "src/detector/smoke_test_experimental_v20.py",
    "configs/classes_experimental_v20.yaml",
    "requirements-experimental-v20.txt",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    missing = []
    mismatched = []
    hashes = {}
    for relative, expected in EXPECTED.items():
        path = ROOT / relative
        if not path.is_file():
            missing.append(relative)
            continue
        actual = sha256(path)
        hashes[relative] = actual
        if actual != expected:
            mismatched.append({"path": relative, "expected": expected, "actual": actual})

    tv1_source = []
    reference = ROOT / "docs/tv1_v20"
    for relative in TV1_FILES:
        current = ROOT / relative
        original = reference / relative
        if not current.is_file() or not original.is_file():
            missing.append(relative if not current.is_file() else f"docs/tv1_v20/{relative}")
            continue
        same = sha256(current) == sha256(original)
        tv1_source.append({"path": relative, "unchanged": same})
        if not same:
            mismatched.append({"path": relative, "expected": "TV1 V20 source", "actual": "modified"})

    report = {
        "baseline": "TV1234_Integrated_Experimental_V22",
        "baseline_note": "V22 may change only integration layers; TV1 V20 stays byte-identical.",
        "hashes": hashes,
        "tv1_source": tv1_source,
        "missing": sorted(set(missing)),
        "mismatched": mismatched,
        "passed": not missing and not mismatched,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

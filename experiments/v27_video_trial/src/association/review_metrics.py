"""Tổng hợp tỷ lệ đúng/sai liên kết từ CSV kiểm tra thủ công (KHÔNG tự tạo ground truth)."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path


def score_manual_review(path: str | Path) -> dict:
    """Chỉ tính mẫu đã được con người đánh nhãn. Trống -> None, không tự điền."""
    with Path(path).open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    results = {"total_rows": len(rows), "assignment_reviewed": 0, "assignment_correct": 0,
               "violation_reviewed": 0, "violation_correct": 0,
               "assignment_accuracy_on_reviewed_sample": None,
               "violation_accuracy_on_reviewed_sample": None,
               "common_error_reasons": {}}
    answers = {"true": True, "false": False, "yes": True, "no": False, "1": True, "0": False,
               "đúng": True, "sai": False}
    for idx, row in enumerate(rows, start=2):
        for field, prefix in (("manual_assignment_correct", "assignment"),
                              ("manual_violation_correct", "violation")):
            answer = str(row.get(field) or "").strip().lower()
            if not answer:
                continue
            if answer not in answers:
                raise ValueError(f"Line {idx}, {field}: must be true/false/yes/no/1/0, got {answer!r}")
            results[f"{prefix}_reviewed"] += 1
            results[f"{prefix}_correct"] += int(answers[answer])
        reason = (row.get("error_reason") or "").strip()
        if reason:
            results["common_error_reasons"][reason] = results["common_error_reasons"].get(reason, 0) + 1
    for prefix in ("assignment", "violation"):
        n = results[f"{prefix}_reviewed"]
        if n:
            results[f"{prefix}_accuracy_on_reviewed_sample"] = results[f"{prefix}_correct"] / n
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Đo kết quả TV3 trên NHÃN KIỂM TRA THỦ CÔNG")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = score_manual_review(args.input)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

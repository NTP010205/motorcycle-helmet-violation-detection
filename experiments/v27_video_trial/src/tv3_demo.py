"""Chạy thử TV3 trên ảnh hoặc video thật bằng checkpoint TV1; không dùng mock.

Cách chạy: python -m src.tv3_demo --input input.mp4 --output runs/annotated.mp4
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from src.pipeline import analyze


def draw_analysis(frame, result: dict):
    """BGR -> BGR copy, vẽ review cam / vi phạm đỏ / không phát hiện vi phạm xanh."""
    output = frame.copy()
    colors = {"violation": (30, 40, 220), "review": (0, 175, 255), "clear": (45, 190, 60)}
    for i, bike in enumerate(result["bikes"], start=1):
        key = "review" if bike["needs_review"] else "violation" if bike["violation"] else "clear"
        color = colors[key]
        x1, y1, x2, y2 = (int(v) for v in bike["bbox"])
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, f"Bike {i}: {key.upper()}", (x1, max(18, y1-7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        for person in bike["riders"]:
            xx1, yy1, xx2, yy2 = (int(v) for v in person["bbox"])
            cv2.rectangle(output, (xx1, yy1), (xx2, yy2), color, 1)
            label = f"{person['role']}: {'HELMET' if person['helmet'] else 'NO HELMET'}"
            cv2.putText(output, label, (xx1, max(15, yy1-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for p in result.get("unassigned_riders", []):
        x1, y1, x2, y2 = (int(v) for v in p["bbox"])
        cv2.rectangle(output, (x1, y1), (x2, y2), colors["review"], 1)
        cv2.putText(output, "UNASSIGNED - REVIEW", (x1, max(15, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors["review"], 1)
    return output


def rows_for_csv(result: dict) -> list[dict[str, Any]]:
    rows = []
    for i, bike in enumerate(result["bikes"], start=1):
        # Ghi cả xe chưa nhận ra người; tránh hiểu nhầm no violation = compliant.
        for rider in bike["riders"] or [None]:
            rows.append({
                "frame": result["frame"], "timestamp_s": result["timestamp_s"],
                "bike_index_in_frame": i, "role": rider["role"] if rider else "",
                "helmet": rider["helmet"] if rider else "",
                "rider_conf": rider["conf"] if rider else "",
                "suspected_violation": (not rider["helmet"]) if rider else False,
                "bike_has_suspected_violation": bike["violation"],
                "needs_review": bike["needs_review"],
                "review_reasons": ";".join(bike["review_reasons"]),
                "association": "assigned" if rider else "bike_without_rider",
            })
    for rider in result.get("unassigned_riders", []):
        rows.append({"frame": result["frame"], "timestamp_s": result["timestamp_s"],
                     "bike_index_in_frame": "", "role": rider["role"],
                     "helmet": rider["helmet"], "rider_conf": rider["conf"],
                     "suspected_violation": "", "bike_has_suspected_violation": "", "needs_review": True,
                     "review_reasons": rider["reason"], "association": "unassigned"})
    return rows


def _safe_output(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _read_image(path: Path):
    """Unicode-safe OpenCV image loading on Windows; output remains BGR."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def _write_image(path: Path, image) -> bool:
    """Unicode-safe OpenCV image writing on Windows."""
    suffix = path.suffix.lower() or ".jpg"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        return False
    try:
        encoded.tofile(path)
    except OSError:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="TV3: gán người/xe, phân loại nghi vấn từ YOLO TV1")
    parser.add_argument("--input", required=True, type=Path, help="Ảnh .jpg/.png hoặc video .mp4")
    parser.add_argument("--output", type=Path, help="Ảnh/video đã đánh dấu (mặc định: runs/tv3/<tên file>)")
    parser.add_argument("--jsonl", type=Path, help="Ghi mỗi frame một dòng JSON (chỉ video)")
    parser.add_argument("--csv", type=Path, help="Ghi CSV theo frame để TV4 làm bảng bằng chứng")
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng YOLO, mặc định 0.25")
    parser.add_argument("--detections-json", type=Path,
                        help="Ảnh: dùng detections JSON của TV1 để kiểm tra riêng TV3, không chạy YOLO lại")
    parser.add_argument("--stride", type=int, default=1, help="Xử lý 1 frame mỗi N frame; thời gian giữ nguyên")
    parser.add_argument("--max-frames", type=int, default=0, help="Giới hạn frame đã xử lý; 0 là tất cả")
    args = parser.parse_args()
    if args.stride < 1 or args.max_frames < 0:
        parser.error("--stride >= 1 và --max-frames >= 0")
    path = args.input
    if not path.is_file():
        parser.error(f"Không tìm thấy file: {path}")
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    is_image = path.suffix.lower() in image_extensions
    if args.detections_json and not is_image:
        parser.error("--detections-json chỉ hỗ trợ ảnh")
    if args.output is None:
        args.output = Path("runs/tv3") / (path.stem + ("_tv3.jpg" if is_image else "_tv3.mp4"))
    _safe_output(args.output)
    results: list[dict] = []
    if is_image:
        frame = _read_image(path)
        if frame is None:
            raise ValueError(f"Không đọc được ảnh: {path}")
        if args.detections_json:
            raw = json.loads(args.detections_json.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict) or not isinstance(raw.get("detections"), list):
                parser.error("File detections JSON phải chứa danh sách detections")
            if "shape_bgr" in raw and tuple(raw["shape_bgr"]) != frame.shape:
                parser.error("Kích thước ảnh và file detections JSON không khớp")
            result = analyze(frame, conf=args.conf,
                             detector=lambda image, conf: raw["detections"])
        else:
            result = analyze(frame, conf=args.conf)
        if not _write_image(args.output, draw_analysis(frame, result)):
            raise IOError(f"Cannot write image {args.output}")
        json_file = args.jsonl or args.output.with_suffix(".json")
        _safe_output(json_file)
        json_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        results = [result]
    else:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Không mở được video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 10.0
            print("Cảnh báo: không đọc được FPS gốc; dùng 10 FPS, cần kiểm tra lại timestamp")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Video đầu ra chỉ gồm các frame thực sự phân tích; FPS output được giảm theo stride.
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                 float(fps)/args.stride, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Không tạo được video đầu ra (cần MP4 codec/mp4v)")
        output_jsonl = args.jsonl or args.output.with_suffix(".jsonl")
        _safe_output(output_jsonl)
        frame_index = 0
        processed = 0
        try:
            with output_jsonl.open("w", encoding="utf-8") as out:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_index += 1
                    if (frame_index-1) % args.stride:
                        continue
                    result = analyze(frame, frame_index=frame_index, fps=fps, conf=args.conf)
                    writer.write(draw_analysis(frame, result))
                    out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    results.append(result)
                    processed += 1
                    if args.max_frames and processed >= args.max_frames:
                        break
        finally:
            cap.release()
            writer.release()
    if args.csv:
        _safe_output(args.csv)
        fields = ["frame", "timestamp_s", "bike_index_in_frame", "role", "helmet", "rider_conf",
                  "suspected_violation", "bike_has_suspected_violation", "needs_review", "review_reasons", "association"]
        with args.csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for result in results:
                writer.writerows(rows_for_csv(result))
    print(f"Đã xử lý {len(results)} frame. Đầu ra: {args.output}")
    print("TV3 V2: " + ", ".join(
        f"{label}={value}" for label, value in (
            ("xe", sum(len(x["bikes"]) for x in results)),
            ("người_đã_ghép", sum(len(b["riders"]) for x in results for b in x["bikes"])),
            ("cần_REVIEW", sum(b["needs_review"] for x in results for b in x["bikes"])),
            ("hộp_trùng_đã_lọc", sum(len(x.get("suppressed_detections", [])) for x in results)),
        )
    ))
    if args.csv:
        print(f"CSV: {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

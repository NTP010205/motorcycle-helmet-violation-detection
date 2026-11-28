# Tóm tắt Đánh giá EXP4 Pilot C — Provisional Holdout Test (Single-Pass)

> **Tuyên bố bắt buộc:** *"Đây là kết quả đánh giá trên Provisional Holdout Test đã kiểm tra trùng lặp và duyệt nhãn. Tính độc lập theo nguồn/video gốc chưa được chứng nhận đầy đủ. Kết quả không được đồng nhất với independent external test."*

- **Checkpoint đánh giá:** `PILOT_C` (`release/exp4_pilot_c_final/weights/best.pt`, SHA-256: `403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378`)
- **Trạng thái Independent Test chính thức:** `FINAL_TEST_PENDING`
- **Cấu hình đánh giá cố định:** `imgsz=640`, AP tại `conf=0.001`, chẩn đoán TP/FP/FN tại `conf=0.25`, `iou_nms=0.70`, `match_iou=0.50`, `max_det=300`, `half=False` (FP32), `batch=8`, `rect=True`.

## 1. Kết quả Tổng thể

| Lát cắt | Số ảnh | GT Bbox | Precision (`0.001`) | Recall (`0.001`) | mAP50 | mAP50–95 | TP (`0.25`) | FP (`0.25`) | FN (`0.25`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Slice A — ALL QA-PASS** | 149 | 668 | **44.81%** | **50.67%** | **46.16%** | **25.46%** | 390 | 274 | 278 |
| **Slice B — SCENE-DEDUP** | 123 | 470 | **49.75%** | **53.26%** | **50.32%** | **31.14%** | 283 | 187 | 187 |
| *(Đối chứng: 26 frame dư đa-frame)* | 26 | 198 | 28.10% | 37.99% | 31.51% | 12.54% | 107 | 87 | 91 |

File CSV chi tiết: [PROVISIONAL_TEST_METRICS_ALL.csv](PROVISIONAL_TEST_METRICS_ALL.csv), [PROVISIONAL_TEST_METRICS_SCENE_DEDUP.csv](PROVISIONAL_TEST_METRICS_SCENE_DEDUP.csv), [PROVISIONAL_TEST_CLASS_METRICS.csv](PROVISIONAL_TEST_CLASS_METRICS.csv), và [PROVISIONAL_TEST_CONFUSION_MATRIX.png](PROVISIONAL_TEST_CONFUSION_MATRIX.png).

## 2. Phân tích Lỗi Trọng tâm (`conf=0.25, IoU >= 0.50`)

- **Lỗi bỏ lọt vi phạm (`no_helmet -> helmet`):** `20` ca ở Slice A (`19` rider, `1` pillion) và `15` ca ở Slice B (`14` rider, `1` pillion).
- **Lỗi đảo vai trò (`rider <-> pillion`):** `49` ca ở Slice A (`24` `pillion_no_helmet -> rider_no_helmet`, `10` `pillion_helmet -> rider_helmet`, `15` ca khác) và `44` ca ở Slice B (`24` + `9` + `11`).
- **Tác động của `26` frame dư đa-frame (chủ yếu 20 frame CCTV cầu vượt):** Làm giảm `-4.16 điểm %` mAP50 và `-5.68 điểm %` mAP50–95 giữa Slice B và Slice A; riêng `pillion_helmet` nhận thêm `39` FP từ nền trên 26 frame này, kéo AP50 từ `20.68%` (Slice B) xuống `11.63%` (Slice A).

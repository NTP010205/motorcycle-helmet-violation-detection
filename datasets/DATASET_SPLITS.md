# Phân tách Dữ liệu & Vai trò Từng Tập (EXP4 Pilot C & V25)

## 1. Quy ước 5 lớp mục tiêu
| Class ID | Tên class | Ý nghĩa |
|---:|---|---|
| `0` | `motorcycle` | Cụm xe máy và người đi trên xe |
| `1` | `pillion_helmet` | Vùng đầu người ngồi sau **có** mũ bảo hiểm |
| `2` | `pillion_no_helmet` | Vùng đầu người ngồi sau **không** đội mũ bảo hiểm |
| `3` | `rider_helmet` | Vùng đầu người lái **có** mũ bảo hiểm |
| `4` | `rider_no_helmet` | Vùng đầu người lái **không** đội mũ bảo hiểm |

## 2. Phân tách dữ liệu chính thức của nhánh EXP4 Pilot C

| Tập dữ liệu | Vai trò | Số ảnh | Tổng bbox | Phân bố class `[0, 1, 2, 3, 4]` | Ghi chú chống rò rỉ |
|---|---|---:|---:|---|---|
| **Pilot C TRAIN** | Huấn luyện | **179** | **1.749** | `[749, 156, 96, 679, 69]` | 163 Pilot A + 11 Pilot B + 5 ảnh `B115_001/002`, `B39_009/031/035`. `0` trùng SHA với `DEV44` |
| **DEV44** | Validation phát triển & chọn `best.pt` | **44** | **677** | `[300, 55, 22, 260, 40]` | Dùng lặp lại qua A/B/C/D để chọn checkpoint nên mang selection bias, **không dùng làm test độc lập** |
| **Provisional Holdout — Slice A** | Đánh giá holdout toàn bộ ảnh `QA_PASS` | **149** | **668** | `[285, 35, 63, 160, 125]` | Đã loại `1` ảnh trùng `C100_053` và duyệt nhãn Blind QA; `0` trùng (`pHash <= 11`) với `11.226` ảnh lịch sử |
| **Provisional Holdout — Slice B** | Lát cắt khử lặp cảnh thuộc Slice A | **123** | **470** | `[195, 18, 62, 80, 115]` | Chọn 1 ảnh đại diện / scene từ Slice A (tách `26` frame dư từ 4 clip/CCTV đa-frame) |

> **Quan hệ Slice A và Slice B:** Slice B (`123` ảnh / `470` bbox) là **tập con hoàn toàn của Slice A** (`149` ảnh / `668` bbox). Riêng `26` ảnh không phải đại diện scene gồm `20` ảnh từ `SCENE_CCTV_OVERHEAD_BRIDGE_21`, `4` ảnh từ `SCENE_FLEXCLIP_INTERSECTION_05`, `1` ảnh từ `SCENE_HE2_AMPERA_BRIDGE_02`, và `1` ảnh từ `SCENE_OVERDRIVE_PINK_SCOOTER_02`.

## 3. Lưu ý sử dụng
- **Không gộp TRAIN và DEV44** khi đánh giá tổng quát hóa.
- **Không coi DEV44 và Provisional Holdout có cùng phân phối:** `DEV44` (~15.39 bbox/ảnh web dày đặc) khác xa `Provisional Slice A` (~4.48 bbox/ảnh đa nguồn).
- **Trạng thái TEST độc lập vẫn là `FINAL_TEST_PENDING`:** Các nguồn cũ `NEW50` / `NEW70` bị khóa ở `TEST_BLOCKED`, còn tập 149 ảnh là **Provisional Holdout Test** do chưa có chứng nhận provenance video gốc.

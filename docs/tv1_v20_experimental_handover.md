# TV1 V20 — Experimental Model Handover

Ngày xác minh: 2026-10-19  
Chủ nhiệm TV1: Nguyễn Thành Phát

## Trạng thái

- **EXPERIMENTAL MODEL:** READY FOR INTEGRATION/DEMO.
- **PRODUCTION MODEL:** NOT READY.
- Dữ liệu fine-tune: 18 ảnh, 9 motorcycle track độc lập.
- Không có cơ sở tuyên bố mô hình nhận diện vi phạm chính xác trong điều kiện thực tế.

## Checkpoint

- Nguồn: `artifacts/TV1_HELMET_V19_YOLOv8m_EXPERIMENTAL_best.pt`
- Runtime copy: `weights/det_v1_experimental_v20.pt`
- Kích thước: 52.097.170 byte.
- SHA-256: `70e6051c40609dd61496351fb88fdaf279bf1334f60040950307eed8d6f5506b`.
- Load bằng Ultralytics: **PASS**.
- Task: `detect`.
- Mapping checkpoint:
  - 0 `motorcycle`
  - 1 `pillion_helmet`
  - 2 `pillion_no_helmet`
  - 3 `rider_helmet`
  - 4 `rider_no_helmet`

Môi trường smoke test Windows: Python 3.12.2, PyTorch 2.14.1 CPU, Ultralytics 8.4.182.

## Inference thật

API giữ nguyên:

```python
detect(frame, conf=0.25)
```

Smoke test đọc ảnh bằng `cv2.imread(..., cv2.IMREAD_COLOR)` và truyền mảng BGR `uint8` kích thước `752 × 669 × 3` vào checkpoint thật. Kết quả: **PASS**, trả 2 detection ở ngưỡng 0.25; từng record có đúng sáu trường:

```text
label, conf, x1, y1, x2, y2
```

Đã xác minh thêm:

- input frame không bị thay đổi;
- frame grayscale sai định dạng trả `ValueError` rõ ràng;
- checkpoint thiếu trả `FileNotFoundError`, không fallback sang COCO/mock;
- ảnh trống ở `conf=1.0` trả `[]`.

Chi tiết máy đọc được nằm tại `reports/tv1_v20_smoke/`.

## Evaluation thực tế

### Validation — 4 ảnh, 2 track

| Class | Support | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| motorcycle | 6 | 0.958708 | 0.500000 | 0.662976 | 0.195726 |
| pillion_helmet | 4 | 1.000000 | 0.000000 | 0.000562 | 0.000056 |
| pillion_no_helmet | 2 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| rider_helmet | 4 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| rider_no_helmet | 2 | 1.000000 | 0.000000 | 0.000000 | 0.000000 |
| **Overall** | 18 | **0.991742** | **0.100000** | **0.132708** | **0.039156** |

### Test — 4 ảnh, 2 track

| Class | Support | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| motorcycle | 4 | 0.474234 | 1.000000 | 0.745000 | 0.263964 |
| pillion_helmet | 4 | 0.000000 | 0.000000 | 0.032683 | 0.012936 |
| pillion_no_helmet | 2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| rider_helmet | 4 | 0.000000 | 0.000000 | 0.002722 | 0.001089 |
| rider_no_helmet | 0 | **N/A** | **N/A** | **N/A** | **N/A** |
| **Overall do evaluator trả về** | 14 | **0.118558** | **0.250000** | **0.195101** | **0.069497** |

Precision cao trên validation không thể xem là bằng chứng chất lượng: bốn lớp người có recall bằng 0. Test không có ground truth `rider_no_helmet` và quá nhỏ để đại diện thực tế.

## Tích hợp

Default detector hiện dùng:

- `weights/det_v1_experimental_v20.pt`
- `configs/classes_experimental_v20.yaml`

TV2–TV5 chỉ cần import `detect`; không thay API và không cần biết Ultralytics:

```python
from src.detector import detect

detections = detect(frame_bgr, conf=0.25)
```

Có thể override checkpoint bằng `HELMET_DETECTOR_WEIGHTS`. Không dùng checkpoint này làm production mặc định ngoài phạm vi demo experimental.

## Kết quả kiểm thử

- Unit tests toàn project: xem báo cáo bàn giao V20.
- Checkpoint inspection: PASS.
- Real BGR inference: PASS.
- Empty detection, invalid frame, missing checkpoint: PASS.
- ZIP integrity và SHA-256: được kiểm tra khi build package.

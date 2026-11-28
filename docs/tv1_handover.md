# Bàn giao TV1 — Roboflow Helmet v4

## Trạng thái chung

Dataset raw đã audit nhưng chưa được chuẩn hóa hoặc dùng để train.

- Mapping: `REVIEW_REQUIRED_CASE_B`.
- Profile raw 10 lớp và target 5 lớp trong `configs/classes.yaml` đều đang `enabled: false`.
- `configs/roboflow_v4_mapping_review.yaml` đang `mapping_verified: false`.
- Clipping cho 11 bbox train đã được phê duyệt về hình học; bbox ID 8 sai ngữ nghĩa đã được duyệt relabel 8→9 trong processed trước khi clip.
- Correction manifest có 11 relabel đã duyệt, 4 đề xuất xóa và 8 ca `NEEDS_REVIEW`; raw không thay đổi.
- Pair review phát hiện nhãn sai/nghi vấn ở cặp 1/6 và 3/8; xem `docs/roboflow_v4_visual_review.md`.
- Chưa có checkpoint/mAP/FPS thật.

Không sử dụng `data/splits.json` của AI City cho Roboflow. Giữ nguyên ba split do nguồn cung cấp; không gộp rồi random lại.

## Cho TV2

- Dataset dự kiến sau chuẩn hóa: `data/yolo_roboflow_v4/data.yaml`.
- Dùng đúng train/val/test có sẵn; không chia lại crop vùng đầu.
- Final names dự kiến:

```yaml
0: motorcycle
1: pillion_helmet
2: pillion_no_helmet
3: rider_helmet
4: rider_no_helmet
```

- Mapping trên chưa được duyệt. Không tạo head-classifier dataset từ raw ID 0–9 cho tới khi TV1 phát hành `mapping_report.json` và validation report `OK`.
- Class cực hiếm và split thiếu class: phải xem `docs/roboflow_v4_audit.md`; không chỉ báo accuracy.

## Cho TV3

Public API không đổi:

```python
from src.detector.detect import configure_detector, detect

configure_detector(
    "weights/det_v1.pt",
    profile_name="roboflow_helmet_v4_final_5",
    imgsz=960,
)

detections = detect(frame, conf=0.25)
```

Output:

```python
[
    {
        "label": "motorcycle",
        "conf": 0.95,
        "x1": 100.0,
        "y1": 120.0,
        "x2": 350.0,
        "y2": 450.0,
    }
]
```

Thay đổi hợp đồng so với AI City:

- `motorbike` đổi thành `motorcycle`.
- Không còn role P0/P1/P2 hoặc D theo tên AI City.
- Các nhãn mới là rider/pillion và helmet/no-helmet.
- TV3 phải cập nhật association code để dùng đúng chuỗi mới; TV1 không sửa phần association.

API vẫn trả pixel `xyxy`, Python float, `[]` khi không có detection; không trả tensor và không sửa input frame.

## Cho TV4

- Attribution nguồn và license hiển thị phải được giữ trong README/report.
- Không commit raw images, processed dataset, preview hoặc `.pt` lớn.
- Checkpoint chỉ được gọi `det_v1.pt` sau một run fine-tuned có metadata truy vết.
- Runtime vẫn cần NumPy, OpenCV, PyTorch phù hợp thiết bị, Ultralytics và PyYAML.
- CPU có thể chạy nhưng latency/FPS phải đo thật trên máy demo.

## Artifacts và điều kiện hợp lệ

| Artifact | Trạng thái/điều kiện |
|---|---|
| `reports/roboflow_v4_audit.json` | Đã sinh từ toàn bộ raw dataset |
| `reports/roboflow_v4_class_table.csv` | Đã sinh |
| `reports/roboflow_v4_previews/` | Đã sinh local, không commit ảnh |
| `reports/roboflow_v4_pair_review/` | HTML 5 cặp class; mapping vẫn blocked |
| `reports/roboflow_v4_bbox_review/` | 11 ảnh before/after và audit log |
| `configs/roboflow_v4_mapping_review.yaml` | Đề xuất, chưa duyệt |
| `configs/roboflow_v4_bbox_policy.yaml` | Chính sách clipping processed-only và audit |
| `configs/roboflow_v4_corrections_review.yaml` | Correction theo đúng file/dòng; 12 mục còn chờ quyết định |
| `data/yolo_roboflow_v4/` | Chưa tạo |
| `reports/dataset_validation.json` | Chưa có |
| `weights/det_v1.pt` | Chưa có |
| Evaluation metrics | Chưa có |

## Gate trước khi tích hợp

1. Relabel/giữ/loại có kiểm chứng các annotation nghi vấn ở cặp 1/6 và 3/8.
2. Nguyễn Thành Phát xác nhận hoặc sửa mapping đề xuất sau khi làm sạch nhãn.
3. Duyệt 4 đề xuất xóa và giải quyết 8 annotation `NEEDS_REVIEW` trong correction manifest.
4. Normalize sang thư mục riêng, không sửa raw.
5. Validator trả `OK` và visual QA normalized labels pass.
6. Smoke training 1 epoch pass.
7. Full training/evaluation tạo checkpoint và metadata thật.

# Thiết lập và chạy pipeline TV1 — Roboflow Helmet v4

Dataset chính là Roboflow Helmet v4. Các module AI City vẫn còn trong repository làm legacy nhưng không cần chạy cho pipeline này.

## 1. Môi trường

Workspace hiện dùng Python 3.12.2, NumPy 2.2.1, OpenCV 4.13.0.92 và PyYAML 6.0.3. PyTorch, Ultralytics và pytest chưa được cài ở thời điểm audit.

Khuyến nghị tạo môi trường riêng, sau đó cài PyTorch đúng CPU/CUDA của máy trước khi cài requirements:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Cài PyTorch theo https://pytorch.org/get-started/locally/
python -m pip install -r requirements.txt
python -m pytest -q
```

Phần audit/preview hiện không cần GPU.

## 2. Dataset gốc

```text
data/raw/roboflow_helmet_v4/helmet.v4i.yolov8/
├── train/
├── valid/
├── test/
├── data.yaml
├── README.dataset.txt
└── README.roboflow.txt
```

Nguồn: https://universe.roboflow.com/santhoshs-workspace-j1f08/helmet-wcj4j/dataset/4. License hiển thị trong export: CC BY 4.0. Không tải lại, đổi tên hoặc sửa trực tiếp file trong thư mục này.

## 3. Audit

```powershell
$dataset = "data\raw\roboflow_helmet_v4\helmet.v4i.yolov8"

python -m src.data_prep.roboflow_dataset audit `
  --dataset $dataset `
  --output reports/roboflow_v4_audit.json `
  --class-table reports/roboflow_v4_class_table.csv
```

Audit đọc toàn bộ ảnh/label, kiểm tra:

- `nc`, `names` và path trong YAML.
- Image/label pairing và ảnh hỏng.
- Class IDs, bbox, dòng lỗi/trùng.
- Số bbox và số ảnh chứa từng class.
- Độ phân giải và object nhỏ.
- Exact hash, Roboflow source key và difference-hash giữa split.

Exit code khác 0 khi phát hiện lỗi khiến dataset chưa an toàn để train. Kết quả thực hiện tại có 11 bbox invalid và YAML path sai, nên trạng thái là `ERROR` dù file pairing đầy đủ.

## 4. Visual validation

```powershell
python -m src.data_prep.roboflow_dataset preview `
  --dataset $dataset `
  --output reports/roboflow_v4_previews `
  --per-class 3 `
  --multi-object-per-split 4

Start-Process reports\roboflow_v4_previews\index.html
```

Preview chọn có chủ đích theo class/split và thêm ảnh nhiều object. Bbox vàng là class focus; bbox xám là object khác trong ảnh.

Phải xem đủ contact sheet 0–9, nhất là bốn lớp rất hiếm 1, 3, 6 và các split không có đầy đủ class.

## 5. Mapping decision — đang bị khóa

Dataset có cả ID 0–4 và 5–9, nên thuộc case B. Mapping đề xuất nằm trong:

```text
configs/roboflow_v4_mapping_review.yaml
```

Không đổi `mapping_verified` chỉ vì thứ tự class có vẻ khớp. Cần xác nhận bằng ảnh và metadata rằng:

```text
0 + 5 -> motorcycle
1 + 6 -> pillion_helmet
2 + 7 -> pillion_no_helmet
3 + 8 -> rider_helmet
4 + 9 -> rider_no_helmet
```

Clipping theo hai góc đã được phê duyệt trong `configs/roboflow_v4_bbox_policy.yaml`. Review cho thấy mất diện tích tối đa 0,009479% và không có bbox rỗng. Bbox ID 8 sai ngữ nghĩa đã được duyệt relabel chính xác 8→9 trong processed trước khi clip; correction manifest vẫn còn 4 đề xuất xóa và 8 ca `NEEDS_REVIEW`, nên normalize tiếp tục bị khóa.

Visual review cũng phát hiện nhiều nhãn sai/nghi vấn ở cặp 1/6 và 3/8. Xem `docs/roboflow_v4_visual_review.md`; không mở khóa mapping trước khi các nhãn này được xử lý.

## 6. Chuẩn hóa — chỉ chạy sau khi duyệt

Chỉ sau khi các annotation nghi vấn đã được xử lý và mapping được phê duyệt, đổi `mapping_verified: true` trong mapping file. Đồng thời đổi `enabled: true` cho profile `roboflow_helmet_v4_final_5` trong `configs/classes.yaml` khi dataset 5 lớp đã thực sự được tạo và validate.

Lệnh chuẩn hóa:

```powershell
python -m src.data_prep.roboflow_dataset normalize `
  --dataset $dataset `
  --mapping configs/roboflow_v4_mapping_review.yaml `
  --bbox-policy configs/roboflow_v4_bbox_policy.yaml `
  --corrections configs/roboflow_v4_corrections_review.yaml `
  --output data/yolo_roboflow_v4
```

Điều kiện an toàn:

- Mapping phải có `mapping_verified: true`.
- Correction manifest không được còn `NEEDS_REVIEW`/`NEEDS_USER_APPROVAL`; chỉ đúng file/dòng đã duyệt mới được sửa trong processed.
- Phải phủ đủ mọi raw ID quan sát được.
- Many-to-one phải khai báo `allow_many_to_one: true` và có lý do.
- Bbox hợp lệ được giữ nguyên; 11 bbox vượt biên chỉ được clip theo policy và phải có audit log.
- Mọi cảnh báo area-loss hoặc semantic phải được giải quyết trước khi ghi output.
- Output phải chưa tồn tại hoặc rỗng.
- Ảnh dùng hardlink nếu được, fallback copy; label được viết mới, raw dataset không đổi.

`data.yaml` đầu ra dùng `path: .`, nên portable hơn giữa Windows và Colab.

## 7. Validate dataset chuẩn hóa

```powershell
python -m src.data_prep.validate_dataset `
  --dataset data/yolo_roboflow_v4 `
  --output reports/dataset_validation.json
```

Training script yêu cầu report này có `status: OK` và không có ERROR.

Kiểm tra thêm:

```powershell
python -m src.data_prep.visualize_labels `
  --dataset data/yolo_roboflow_v4 `
  --output reports/roboflow_v4_normalized_previews `
  --count 30 `
  --seed 42
```

## 8. YOLOv8m training

Hai experiment trong `configs/detector.yaml` dùng cùng source split và seed 42:

```powershell
# Chỉ smoke test sau khi validation OK
python -m src.detector.train --experiment m640 --epochs 1 --batch 2

# Full run do người dùng chủ động khởi chạy
python -m src.detector.train --experiment m640
python -m src.detector.train --experiment m960
```

Nếu CUDA OOM, giảm batch trước rồi mới cân nhắc imgsz; không đổi sang YOLOv8n. Không dùng metric công bố trên Roboflow làm kết quả của run này.

Resume đúng checkpoint:

```powershell
python -m src.detector.train `
  --experiment m960 `
  --resume runs/detect/roboflow_v4_yolov8m_m960/weights/last.pt
```

## 9. Evaluation

```powershell
python -m src.detector.evaluate `
  --weights runs/detect/roboflow_v4_yolov8m_m960/weights/best.pt `
  --data data/yolo_roboflow_v4/data.yaml `
  --benchmark-images data/yolo_roboflow_v4/images/val `
  --split val `
  --imgsz 960 `
  --warmup 10 `
  --iterations 100 `
  --output reports/evaluation_m960.json
```

Chỉ đánh giá test một lần khi model selection hoàn tất. Source test hiện không chứa đủ mọi raw class; giới hạn này phải được ghi trong báo cáo.

## 10. API `detect(frame)`

Sau khi profile 5 lớp được bật và có checkpoint thật:

```python
import cv2

from src.detector.detect import configure_detector, detect

configure_detector(
    "weights/det_v1.pt",
    profile_name="roboflow_helmet_v4_final_5",
    imgsz=960,
)

frame = cv2.imread("private_test_frame.jpg")
detections = detect(frame, conf=0.25)
```

Output giữ dạng `list[dict]`, nhưng label xe đổi thành `motorcycle`. Model được cache, input không bị sửa và không fallback sang COCO khi thiếu checkpoint.

## 11. Google Colab

Mount Drive, clone repo, đặt dataset theo đúng cấu trúc hoặc cấu hình một path mới khi gọi adapter. Dataset chuẩn hóa có `path: .`, nên chỉ cần giữ nguyên cấu trúc bên trong thư mục output. Đặt `project` của training vào Drive để giữ `last.pt`, `best.pt` và metadata khi runtime ngắt.

## 12. Legacy AI City

Các module `inspect_dataset.py`, `extract_frames.py`, `convert_labels.py`, `split_dataset.py` và `build_dataset.py` vẫn được giữ nguyên cho AI City. Không dùng chúng để diễn giải trực tiếp Roboflow labels; adapter Roboflow đã xử lý layout YOLO riêng.

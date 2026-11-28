# Hệ thống Phát hiện Xe máy & Người không đội Mũ bảo hiểm (YOLOv8m 5 Class — EXP4 Pilot C)

> **Trạng thái phát hành nghiên cứu:** Checkpoint cuối nhánh nghiên cứu **EXP4 Pilot C** (lưu tại nhánh bàn giao `release/exp4_pilot_c_final/`).  
> **Cảnh báo quan trọng:** Mọi chỉ số đánh giá bên dưới được đo trên tập phát triển **`DEV44`** (44 ảnh / 677 bbox) và quan sát clip `DEV`. **Chưa có kiểm thử trên tập TEST độc lập (`FINAL_TEST_PENDING`)** — tuyệt đối không xem kết quả `DEV44` là độ chính xác kiểm thử độc lập ngoài thực tế. Trong bản demo hợp nhất V29, **V25** vẫn được giữ làm mặc định cho tới khi có xác nhận chuyển đổi từ chủ dự án.

---

## 1. Giới thiệu hệ thống

Hệ thống sử dụng **YOLOv8m** nhận diện 5 lớp đối tượng giao thông xe máy:

| Class ID | Tên class | Ý nghĩa quy ước |
|---:|---|---|
| `0` | `motorcycle` | Cụm xe máy và người đi trên xe |
| `1` | `pillion_helmet` | Vùng đầu người ngồi sau **có** mũ bảo hiểm |
| `2` | `pillion_no_helmet` | Vùng đầu người ngồi sau **không** đội mũ bảo hiểm |
| `3` | `rider_helmet` | Vùng đầu người điều khiển **có** mũ bảo hiểm |
| `4` | `rider_no_helmet` | Vùng đầu người điều khiển **không** đội mũ bảo hiểm |

Trong pipeline video đầy đủ (demo Streamlit V29), detector YOLOv8m (TV1) được kết hợp cùng:
- **TV2** (`MobileNetV3-Small`): phân loại kiểm định vùng đầu.
- **TV3**: ghép cặp người–xe, khôi phục đối tượng (`yolov8n.pt` person recovery) và kiểm tra xung đột phương tiện (xe đạp, ô tô, xe buýt, xe tải).
- **ByteTrack** (`lap`): gán mã vết tạm thời theo 3 pool độc lập (`B` xe, `H` đầu, `R` người recovery). Hệ thống chỉ gắn trạng thái nghi vấn (`REVIEW` / `UNKNOWN`) khi thiếu bằng chứng, không tự động kết luận vi phạm pháp lý.

---

## 2. Cấu trúc môi trường & Phiên bản thư viện đã xác minh

Hệ thống đã được xác minh chạy thực tế trên **Windows + GPU NVIDIA GeForce RTX 4060 Laptop (CUDA 12.6)** với các phiên bản chính xác sau:

- **Python:** `3.12.2`
- **PyTorch / torchvision:** `torch==2.6.0+cu126`, `torchvision==0.21.0+cu126` (CUDA `12.6`)
- **Ultralytics:** `ultralytics==8.4.182`
- **Giao diện & Video:** `streamlit==1.67.0`, `av==17.1.0`, `opencv-python==5.0.0.93`, `lap==0.5.12`
- **Thư viện phụ trợ:** `numpy==2.5.4`, `pandas==2.3.3`, `pillow==13.0.0`, `PyYAML==6.0.3`

### Cài đặt môi trường

```powershell
python -m venv .venv_helmet
.\.venv_helmet\Scripts\Activate.ps1

# 1. Cài PyTorch hỗ trợ CUDA 12.6 (hoặc bản CPU tương ứng tại pytorch.org)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126

# 2. Cài các thư viện còn lại theo danh sách khóa
pip install -r release/exp4_pilot_c_final/requirements_release.txt
```

---

## 3. Tải Checkpoint & Cách gắn / chạy Inference

### 3.1. Thông tin Checkpoint EXP4 Pilot C
- **Đường dẫn trong gói bàn giao:** `release/exp4_pilot_c_final/weights/best.pt`
- **Dung lượng:** `52.030.580` bytes (`49,62 MiB`)
- **SHA-256:** `403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378`

> **Lưu ý phân phối qua GitHub:** Vì file trọng số ~49,62 MiB nằm sát ngưỡng cảnh báo 50 MiB của GitHub, file `weights/best.pt` được khuyến nghị phân phối qua **GitHub Releases** (hoặc **Git LFS**) thay vì commit trực tiếp vào lịch sử Git thông thường. Sau khi tải về, đặt file vào `release/exp4_pilot_c_final/weights/best.pt` và kiểm tra khớp `SHA256SUMS.txt`.

Kiểm tra nhanh SHA-256 trên PowerShell:
```powershell
Get-FileHash .\release\exp4_pilot_c_final\weights\best.pt -Algorithm SHA256
```

### 3.2. Chạy inference ảnh đơn bằng Python (Ultralytics / TV1)

```python
from ultralytics import YOLO

model = YOLO("release/exp4_pilot_c_final/weights/best.pt")
results = model.predict(
    source="path/to/image.jpg",
    imgsz=640,
    conf=0.25,
    iou=0.70,
    max_det=300,
    device="0",  # hoặc "cpu"
)
for r in results:
    print(r.names)
    print(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)
```

### 3.3. Gắn Pilot C vào bản thử nghiệm Demo V29 (không sửa mặc định V25)

Mặc định của `RUN_DEMO.ps1` và `experiments/v29_video_ab_demo/runtime.py` vẫn giữ **V25**. Để thử nghiệm Pilot C trên tiến trình riêng hoặc nhánh thử nghiệm, dùng module mẫu `release/exp4_pilot_c_final/configs/pilot_c_demo_runtime_override.py`:

```python
from release.exp4_pilot_c_final.configs.pilot_c_demo_runtime_override import register_pilot_c

# Thêm tùy chọn PILOT_C vào registry trong tiến trình hiện tại (giữ V25 làm mặc định):
register_pilot_c(make_default=False)
```

Hoặc chạy lại script kiểm thử tích hợp cô lập (smoke test trên 1 ảnh DEV + 30 frame clip DEV):
```powershell
.\.venv_v25_trial\Scripts\python.exe release/exp4_pilot_c_final/smoke_test/run_pilot_c_smoke_test.py
```

---

## 4. Kết quả Validation trên tập phát triển `DEV44` (KHÔNG phải Test độc lập)

- **Dữ liệu huấn luyện Pilot C:** 179 ảnh / 1.749 bbox (`[749, 156, 96, 679, 69]`), khởi tạo từ Pilot A `best.pt`, `AdamW`, `lr0=5e-5`, `batch=4`, `imgsz=640`, `seed=42`, thực chạy **8 epoch**, **best epoch = 4** (`early_stopped=True`).
- **Tập đánh giá `DEV44`:** 44 ảnh / 677 bbox (`[300, 55, 22, 260, 40]`), giao thức đồng nhất: AP tại `conf=0.001`, chẩn đoán lỗi tại `conf=0.25`, `IoU/NMS=0.70`, `imgsz=640`, FP32.

| Model | Precision (PR) | Recall (PR) | mAP50 (`DEV44`) | mAP50–95 (`DEV44`) | Train–DEV44 Gap mAP50 |
|---|---:|---:|---:|---:|---:|
| PILOT_A | 42.85% | 47.85% | 44.50% | 26.15% | 43.60 điểm % |
| PILOT_B | 51.85% | 47.32% | 45.20% | 26.68% | 42.41 điểm % |
| **PILOT_C (chọn)** | **53.48%** | **44.11%** | **47.65%** | **27.62%** | **33.93 điểm %** |
| PILOT_D | 58.99% | 43.08% | 45.96% | 27.28% | 38.62 điểm % |

**Chi tiết từng class của EXP4 Pilot C trên `DEV44`:**

| Class | GT bbox | Box-P | AP50 | AP50–95 | Recall (eval) | TP / FP / FN (`conf=0.25`) |
|---|---:|---:|---:|---:|---:|---|
| `motorcycle` | 300 | 67.40% | 77.50% | 50.46% | 78.57% | 237 / 104 / 63 |
| `pillion_helmet` | 55 | 30.52% | 17.80% | 9.92% | 18.18% | 8 / 10 / 47 |
| `pillion_no_helmet` | 22 | 63.89% | 38.43% | 21.85% | 27.27% | 4 / 4 / 18 |
| `rider_helmet` | 260 | 56.93% | 63.01% | 33.75% | 66.54% | 165 / 120 / 95 |
| `rider_no_helmet` | 40 | 48.69% | 41.49% | 22.13% | 30.00% | 10 / 5 / 30 |

---

## 5. Giới hạn & Tình huống Model còn nhận diện sai

1. **Chưa qua tập TEST độc lập (`FINAL_TEST_PENDING`)**: `DEV44` là ảnh web không rõ camera/scene và đã được dùng nhiều lần để chọn checkpoint, nên các chỉ số trên **chỉ mang giá trị phát triển**, không phản ánh độ chính xác tổng quát trên camera thực tế mới.
2. **Lớp `pillion_helmet` và các lớp không đội mũ còn yếu**:
   - `pillion_helmet` trên `DEV44` chỉ đạt `AP50 = 17.80%` (`TP 8/55` tại `conf=0.25`).
   - Có **21** trường hợp `no_helmet → helmet` trên `DEV44` tại `conf=0.25` (rủi ro bỏ lọt vi phạm), và `pillion_no_helmet` chỉ có 22 mẫu GT (`TP 4/22`).
3. **Nhầm vai trò `rider` / `pillion`**: Trên `DEV44` tại `conf=0.25`, Pilot C còn **22** ca `pillion → rider` và **6** ca `rider → pillion`. Ngay trên clip `DEV` (frame 601), Pilot C vẫn gán `rider_helmet` (conf `0.8869`) cho người ngồi sau ở lớp raw YOLO (pipeline final giữ `UNKNOWN / REVIEW`).
4. **Cảnh đông & đầu kích thước nhỏ**: Tại `imgsz=640`, đầu nhỏ (<16 px) hoặc bị che khuất dễ bị bỏ sót (`145/377` đầu GT chưa ghép được ở `conf=0.25`); còn `69` bbox `motorcycle` bao phủ `≥ 2` tâm xe GT trong cảnh ùn tắc.

---

## 6. Giấy phép & Quyền phân phối

- **Mã nguồn / Framework huấn luyện & suy luận:** Thư viện `ultralytics` phát hành theo giấy phép **AGPL-3.0**. Khi phân phối công khai mã nguồn hoặc mô hình tích hợp trên GitHub, cần tuân thủ điều khoản AGPL-3.0 (công khai mã nguồn tương ứng hoặc mua giấy phép thương mại từ Ultralytics).
- **Dữ liệu huấn luyện (KHÔNG phân phối trong repo công khai):** Bộ dữ liệu tổng hợp từ Roboflow Helmet v4 (`CC BY 4.0`), HELMET OSF (`CC BY 4.0`), Wikimedia Commons (`CC BY-SA 4.0`) và các ảnh tự thu thập/gán nhãn nội bộ của nhóm (`TV3`, `TV4`, `M58`, `HOC`, `T30`, `B39`, `B115` — chưa có xác nhận phát hành công khai). Do đó, **tuyệt đối không đẩy ảnh thô, dataset hoặc video thực tế lên GitHub công khai**.

# Hệ thống Phát hiện Xe máy & Vi phạm Mũ bảo hiểm (`V1 — EXP4 Pilot C & Demo V29`)

> **Tuyên bố đánh giá bắt buộc:** *"Đây là kết quả đánh giá trên Provisional Holdout Test đã kiểm tra trùng lặp và duyệt nhãn. Tính độc lập theo nguồn/video gốc chưa được chứng nhận đầy đủ. Kết quả không được đồng nhất với independent external test."*  
> **Trạng thái kiểm định độc lập:** **`FINAL_TEST_PENDING`** · **Mô hình mặc định Demo:** **`V25`** · **Mô hình nghiên cứu EXP4 cuối:** **`PILOT_C`**

### Thông tin nhóm thực hiện
- **Môn học:** Đồ án Học máy và Ứng dụng
- **Sinh viên thực hiện:** Huỳnh Gia Huy, Nguyễn Thành Phát, Phan Thanh Tú, Huỳnh Trí Minh
- **Giảng viên hướng dẫn:** ThS. Nguyễn Thái Anh
- **Đơn vị:** Khoa Công nghệ Thông tin, Trường Công nghệ Văn Lang, Trường Đại học Văn Lang

---

## 1. Giới thiệu đề tài

Hệ thống hỗ trợ phát hiện xe máy, vị trí người điều khiển / người ngồi sau và trạng thái đội mũ bảo hiểm trên **ảnh tĩnh** và **video** thông qua giao diện web Streamlit (`V29` tích hợp `EXP4 Pilot C`), kết hợp detector **YOLOv8m** với pipeline kiểm định vùng đầu (`TV2` MobileNetV3-Small), khôi phục người & kiểm tra xung đột phương tiện (`TV3` YOLOv8n), và theo dõi đối tượng (`ByteTrack` tách riêng 3 pool Xe `B` / Đầu `H` / Người recovery `R`).

Mọi trạng thái nhạy cảm được gắn nhãn **quan sát / cần xem xét (`UNKNOWN` / `REVIEW`)** thay vì tự động kết luận vi phạm hành chính khi thiếu bằng chứng.

---

## 2. Bài toán YOLOv8m & Quy ước 5 Class

| Class ID | Tên class | Màu hiển thị | Ý nghĩa quy ước |
|---:|---|---|---|
| `0` | `motorcycle` | Xanh dương | Cụm xe máy và người ngồi trên xe |
| `1` | `pillion_helmet` | Xanh lá | Vùng đầu người ngồi sau **có** mũ bảo hiểm |
| `2` | `pillion_no_helmet` | Cam | Vùng đầu người ngồi sau **không** đội mũ bảo hiểm |
| `3` | `rider_helmet` | Tím | Vùng đầu người điều khiển **có** mũ bảo hiểm |
| `4` | `rider_no_helmet` | Đỏ | Vùng đầu người điều khiển **không** đội mũ bảo hiểm |

*(Trong video pipeline, người do module recovery phát hiện dùng khung màu xám và `TRACK_MEMORY` dùng khung nét đứt.)*

---

## 3. Cấu trúc dự án

```text
motorcycle-helmet-violation-detection/
├── RUN_DEMO.ps1                         # Launcher PowerShell chính thức (cổng 8519, preflight SHA-256)
├── README.md                            # Tài liệu tổng quan & hướng dẫn vận hành V1
├── LICENSE                              # Giấy phép GNU AGPL-3.0 chuẩn (áp dụng cho mã nguồn; không áp dụng cho dữ liệu/weights)
├── LICENSE_NOTICES.md                   # Thông báo phạm vi giấy phép, thư viện bên thứ ba, weights & dữ liệu
├── requirements.txt                     # Danh sách thư viện nền
├── configs/                             # Cấu hình lớp, detector & audit Roboflow (.yaml)
├── src/                                 # Mã nguồn chuẩn bị dữ liệu (data_prep) và detector (TV1)
├── tests/                               # Bộ unit tests dữ liệu & detector API (22 file)
├── experiments/
│   ├── v29_video_ab_demo/               # Ứng dụng Streamlit chính (app.py, runtime.py, image_demo.py, engine.py, backend_adapter.py, test_demo.py)
│   └── v27_video_trial/                 # Pipeline TV1–TV3 & ByteTrack (lap==0.5.12 cài từ pip), weights/README.md (không .pt)
├── datasets/                            # Metadata, thống kê split, provenance & hướng dẫn tái lập (không chứa ảnh/video raw)
├── docs/
│   ├── pilot_c_overfitting_analysis/    # Báo cáo learning curves, Early Stopping, phân tích overfitting & giả thuyết V2
│   ├── provisional_holdout_eval/        # Tổng hợp số liệu & confusion matrix Provisional Holdout Test
│   └── *.md                             # Tài liệu kỹ thuật khảo sát & QA
└── release/exp4_pilot_c_final/          # Hồ sơ bàn giao EXP4 Pilot C (metrics DEV44, smoke test, configs portable, weights/README.md)
```

---

## 4. Yêu cầu môi trường

Cấu hình đã xác minh chạy thực tế trên **Windows 11 + GPU NVIDIA GeForce RTX 4060 Laptop (CUDA 12.6)**:
- **Python:** `3.12.2`
- **PyTorch / torchvision:** `torch==2.6.0+cu126`, `torchvision==0.21.0+cu126` (hoặc bản CPU tương ứng)
- **Thư viện chính:** `ultralytics==8.4.182`, `streamlit==1.67.0`, `av==17.1.0`, `opencv-python==5.0.0.93`, `numpy==2.5.4`, `pandas==2.3.3`, `pillow==13.0.0`, `PyYAML==6.0.3`, `lap==0.5.12` (cài trực tiếp qua `requirements_release.txt`, không vendor binary `.pyd` trong Git)

---

## 5. Hướng dẫn cài đặt

> **Cảnh báo quan trọng sau khi `git clone`:** Repository **không kèm file trọng số `.pt`** (do dung lượng và quyền phân phối dữ liệu huấn luyện). **Bạn chưa thể chạy inference ngay sau `git clone`** nếu chưa đặt đủ các file `.pt` hợp lệ vào đúng đường dẫn cục bộ như mục 13 (hệ thống sẽ chặn khởi chạy tại bước kiểm tra SHA-256 thay vì tự tải hay fallback).

```powershell
# 1. Tạo và kích hoạt môi trường ảo Python 3.12
python -m venv .venv_v25_trial
.\.venv_v25_trial\Scripts\Activate.ps1

# 2. Cài đặt PyTorch hỗ trợ CUDA 12.6 (hoặc chọn wheel CPU tại pytorch.org)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126

# 3. Cài đặt các dependency đã khóa của bản phát hành (gồm lap==0.5.12 & tracking runtime)
pip install -r release/exp4_pilot_c_final/requirements_release.txt

# 4. Chạy bộ kiểm thử portable không cần raw images, thư mục reports/ hay trọng số .pt:
python -m pytest tests --ignore=tests/test_detector_experimental_v20.py --ignore=tests/test_helmet_multisite_cvat.py --ignore=tests/test_helmet_multisite_pilot.py --ignore=tests/test_helmet_pillion_confirmation.py --ignore=tests/test_helmet_smart_crop_final.py --ignore=tests/test_helmet_smart_crop_pilot.py --ignore=tests/test_helmet_smart_crop_remaining.py -v
python -m pytest experiments/v29_video_ab_demo -k "not registry_and_default and not real_video and not identical_before_and_after" -v
# (7 file audit dữ liệu/checkpoint còn lại trong tests/ và 3 test phụ thuộc file nội bộ trong v29 chỉ chạy khi có bản dữ liệu + trọng số cục bộ)
```

---

## 6. Hướng dẫn chạy demo ảnh & video (`http://localhost:8519`)

Sau khi đã đặt đủ trọng số `.pt` ở mục 13:

```powershell
# Kiểm tra preflight trước (xác minh SHA-256 checkpoint, thư viện & nạp 5 class PILOT_C; không mở server)
powershell -NoProfile -ExecutionPolicy Bypass -File .\RUN_DEMO.ps1 -CheckOnly

# Khởi động demo Streamlit chính tại http://localhost:8519
powershell -NoProfile -ExecutionPolicy Bypass -File .\RUN_DEMO.ps1
```

Mở **`http://localhost:8519`** trên trình duyệt:
- **Tab `Nhận diện ảnh`:** Tải file `JPG / JPEG / PNG`, chọn model ở sidebar, nhấn **Nhận diện ảnh** (`imgsz=640`, `conf=0.25`, `IoU=0.70`, chạy YOLO đơn khung) và tải ảnh kết quả PNG (`{MODEL}_result.png`).
- **Tab `Nhận diện video`:** Tải file `MP4 / WebM / MOV / MKV` (yêu cầu kích thước chẵn, pixel vuông, không rotation metadata), chọn stride **Phân tích mỗi N frame** và **Giới hạn frame** (`0` = toàn bộ video; mặc định `300`, gợi ý `30` frame khi trình diễn ngắn — đây là chế độ xử lý xong rồi xem lại, **không cam kết realtime**), rồi tải `{MODEL}_{raw,tracking,final}.mp4`, `{MODEL}_TRACKS.csv`, `FAILURE_CASES.csv`, `SUMMARY.json`. *(Lưu ý: phiên bản V1 không hỗ trợ webcam/camera trực tiếp.)*
- **Dừng server:** Nhấn **`Ctrl + C`** ngay tại cửa sổ PowerShell đang chạy launcher (chỉ đóng tab trình duyệt sẽ **không** dừng server; không dừng giữa lúc đang ghi MP4).

### Ghi chú vận hành, định dạng xuất & giới hạn hiển thị Demo
- **Nhãn ID & Tracking:** `H` = đầu (`head`), `B` = xe (`bike`), `R` = người recovery (`person recovery`). Mã ví dụ `ID:H46` là mã vết tạm thời `46` (tách biệt hoàn toàn với độ tin cậy `conf=0.46`); ID có thể thay đổi khi mất detection hoặc che khuất, **không phải** nhận dạng danh tính cá nhân.
- **Trạng thái hiển thị:** `TRACK_MEMORY` (viền nét đứt) giữ quan sát gần nhất khi tạm mất vết và gắn `UNKNOWN / REVIEW`. Khi `stride N > 1`, các frame bỏ qua giữ nguyên ảnh gốc kèm nhãn `NOT ANALYZED` và không điền bbox giả.
- **Định dạng xuất & lưu trữ:** Kết quả phiên chạy lưu cục bộ dưới `reports/v29_video_ab_demo/runs/` (được `.gitignore` bỏ qua). File `{MODEL}_TRACKS.csv` lưu từng đối tượng ở tầng `final/tracking` (không phải mỗi frame 1 dòng); raw từng frame nằm trong `{MODEL}_FRAMES.jsonl` và trạng thái từng frame (kể cả frame rỗng) nằm trong `TIMELINE.jsonl`. Video MP4 xuất ra giữ nguyên kích thước/timeline nhưng **không có âm thanh**.
- **Diễn giải & sự cố vận hành:** `Confidence` không phải accuracy và số detection nhiều hơn không chứng minh model chính xác hơn. Nếu hết VRAM GPU, đóng ứng dụng GPU khác, chạy từng model thay vì so sánh 3 cột hoặc chuyển `CPU` (không hạ ngưỡng để làm đẹp kết quả). Nếu trình duyệt không phản hồi khi tải nhiều MP4 lớn liên tiếp, nhấn `F5` và mở lại lượt đã hoàn tất để tải.

---

## 7. Bốn lựa chọn mô hình trong Demo

Trong sidebar **Model** của `experiments/v29_video_ab_demo/app.py`:
1. **`V25` (`V25 — Mặc định`)**: Mô hình nền ổn định mặc định khi mở ứng dụng.
2. **`EXP2`**: Mô hình thử nghiệm đối chứng nhánh mix EXP2.
3. **`EXP3`**: Mô hình thử nghiệm đối chứng nhánh mix EXP3.
4. **`PILOT_C` (`PILOT_C — EXP4 Final Research`)**: Checkpoint cuối nhánh nghiên cứu EXP4 (epoch 4, SHA-256 `403e8e47...`).

*(Chức năng checkbox **"So sánh cả ba model trên cùng frame (V25 / EXP2 / EXP3)"** trong tab video vẫn giữ nguyên so sánh 3 model nền để bảo toàn đối chứng, không tự động gộp `PILOT_C`.)*

---

## 8. `V25` mặc định & `EXP4 Pilot C`

- **`DEFAULT_MODEL = 'V25'`** giữ nguyên làm mặc định trong `experiments/v29_video_ab_demo/runtime.py` và được kiểm tra bắt buộc bởi `RUN_DEMO.ps1`.
- **`PILOT_C`** được chọn thủ công trong UI cho cả tab ảnh và tab video; khi `PILOT_C` (hoặc bất kỳ checkpoint nào) bị thiếu hoặc sai SHA-256, `backend_adapter.py` từ chối chạy (`BackendUnavailable`, *No fallback to V25 or COCO*) chứ không âm thầm chuyển về `V25`.

---

## 9. Kết quả Đánh giá Provisional Holdout (`EXP4 Pilot C`)

Đánh giá **1 lượt duy nhất** bằng Ultralytics `8.4.182`, GPU RTX 4060 Laptop, `imgsz=640`, FP32, AP tại `conf=0.001`, chẩn đoán TP/FP/FN tại `conf=0.25, IoU=0.50`:

| Lát cắt | Số ảnh | GT Bbox | Precision (`0.001`) | Recall (`0.001`) | mAP50 | mAP50–95 | TP / FP / FN (`0.25`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Slice A — ALL QA-PASS** | **149** | **668** | **44.81%** | **50.67%** | **46.16%** | **25.46%** | `390 / 274 / 278` |
| **Slice B — SCENE-DEDUP** | **123** | **470** | **49.75%** | **53.26%** | **50.32%** | **31.14%** | `283 / 187 / 187` |
| *(Đối chứng: 26 frame dư đa-frame)* | 26 | 198 | 28.10% | 37.99% | 31.51% | 12.54% | `107 / 87 / 91` |

Chi tiết từng class (Slice A / Slice B AP50): `motorcycle` `86.08% / 86.33%`, `rider_helmet` `51.87% / 58.52%`, `rider_no_helmet` `51.52% / 54.54%`, `pillion_no_helmet` `29.69% / 31.51%`, `pillion_helmet` `11.63% / 20.68%`.  
Xem đầy đủ tại [docs/provisional_holdout_eval/PROVISIONAL_TEST_PUBLIC_SUMMARY.md](docs/provisional_holdout_eval/PROVISIONAL_TEST_PUBLIC_SUMMARY.md).  
**Trạng thái kiểm định nguồn độc lập:** **`FINAL_TEST_PENDING`**.

### Đối chiếu 4 vòng EXP4 trên `DEV44` & Hiệu năng Smoke Test (`PILOT_C`)

Đánh giá đồng nhất trên **`DEV44`** (`44` ảnh / `677` bbox, không phải tập test độc lập — xem chi tiết tại [MODEL_METRICS_DEV44_ABCD.csv](release/exp4_pilot_c_final/metrics/MODEL_METRICS_DEV44_ABCD.csv) và [TRAIN_DEV44_GAP_ABCD.csv](release/exp4_pilot_c_final/metrics/TRAIN_DEV44_GAP_ABCD.csv)):

| Model | Precision (%) | Recall (%) | mAP50 (%) | mAP50:95 (%) | Gap TRAIN–DEV44 mAP50 / mAP50:95 (pp) |
|---|---:|---:|---:|---:|---:|
| **`PILOT_A`** | `42.85` | `47.85` | `44.50` | `26.15` | `43.60 / 39.12` |
| **`PILOT_B`** | `51.85` | `47.32` | `45.20` | `26.68` | `42.41 / 40.72` |
| **`PILOT_C`** | `53.48` | `44.11` | `47.65` | `27.62` | `33.93 / 31.89` |
| **`PILOT_D`** | `58.99` | `43.08` | `45.96` | `27.28` | `38.62 / 36.12` |

`PILOT_C` được chọn làm checkpoint nghiên cứu cuối vì đạt `mAP50` (`47.65%`) và `mAP50:95` (`27.62%`) cao nhất đồng thời có khoảng cách `TRAIN–DEV44` thấp nhất (`33.93` điểm % mAP50 / `31.89` điểm % mAP50:95), cân bằng tốt hơn giữa Precision và tỷ lệ lỗi vai trò/dương tính giả so với `PILOT_B` và `PILOT_D`.

- **Smoke test tab ảnh (`PILOT_C`, RTX 4060 Laptop GPU, [SMOKE_TEST_RESULT.json](release/exp4_pilot_c_final/smoke_test/SMOKE_TEST_RESULT.json)):** Ảnh mẫu `EVAL_001.jpg` (`30` detections) có độ trễ cold-start gồm nạp model là `4576.36 ms` và độ trễ warm là `76.98 ms` (`12.99 FPS`).
- **Smoke test tab video (`DEV_source541_720_lossless.mkv`, `30` frame):** Detector thô đạt `17.96 FPS`, nhưng khi chạy toàn chuỗi TV1–TV3 + `VideoTracking` tốc độ đạt `2.26 FPS` (chưa encode) và `1.97 FPS` toàn chuỗi kèm encode MP4 (`15.25 s` cho `30` frame), giải thích vì sao tab video chạy ở chế độ **xử lý xong rồi xem lại (offline)** thay vì realtime.

---

## 10. Early Stopping & Learning Curves (`EXP4 Pilot C`)

- **Thiết lập & thực thi xác minh từ log gốc:** `epochs=20` tối đa, `patience=4`, `AdamW` (`lr0=5e-5`, `lrf=0.1`, `batch=4`, `imgsz=640`, `seed=42`). Thực chạy **8 epoch**, đạt đỉnh tại **`best_epoch = 4`** (`mAP50=47.68%`, `mAP50–95=27.64%`, `val/cls_loss=1.06795` trên `DEV44`) rồi dừng sớm sau epoch 8 vì 4 epoch liên tiếp (`5..8`) không vượt fitness `0.2764`.
- Xem chi tiết biểu đồ loss/mAP/LR và đối chiếu log tại [docs/pilot_c_overfitting_analysis/TRAINING_CURVES_REPORT.md](docs/pilot_c_overfitting_analysis/TRAINING_CURVES_REPORT.md) và [docs/pilot_c_overfitting_analysis/EARLY_STOPPING_VERIFICATION.md](docs/pilot_c_overfitting_analysis/EARLY_STOPPING_VERIFICATION.md).

---

## 11. Hạn chế Mô hình & Phân tích Overfitting

1. **Dấu hiệu Training Overfitting (`POSSIBLE / MILD`):** Sau epoch 4, `train/cls_loss` tiếp tục giảm (`0.66290 -> 0.59073`) trong khi `val/cls_loss` tăng nhẹ (`1.06795 -> 1.11721`), nhưng với 8 epoch thì đây chưa phải bằng chứng phân kỳ nặng kéo dài.
2. **Generalization Gap (`33.93 điểm %` mAP50 trên DEV44):** Pilot C đạt `81.58%` mAP50 trên tập TRAIN (`179` ảnh) so với `47.65%` trên `DEV44` (`44` ảnh chọn lọc phát triển) — một phần lớn do quy mô train nhỏ, lệ thuộc họ camera (`66/179` ảnh `NVR154`), mất cân bằng lớp (`rider_helmet` gấp `9.84×` `rider_no_helmet`), và độ dày đặc cảnh khác nhau (`~9.77` vs `~15.39` bbox/ảnh).
3. **Điểm nghẽn lớp `pillion_*` và `no_helmet`:** Trên Provisional Slice A tại `conf=0.25` vẫn còn `49` lỗi nhầm vai trò `rider <-> pillion` (`44` ở Slice B), `20` lỗi bỏ lọt `no_helmet -> helmet` (`15` ở Slice B), và `26` frame dư CCTV cầu vượt sinh `39` FP nền thành `pillion_helmet`.
Xem đầy đủ tại [docs/pilot_c_overfitting_analysis/OVERFITTING_ANALYSIS.md](docs/pilot_c_overfitting_analysis/OVERFITTING_ANALYSIS.md).

---

## Experimental Results — V1/V2 Research

> **Phạm vi đo lường bắt buộc:** **Tất cả metric trong bảng và biểu đồ so sánh `Pilot C` với `V2-01` / `V2-02` / `V2-04` đều đo trên `DEV44`.**  
> `DEV44` gồm **44 ảnh / 677 bbox** và là **validation set** dùng trong quá trình phát triển và lựa chọn mô hình — **không phải independent test**.  
> Kết quả **Provisional Holdout V1** tại [Mục 9](#9-k%E1%BA%BFt-qu%E1%BA%A3-%C4%91%C3%A1nh-gi%C3%A1-provisional-holdout-exp4-pilot-c) (`149` ảnh Slice A / `123` ảnh Slice B) là một nhóm kết quả riêng, **không** thuộc bảng so sánh V2 trên `DEV44` và không được trộn lẫn với `TRAIN179` hoặc `DEV44`.

### 1. V1 Pilot C Validation Baseline

- Checkpoint V1 cuối nhánh EXP4 (`EXP4-PILOT-C_20261127`, `best_epoch = 4`, Early Stopping sau `epoch = 8` với `patience = 4`) đạt trên tập validation **`DEV44`** (đánh giá thống nhất standalone `conf=0.001, iou=0.70, imgsz=640`):
  - **Precision:** `53.48%` · **Recall:** `44.11%` · **mAP50:** `47.65%` · **mAP50–95:** `27.62%`
- Hai biểu đồ dưới đây vẽ trực tiếp từ log huấn luyện thật 8 epoch (`results.csv`), mỗi điểm tương ứng một epoch thực chạy (không nội suy, không làm mượt):

![V1 Pilot C loss curves](docs/assets/plots/v1_pilot_c_loss_curves.png)

![V1 Pilot C mAP curves](docs/assets/plots/v1_pilot_c_map_curves.png)

### 2. V2 Experimental Comparison

So sánh có kiểm soát giữa `V1 / Pilot C` và các thử nghiệm `V2` trên cùng tập validation **`DEV44`** (`44` ảnh, `677` bbox, `conf=0.001, iou=0.70, imgsz=640`):

| Model | Thay đổi chính | Precision (%) | Recall (%) | mAP50 (%) | mAP50–95 (%) | Kết luận nghiên cứu |
|---|---|---:|---:|---:|---:|---|
| **`Pilot C`** | V1 Baseline (`EXP4-PILOT-C`) | `53.48` | `44.11` | `47.65` | `27.62` | V1 baseline |
| **`V2-01 Mosaic`** | `mosaic: 0.0 -> 0.5` | `46.34` | `47.08` | `43.84` | `25.82` | `NOT_IMPROVED` |
| **`V2-02 Freeze`** | `freeze: null -> 10` | `50.05` | `42.82` | `44.39` | `26.43` | `NOT_IMPROVED` |
| **`V2-03 H1`** | Clean train data expansion | `—` | `—` | `—` | `—` | `DATA_PREPARATION_BLOCKED` *(chưa train)* |
| **`V2-04 H2`** | Class weighting (`H2`) | `62.12` | `41.36` | `48.47` | `28.49` | `MIXED_UNCERTAIN` *(chưa promotion)* |

![DEV44 model comparison](docs/assets/plots/dev44_model_comparison.png)

- `V2-01 Mosaic` và `V2-02 Freeze` đều **không cải thiện tổng mAP** trên `DEV44` so với `Pilot C`.
- `V2-04 H2` tăng Precision (`53.48% -> 62.12%`) và tăng nhẹ `mAP50` (`+0.82` điểm %) / `mAP50–95` (`+0.86` điểm %), **nhưng làm giảm Recall từ `44.11%` xuống `41.36%` (`-2.75` điểm %)**; chưa đủ bằng chứng cho thấy vượt trội ổn định hơn `Pilot C`.

### 3. Per-Class AP50 Comparison

So sánh AP50 đầy đủ cả **5 class** trên `DEV44` (`44` ảnh, `677` ground-truth bbox) giữa `Pilot C` và `V2-04`:

| Class | GT Instances | Pilot C AP50 (%) | V2-04 AP50 (%) | Delta H2 − Pilot C (pp) |
|---|---:|---:|---:|---:|
| `motorcycle` | `300` | `77.50` | `77.29` | `-0.21` |
| `rider_helmet` | `260` | `63.01` | `60.93` | `-2.07` |
| `rider_no_helmet` | `40` | `41.49` | `41.06` | `-0.43` |
| `pillion_no_helmet` | `22` | `38.43` | `41.88` | `+3.45` |
| `pillion_helmet` | `55` | `17.80` | `21.17` | `+3.37` |

![Per-class AP50 comparison](docs/assets/plots/per_class_ap50_comparison.png)

*(Hai class thiểu số `pillion_helmet` và `pillion_no_helmet` tăng trên `DEV44`, trong khi `rider_helmet`, `rider_no_helmet` và `motorcycle` giảm nhẹ.)*

### 4. Bootstrap Uncertainty

Đánh giá độ bất định bằng **2.000 paired bootstrap replicates** theo ảnh trên `44` ảnh `DEV44` (hai mô hình `V2-04` và `Pilot C` dùng cùng chỉ số ảnh trong từng lần lấy mẫu, `seed=20261129`; đây là kiểm tra độ ổn định trên validation set, **không phải** kiểm định independent test):

| Metric | Pilot C | V2-04 H2 | Delta (H2 − Pilot C) | Khoảng bất định 95% | Tỉ lệ replicate > 0 |
|---|---:|---:|---:|---|---:|
| **`mAP50`** | `47.65%` | `48.47%` | **`+0.82 pp`** | **`[-0.69, +2.85] pp`** | `82.75%` |
| **`mAP50–95`** | `27.62%` | `28.49%` | **`+0.86 pp`** | **`[-0.28, +2.19] pp`** | `92.70%` |
| *`Precision` (tham khảo)* | `53.48%` | `62.12%` | `+8.64 pp` | `[-12.87, +23.62] pp` | `82.90%` |
| *`Recall` (tham khảo)* | `44.11%` | `41.36%` | `-2.75 pp` | `[-7.13, +9.13] pp` | `32.65%` |

![V2-04 bootstrap uncertainty](docs/assets/plots/v2_04_bootstrap_95ci.png)

- **Both intervals include zero; improvement is not established as stable.** Kết luận thống kê của `V2-04` là **`MIXED_UNCERTAIN`**.

### 5. Research Limitations

1. **`DEV44` không phải tập test độc lập:** Mọi so sánh `V1` vs `V2` ở trên đều trên validation set nội bộ `44` ảnh / `677` bbox; trạng thái kiểm định nguồn độc lập toàn cục vẫn là **`FINAL_TEST_PENDING`**.
2. **Chưa có thử nghiệm V2 nào được promotion:** `V2-01` và `V2-02` không cải thiện tổng mAP; `V2-03 H1` đang dừng ở **`DATA_PREPARATION_BLOCKED`** (chưa train); `V2-04` cho kết quả **`MIXED_UNCERTAIN`** (giảm Recall `44.11% -> 41.36%`, suy giảm nhẹ ở các lớp `rider_*`/`motorcycle`, khoảng bất định 95% chứa `0`) nên **chưa được promotion**.
3. **Vấn đề overfitting và generalization chưa được giải quyết:** Khoảng cách hiệu năng giữa `TRAIN179` (`81.58%` mAP50) và `DEV44` (`47.65%` mAP50) vẫn còn lớn và chưa có bằng chứng chứng minh cải thiện generalization độc lập.
4. **Cấu hình mặc định không thay đổi:** Mô hình mặc định demo vẫn là **`V25`** và checkpoint nghiên cứu `EXP4` đã công bố vẫn là **`PILOT_C`**.

---

## 12. Dataset, Nguồn dữ liệu & License

- Toàn bộ dữ liệu ảnh/nhãn/video **không** được commit lên repo này vì chứa dữ liệu nội bộ chưa cấp quyền công khai và `31` ảnh stock/watermark trong lô Provisional Holdout.
- Chi tiết thống kê split, nguồn tham chiếu (`HELMET OSF CC BY 4.0`, `Roboflow Helmet v4 CC BY 4.0`, dữ liệu nội bộ) và hướng dẫn tái lập nằm tại [datasets/DATASETS_README.md](datasets/DATASETS_README.md).
- Giấy phép phần mềm cho **mã nguồn code do nhóm tạo ra** và phần kết hợp chịu nghĩa vụ `ultralytics` là **GNU AGPL-3.0** tại [LICENSE](LICENSE) *(**không** áp dụng cho dataset thô, ảnh/video bên thứ ba, thư viện bên thứ ba hay trọng số `.pt` ngoài Git)*; xem thông báo quyền tác giả và danh sách dependency tại [LICENSE_NOTICES.md](LICENSE_NOTICES.md).

---

## 13. Cách chuẩn bị Checkpoint để chạy Demo

Để `RUN_DEMO.ps1` vượt qua bước kiểm tra SHA-256, đặt đủ 7 file `.pt` sau vào đúng vị trí cục bộ (khuyến nghị kiểm tra bằng `Get-FileHash <path> -Algorithm SHA256`):

| Model / Thành phần | Đường dẫn cục bộ bắt buộc | Kích thước | SHA-256 |
|---|---|---:|---|
| **`V25` (Mặc định)** | `runs/v25_yolov8m_trial/train/weights/best.pt` | `52.030.196` B | `be11674c079341284e3299fee1a01e97122dfbee3fc745f6c92da67d8aa3bfe6` |
| **`EXP2`** | `runs/v29_mix_exp2/V29-MIX-EXP2/weights/last.pt` | `259.087.890` B | `d6682b3c5435256481aa0254585b6e08b09444c6350557413f0327b3a6f71fe4` |
| **`EXP3`** | `runs/v29_mix_exp3/V29-MIX-EXP3/weights/last.pt` | `259.087.890` B | `1f2c320d26b7b3e285d1926dd55b64c8ad4b13f8993e9fc1bf93e1aee83b892b` |
| **`PILOT_C` (EXP4 Final)** | `release/exp4_pilot_c_final/weights/best.pt` | `52.030.580` B | `403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378` |
| **TV1 V20 Config Adapter Base** | `experiments/v27_video_trial/weights/det_v1_experimental_v20.pt` | `52.097.170` B | `70e6051c40609dd61496351fb88fdaf279bf1334f60040950307eed8d6f5506b` |
| **TV2 Head Classifier** | `experiments/v27_video_trial/weights/head_best_calibrated.pt` | `6.213.479` B | `4aa72920b51fc41078ebd2eae24605350e6fbb1677a552d9e12ae25ca5845c29` |
| **COCO Recovery / CrossCheck** | `experiments/v27_video_trial/weights/yolov8n.pt` | `6.549.796` B | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |

*(Ghi chú: Không dùng biến thể tự động tải checkpoint khi thiếu file; nếu chỉ dùng lại cho nghiên cứu nội bộ của nhóm, nhận các file trọng số từ gói bàn giao riêng tư tương ứng. Chỉ phát hành qua GitHub Releases sau khi hoàn tất rà soát bản quyền dữ liệu huấn luyện.)*

---

## 14. Hướng phát triển V2

1. Bổ sung dữ liệu thực địa đa góc quay được Blind QA cho 3 lớp yếu (`pillion_helmet`, `pillion_no_helmet`, `rider_no_helmet`), giới hạn 1–2 frame/clip ở góc CCTV cao.
2. Đồng bộ Blind QA cho `163` ảnh TRAIN kế thừa cũ và rà soát đối tượng sát biên ảnh.
3. Thu thập tập **Independent External Test** mới có đầy đủ nguồn camera/timestamp/quyền sử dụng để kết thúc trạng thái `FINAL_TEST_PENDING`.
4. Khảo sát ngữ cảnh toàn thân/vectơ chuyển động tracklet xe `B` trong pipeline `TV3` nhằm giảm nhầm vai trò `rider <-> pillion`, và thử nghiệm augmentation `mosaic`/sampling có kiểm soát trên `DEV` cố định.  
Xem chi tiết tại [docs/pilot_c_overfitting_analysis/V2_IMPROVEMENT_HYPOTHESES.md](docs/pilot_c_overfitting_analysis/V2_IMPROVEMENT_HYPOTHESES.md).

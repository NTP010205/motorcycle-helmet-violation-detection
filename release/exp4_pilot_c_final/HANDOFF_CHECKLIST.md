# HANDOFF CHECKLIST — Bàn giao EXP4 Pilot C & Chuẩn bị GitHub

**Ngày lập:** 27/11/2026  
**Thư mục bàn giao:** `release/exp4_pilot_c_final/`  
**Trạng thái:** **PASS kiểm thử tích hợp trên bản sao thử nghiệm** · **Giữ V25 mặc định** · **`FINAL_TEST_PENDING`** · **Chưa commit / chưa `git push` / chưa tạo GitHub Release**

---

## 1. Kết quả kiểm thử tích hợp Pilot C (`smoke_test/SMOKE_TEST_RESULT.json`)

Kiểm thử thực hiện qua [run_pilot_c_smoke_test.py](smoke_test/run_pilot_c_smoke_test.py) sử dụng cấu hình cô lập [pilot_c_smoke_config.yaml](smoke_test/pilot_c_smoke_config.yaml) và bản sao `runtime` V29 trong bộ nhớ (tuyệt đối không sửa file V25 mặc định).

| Tiêu chí bắt buộc | Kết quả | Bằng chứng đo thực tế |
|---|---|---|
| Load `best.pt` khớp SHA-256 | **PASS** | `weights/best.pt` — SHA-256 `403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378` (`sha256_verified: true`) |
| Đúng thứ tự 5 class | **PASS** | `['motorcycle', 'pillion_helmet', 'pillion_no_helmet', 'rider_helmet', 'rider_no_helmet']` khớp cả `YOLO.names` và `FIVE_CLASS_NAMES` |
| Inference ảnh mẫu không lỗi | **PASS** | Ảnh `EVAL_001.jpg` trên `cuda:0` (RTX 4060 Laptop): cold (gồm load) `4.576,36 ms`, warm `76,98 ms` (**12,99 FPS**), `30` detection (`14 motorcycle`, `15 rider_helmet`, `1 pillion_helmet`), `0` bbox lỗi hình học |
| Inference clip DEV không lỗi | **PASS** | Clip `DEV_source541_720_lossless.mkv` (`30` frame đầu, `stride=1`): giải mã & phân tích đủ `30/30` frame; xuất đủ `3` MP4 (`raw`, `tracking`, `final`) đạt `timestamps_verified=true` & `geometry_verified=true`; Raw detector **17,96 FPS**, Pipeline (chưa encode) **2,26 FPS**, End-to-end (gồm encode MP4) **1,97 FPS** (`15,25s`), tổng raw detections: `268 motorcycle`, `200 rider_helmet`, `27 pillion_helmet` |
| Bảo toàn cấu hình V25 gốc | **PASS** | `runtime.DEFAULT_MODEL == 'V25'`; toàn bộ SHA-256 trước và sau smoke test của `RUN_DEMO.ps1`, `app.py`, `runtime.py`, `engine.py`, `image_demo.py`, `configs/detector.yaml`, `V25 best.pt` giữ nguyên 100% |
| Không chạm tập TEST (`NEW50`/`NEW70`) | **PASS** | `test_used: false`, `test_status: FINAL_TEST_PENDING` |

---

## 2. Rà soát sẵn sàng cho GitHub

### 2.1. License & Quyền phân phối
- **Ultralytics (`ultralytics==8.4.182`):** Giấy phép **AGPL-3.0**. Nếu công khai mã nguồn trên GitHub, repository cần giữ tương thích AGPL-3.0 (hoặc giấy phép thương mại Ultralytics).
- **Các thư viện khác:** PyTorch / torchvision / PyAV (BSD-3-Clause), Streamlit / OpenCV (Apache-2.0), `lap` (BSD-2-Clause).
- **Dữ liệu & Checkpoint:** Tập train EXP4 Pilot C tổng hợp từ Roboflow Helmet v4 (`CC BY 4.0`), HELMET OSF (`CC BY 4.0`), Wikimedia Commons (`CC BY-SA 4.0`) và ảnh nội bộ thành viên nhóm (`TV3`, `TV4`, `M58`, `HOC`, `T30`, `B39`, `B115` — chưa có quyền phân phối công khai). Vì vậy **chỉ đưa mã nguồn, cấu hình, báo cáo và trọng số đã cấp phép lên GitHub** (hoặc đặt repository ở chế độ **Private** cho đồ án nếu chưa rà soát xong quyền phân phối trọng số huấn luyện trên ảnh nội bộ).

### 2.2. Quét Secrets & Đường dẫn máy cá nhân (`<local-drive>\...`, `<user-profile>/...`)
- Đã quét toàn bộ `src/`, `experiments/v29_video_ab_demo/`, `experiments/v27_video_trial/src/`, `configs/`, `RUN_DEMO.ps1`: **0 secrets**, **0 API key**, **0 đường dẫn máy cá nhân (`<local-drive>\`, `<local-drive>\`, `<user-profile>`)**.
- Các artifact huấn luyện gốc (`runs/**/args.yaml`, `reports/**/TRAINING_RESULT.json`, `MODEL_METRICS.csv`) có chứa đường dẫn `...`. Trong thư mục `release/exp4_pilot_c_final/`, các file `configs/pilot_c_args_portable.yaml` và `metrics/MODEL_METRICS_DEV44_ABCD.csv` đã được chuẩn hóa sang **đường dẫn tương đối** để sẵn sàng đưa lên GitHub.

### 2.3. Dung lượng file lớn & Phương án phân phối `best.pt`
- `release/exp4_pilot_c_final/weights/best.pt`: **`52.030.580` bytes (`49,62 MiB`)** — nằm ngay sát ngưỡng cảnh báo **50 MiB** của GitHub (dù dưới ngưỡng chặn cứng 100 MiB).
- Các dữ liệu/tệp quá lớn khác trong workspace: `runs/` (`~6,62 GB`), `data/` (`~5,37 GB`), `backups/DEMO_FINAL_20261123.zip` (`1,52 GB`), `inventory.sqlite` (`1,41 GB`), `.venv_v25_trial/` & `.venv_inference_v20/`, các MP4 & `*_FRAMES.jsonl` (`50–224 MB/file`), `training_work/` (`~99 MB`), `*.cache`.
- **Phương án phân phối `best.pt` đề xuất:**
  1. **Khuyến nghị số 1 — GitHub Releases:** Không commit `*.pt` vào Git tree chính (`*.pt` được chặn trong `.gitignore_proposed`); upload `best.pt` (kèm `SHA256SUMS.txt`) làm asset của GitHub Release (ví dụ tag `v1.0-exp4-pilot-c`) để repository Git nhẹ, clone nhanh và giữ lịch sử sạch.
  2. **Phương án thay thế — Git LFS:** Nếu bắt buộc lưu `best.pt` trong repo, cấu hình `git lfs track "*.pt"` trước khi `git add` và kiểm tra dung lượng băng thông LFS (free tier GitHub giới hạn 1 GB storage / 1 GB bandwidth/tháng).

---

## 3. Danh sách file đưa lên GitHub và file cần loại trừ

### 3.1. Nên đưa lên GitHub
- Mã nguồn lõi & cấu hình chuẩn: `src/`, `configs/`, `tests/`, `requirements.txt`, `RUN_DEMO.ps1`, `experiments/v29_video_ab_demo/` (trừ `__pycache__/`), `experiments/v27_video_trial/src/` (trừ file legacy đã loại), `experiments/v27_video_trial/configs/`. (`lap==0.5.12` dùng bản cài đặt chuẩn trong môi trường Python theo `requirements_release.txt`, không vendor nhị phân `.pyd` trong Git.)
- Tài liệu chính thức: `README.md`, `LICENSE_NOTICES.md`, `datasets/*.md`, `docs/*.md` (đã gộp nội dung hữu ích của hướng dẫn demo cũ vào `README.md`).
- Thư mục bàn giao EXP4 Pilot C:
  - `release/exp4_pilot_c_final/FINAL_SUMMARY_REPORT.md`
  - `release/exp4_pilot_c_final/README_GITHUB.md`
  - `release/exp4_pilot_c_final/HANDOFF_CHECKLIST.md`
  - `release/exp4_pilot_c_final/SHA256SUMS.txt`
  - `release/exp4_pilot_c_final/.gitignore_proposed` (khuyến nghị đổi tên/merge vào `.gitignore` gốc trước khi `git add`)
  - `release/exp4_pilot_c_final/requirements_release.txt`
  - `release/exp4_pilot_c_final/configs/*`
  - `release/exp4_pilot_c_final/metrics/*`
  - `release/exp4_pilot_c_final/figures/*`
  - `release/exp4_pilot_c_final/smoke_test/*`
  - `release/exp4_pilot_c_final/weights/best.pt` → **đưa lên GitHub Releases (hoặc Git LFS)**, không commit trực tiếp vào Git chuẩn.

### 3.2. Cần loại trừ khỏi GitHub (đã liệt kê trong `.gitignore_proposed`)
- Môi trường ảo & cache: `.venv_v25_trial/`, `.venv_inference_v20/`, `__pycache__/`, `.pytest_cache/`, `*.cache`, `Ultralytics/`, `.ultralytics/`.
- Toàn bộ dataset & bản sao làm việc: `data/raw/`, `data/staging/`, `data/experiments/`, `data/incoming/`, `data/v29_new_sources/`, `reports/**/training_work/`, `reports/**/evaluation_work/`, `reports/**/preflight/`, mọi ảnh/video/nhãn (`*.jpg`, `*.png`, `*.mp4`, `*.mkv`, `*.xml`, `*.zip`, `*.rar`) thuộc bộ dữ liệu hoặc NEW50/NEW70.
- Toàn bộ thư mục run/backup/đóng gói lớn: `runs/`, `backups/`, `dist/`, `handover/`, `artifacts/`, `GUI_NHOM_*/`, `Ban_giao/`, `HELMET_DETECTION_TEAM_RELEASE*/`, `helmet_v4_pilot_01_BAN_GIAO_NHOM/`, `TV1_TV3_TichHop/`, `TV2_HuynhGiaHuy_TichHop/`, `reports/project_image_census_20261127/inventory.sqlite`, `reports/**/video/`, `reports/**/comparison/`, `reports/**/evaluation/`, `reports/v29_video_ab_demo/`, `reports/exp4_pilot_c_smoke_test_*/`.
- Profile trình duyệt & secrets: `.browser_profile/`, `.chrome_profile/`, `.env`, `*.key`, `*.pem`.

---

## 4. Hướng dẫn chuyển Demo sang Pilot C (khi được duyệt) & Quy trình Rollback

### 4.1. Nếu sau này chủ dự án quyết định chuyển Demo V29 sang Pilot C
Chỉ thực hiện **sau khi hoàn tất đánh giá TEST độc lập và được chủ dự án phê duyệt**:
1. Sao chép `release/exp4_pilot_c_final/weights/best.pt` vào vị trí checkpoint đã chốt (hoặc trỏ trực tiếp) và xác minh SHA-256 = `403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378`.
2. Trong `experiments/v29_video_ab_demo/runtime.py`, thêm key `'PILOT_C'` vào `MODEL_PATHS` và `MODEL_HASHES` (giữ `'V25'` trong danh sách đối chiếu), cập nhật `DEFAULT_MODEL = 'PILOT_C'` và danh sách `selectbox` trong `app.py` (cập nhật cả test trong `test_demo.py`).
3. Chạy lại `powershell -NoProfile -ExecutionPolicy Bypass -File .\RUN_DEMO.ps1 -CheckOnly` và `pytest` trong `experiments/v29_video_ab_demo/`.

### 4.2. Hướng dẫn Rollback về V25 (nếu Pilot C phát sinh sự cố sau khi chuyển)
1. **Rollback cấu hình nhanh (nếu đã sửa `runtime.py` / `app.py`)**:
   - Đổi lại `DEFAULT_MODEL = 'V25'` trong `experiments/v29_video_ab_demo/runtime.py` (hoặc `git checkout -- experiments/v29_video_ab_demo/runtime.py experiments/v29_video_ab_demo/app.py`).
   - Đảm bảo `runs/v25_yolov8m_trial/train/weights/best.pt` giữ đúng SHA-256 `be11674c079341284e3299fee1a01e97122dfbee3fc745f6c92da67d8aa3bfe6`.
2. **Khôi phục toàn bộ bản demo chốt 23/11/2026**:
   - Đọc `RESTORE.md` trong `backups/DEMO_FINAL_20261123.zip` (kiểm tra khớp `backups/DEMO_FINAL_20261123.zip.sha256`).
3. **Kiểm tra sau rollback**:
   - Chạy `powershell -NoProfile -ExecutionPolicy Bypass -File .\RUN_DEMO.ps1 -CheckOnly` → phải in `V25: checkpoint SHA-256 PASS (be11674c0793...)` và `PREFLIGHT PASS`.
4. **Hiện tại (27/11/2026)**: Không cần rollback vì V25 gốc **chưa từng bị thay đổi** (toàn bộ SHA-256 đối chiếu PASS).

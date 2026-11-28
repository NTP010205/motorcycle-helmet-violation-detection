# Báo cáo Tổng kết Mô hình EXP4 & V25 — Chốt Nhánh Nghiên cứu EXP4 Pilot C

**Ngày chốt:** 27/11/2026  
**Checkpoint cuối nhánh nghiên cứu EXP4:** **EXP4 Pilot C (`best.pt`)** — SHA-256 `403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378`  
**Demo mặc định hiện tại:** Giữ nguyên **V25** (`runs/v25_yolov8m_trial/train/weights/best.pt`) cho tới khi hoàn tất kiểm thử tích hợp và kiểm định độc lập có xác nhận của chủ dự án.  
**Trạng thái kiểm định độc lập:** **`FINAL_TEST_PENDING`** (tuyệt đối chưa đánh giá trên `NEW50` / `NEW70`).

---

## 1. Xác minh nguồn, cấu hình và tính toàn vẹn Pilot C

| Thành phần | Kết quả xác minh thực tế |
|---|---|
| Kiến trúc & bài toán | YOLOv8m (169 layers train / 92 layers fused, 25.84M–25.86M params, 5 class: `0: motorcycle`, `1: pillion_helmet`, `2: pillion_no_helmet`, `3: rider_helmet`, `4: rider_no_helmet`) |
| Khởi tạo huấn luyện | Pilot A `best.pt` — SHA-256 `fe9c582bc388efc8d1bcac15a33137556e4e405054d3461d9044468d7ecbc9db` (không resume từ Pilot B) |
| Checkpoint cuối được chọn | `runs/v29_exp4_pilot_c/EXP4-PILOT-C_20261127/weights/best.pt` (bản sao trong gói: `weights/best.pt`), dung lượng `52.030.580` bytes (`49,62 MiB`), SHA-256 `403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378` |
| Checkpoint cuối epoch | `last.pt` — SHA-256 `25f81cd75e9f0518c045d5bf06701ad368dc602953a4bb49522f4d98f5e39c6b` |
| Tập TRAIN Pilot C | **179 ảnh / 1.749 bbox**; phân bố class 0–4: `[749, 156, 96, 679, 69]` (163 ảnh từ Pilot A + 11 ảnh Pilot B + 5 ảnh `B115_001`, `B115_002`, `B39_009`, `B39_031`, `B39_035`). Khóa toàn vẹn `450/450` file trong `DATASET_SHA256_LOCK.json` khớp SHA-256 (`0` lỗi). |
| Tập VAL (`DEV44`) | **44 ảnh / 677 bbox**; phân bố class 0–4: `[300, 55, 22, 260, 40]` |
| Hyperparameters | `AdamW`, `lr0=5e-5`, `lrf=0.1`, `batch=4`, `nbs=4`, `imgsz=640`, `seed=42`, `deterministic=True`, `amp=False`, `mosaic=0.0`, `epochs=20`, `patience=4`, `val=True`, `resume=False` |
| Quá trình chạy | Thực chạy **8 epoch** (`early_stopped=True`), **best epoch = 4** (`best_fitness=0.2764`), tổng thời gian script `120.14s` (`results.csv` `108.71s`) trên NVIDIA GeForce RTX 4060 Laptop GPU |

---

## 2. So sánh đồng nhất EXP4 Pilot A / B / C / D trên DEV44

> **Giao thức đánh giá đồng nhất (`evaluate_pilot_d.py`)**: Thực hiện trên cùng tập **DEV44** (44 ảnh / 677 bbox), RTX 4060 Laptop GPU, FP32 (`half=False`), `imgsz=640`, `IoU/NMS=0.70`, `max_det=300`.  
> - **Bảng AP**: `conf=0.001`, `batch=8`. Lưu ý `Precision` và `Recall` dưới đây là điểm vận hành trên đường PR do evaluator Ultralytics chọn riêng cho từng model, **không** phải P/R tại ngưỡng cố định `conf=0.25`.  
> - **Bảng chẩn đoán lỗi**: `conf=0.25`, `IoU/NMS=0.70`, ghép class-agnostic tham lam 1–1 với `IoU ≥ 0.5`.  
> - **Lưu ý quan trọng**: `DEV44` là tập phát triển (ảnh web chưa xác minh nguồn/cảnh độc lập) và đã được dùng lặp lại để chọn checkpoint `best.pt`, **không phải tập TEST độc lập**.

### 2.1. Tổng hợp 4 checkpoint EXP4 trên DEV44

| Model | Train (ảnh / bbox) | Epoch / Best | Precision (PR) | Recall (PR) | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| **PILOT_A** | 163 / 1.317 | 20 / 14 | 42.85% | **47.85%** | 44.50% | 26.15% |
| **PILOT_B** | 174 / 1.637 | 20 / 17 | 51.85% | 47.32% | 45.20% | 26.68% |
| **PILOT_C** *(chọn)* | 179 / 1.749 | 8 / 4 | 53.48% | 44.11% | **47.65%** | **27.62%** |
| **PILOT_D** | 187 / 1.771 | 14 / 10 | **58.99%** | 43.08% | 45.96% | 27.28% |

### 2.2. Kết quả từng class (5 class) trên DEV44

| Model | Class (GT) | Box-P | AP50 | AP50–95 | Recall (eval) | Recall @0.25 | TP / FP / FN @0.25 |
|---|---|---:|---:|---:|---:|---:|---|
| PILOT_A | `motorcycle` (300) | 51.75% | 74.44% | 49.14% | 81.67% | 80.33% | 241 / 177 / 59 |
| PILOT_A | `pillion_helmet` (55) | 34.35% | 14.47% | 7.30% | 20.00% | 3.64% | 2 / 11 / 53 |
| PILOT_A | `pillion_no_helmet` (22) | 42.01% | 36.87% | 21.99% | 31.82% | 22.73% | 5 / 4 / 17 |
| PILOT_A | `rider_helmet` (260) | 50.10% | 60.07% | 31.15% | 67.69% | 65.38% | 170 / 130 / 90 |
| PILOT_A | `rider_no_helmet` (40) | 36.06% | 36.64% | 21.14% | 38.08% | 25.00% | 10 / 17 / 30 |
| PILOT_B | `motorcycle` (300) | 68.61% | 77.52% | 51.64% | 75.67% | 78.67% | 236 / 122 / 64 |
| PILOT_B | `pillion_helmet` (55) | 25.20% | 14.64% | 9.08% | 25.45% | 21.82% | 12 / 45 / 43 |
| PILOT_B | `pillion_no_helmet` (22) | 44.11% | 36.66% | 19.93% | 45.45% | 36.36% | 8 / 14 / 14 |
| PILOT_B | `rider_helmet` (260) | 62.51% | 62.30% | 32.82% | 65.00% | 60.77% | 158 / 114 / 102 |
| PILOT_B | `rider_no_helmet` (40) | 58.84% | 34.89% | 19.93% | 25.00% | 27.50% | 11 / 6 / 29 |
| **PILOT_C** | `motorcycle` (300) | 67.40% | **77.50%** | 50.46% | 78.57% | 79.00% | 237 / 104 / 63 |
| **PILOT_C** | `pillion_helmet` (55) | **30.52%** | **17.80%** | 9.92% | 18.18% | 14.55% | 8 / 10 / 47 |
| **PILOT_C** | `pillion_no_helmet` (22) | 63.89% | **38.43%** | **21.85%** | 27.27% | 18.18% | 4 / 4 / 18 |
| **PILOT_C** | `rider_helmet` (260) | 56.93% | **63.01%** | **33.75%** | 66.54% | 63.46% | 165 / 120 / 95 |
| **PILOT_C** | `rider_no_helmet` (40) | 48.69% | **41.49%** | 22.13% | 30.00% | 25.00% | 10 / 5 / 30 |
| PILOT_D | `motorcycle` (300) | 68.61% | 76.89% | 50.37% | 73.67% | 74.33% | 223 / 110 / 77 |
| PILOT_D | `pillion_helmet` (55) | 26.91% | 16.00% | 9.97% | 20.00% | 20.00% | 11 / 29 / 44 |
| PILOT_D | `pillion_no_helmet` (22) | 77.64% | 37.82% | 20.95% | 31.59% | 27.27% | 6 / 3 / 16 |
| PILOT_D | `rider_helmet` (260) | 58.13% | 61.38% | 32.93% | 65.15% | 66.92% | 174 / 126 / 86 |
| PILOT_D | `rider_no_helmet` (40) | 63.63% | 37.72% | 22.16% | 25.00% | 20.00% | 8 / 6 / 32 |

### 2.3. So sánh lỗi không đội mũ và lỗi nhầm vai trò (`conf=0.25`, `IoU ≥ 0.5`)

| Chỉ tiêu chẩn đoán trên DEV44 (377 GT đầu) | PILOT_A | PILOT_B | PILOT_C | PILOT_D |
|---|---:|---:|---:|---:|
| Nhầm vai trò `Pillion → Rider` | 30 | **16** | 22 | 23 |
| Nhầm vai trò `Rider → Pillion` | **6** | 27 | **6** | 7 |
| **Tổng nhầm vai trò (`Pillion↔Rider`)** | 36 | 43 | **28** | 30 |
| Nhầm mũ `Helmet → No helmet` | 1 | 3 | 1 | **0** |
| **Nhầm mũ `No helmet → Helmet` (bỏ lọt vi phạm)** | **17** | **17** | 21 | 20 |
| Đầu GT không ghép được (`IoU < 0.5` hoặc sót) | 140 | **129** | 145 | 133 |
| Head prediction không ghép được GT | 112 | 119 | **94** | 118 |
| Khung `motorcycle` chứa `≥ 2` tâm GT xe (cờ hình học) | 72 | 76 | **69** | **69** |

**Quan sát bổ sung trên video DEV (`DEV_source541_720_lossless.mkv`, 180 frame 541–720, không có GT chính thức):**
- Tại **frame 601** (tình huống người ngồi sau bên phải được quan sát bằng mắt từ các đợt trước): `PILOT_A` gán `rider_helmet` (conf `0.7768`), `PILOT_C` gán `rider_helmet` (conf `0.8869`), còn `PILOT_B` và `PILOT_D` đều `NO_MATCH_IN_PREDECLARED_ROI` tại `conf=0.25` (tức bỏ sót không phát hiện được đầu ở frame 601; ở frame 602–603 `PILOT_D` vẫn gán nhầm `rider_helmet` ở conf thấp `0.3289` và `0.3257`). Pipeline tổng (gồm TV2/association/recovery) giữ trạng thái `UNKNOWN / REVIEW` cho trường hợp mơ hồ ở cả A/C.

---

## 3. Số liệu lịch sử của V25 (mục riêng — không ép so sánh ngang hàng với EXP4 A/B/C/D)

> **Lưu ý phương pháp luận**: V25 **không** nằm trong lượt chạy evaluator đồng nhất của `evaluate_pilot_d.py` (RTX 4060 Laptop) đối với A/B/C/D. Dưới đây chỉ tổng hợp nguyên văn từ hai bộ artifact đã có của dự án để tham chiếu bối cảnh:

### 3.1. Trên split thử nghiệm nội bộ V25 (`reports/v25_yolov8m_trial/EVALUATION_SUMMARY.json`)
- **Trạng thái split**: `PROVISIONAL_LEAKAGE_RISK` (111 ảnh train / 29 val / 14 test; toàn bộ 29 ảnh val và 14 ảnh test cùng họ camera `NVR154` hoặc địa điểm `HELMET` với tập train; tập test chỉ có 14 ảnh / 47 bbox và chỉ **2 GT `pillion_helmet`**).
- **V25 Trial Val** (29 ảnh / 90 bbox): Precision `89.19%`, Recall `75.13%`, mAP50 `91.66%`, mAP50–95 `62.55%`.
- **V25 Trial Test** (14 ảnh / 47 bbox): Precision `73.45%`, Recall `93.55%`, mAP50 `91.45%`, mAP50–95 `63.18%`; chẩn đoán `@0.25`: `TP 43 / FP 9 / FN 4` (`pillion_helmet` đúng `1/2`).

### 3.2. Trên DEV44 trong đợt kiểm định ngày 24/11/2026 (`VALIDATION_AND_FIX_REPORT/evidence/dev44_map_evaluation.json`)
- **Điều kiện đo khác đợt EXP4**: Chạy ngày 24/11/2026 trên RTX 3060 cùng `EXP2` và `EXP3` (`imgsz=640`, `conf=0.001`, `iou=0.70`, `batch=8`, `half=False`); báo cáo chẩn đoán lỗi `@0.25` ngày 24/11 dùng định nghĩa FP nền riêng (`IoU < 0.1`), không chạy lại chung pass với A/B/C/D.
- **Kết quả ghi nhận trên DEV44 (24/11/2026)**:

| Model (đợt 24/11, RTX 3060) | Precision | Recall | mAP50 | mAP50–95 | AP50: motor / p_helm / p_no / r_helm / r_no |
|---|---:|---:|---:|---:|---|
| **V25** (`best.pt`, SHA `be11674c…`) | 20.49% | 13.41% | **8.46%** | 2.91% | 4.41% / 0.89% / 23.18% / 5.69% / 8.15% |
| EXP2 (`last.pt`, SHA `d6682b3c…`) | 46.23% | 41.14% | 40.58% | 22.48% | 72.14% / 10.34% / 28.46% / 57.16% / 34.82% |
| EXP3 (`last.pt`, SHA `1f2c320d…`) | 45.54% | 40.26% | 39.06% | 22.34% | 73.28% / 8.01% / 28.39% / 54.35% / 31.25% |

- Nhận định từ hồ sơ kiểm định: V25 đạt mAP cao trên split hẹp cùng camera (`NVR154`/HELMET) nhưng gần như không nhận diện được trên miền ảnh web đông xe `DEV44` (bỏ sót `353/377` đầu tại `conf=0.25`). Tuy nhiên, do V25 đã được kiểm thử đầy đủ trong pipeline demo hiện hành và tập TEST độc lập chưa có, V25 vẫn được giữ làm mặc định demo cho tới khi có xác nhận chuyển đổi từ chủ dự án.

---

## 4. Phân tích Overfitting, Generalization Gap & Model-Selection Bias

| Model | Train (ảnh) | Train mAP50 | DEV44 mAP50 | Gap mAP50 (điểm %) | Train mAP50–95 | DEV44 mAP50–95 | Gap mAP50–95 (điểm %) | Chuỗi divergence tối đa (box/cls/dfl) & verdict training curve |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| PILOT_A | 163 | 88.10% | 44.50% | 43.60 | 65.26% | 26.15% | 39.12 | 2 / 3 / 2 — `NO CLEAR EVIDENCE` |
| PILOT_B | 174 | 87.61% | 45.20% | 42.41 | 67.40% | 26.68% | 40.72 | 1 / 2 / 2 — `NO CLEAR EVIDENCE` |
| **PILOT_C** | 179 | 81.58% | **47.65%** | **33.93** | 59.51% | **27.62%** | **31.89** | 1 / 1 / 1 — `POSSIBLE / MILD` (nhẹ ở `val/cls_loss` sau best 4) |
| PILOT_D | 187 | 84.59% | 45.96% | 38.62 | 63.40% | 27.28% | 36.12 | 2 / 1 / 2 — `NO CLEAR EVIDENCE` |

1. **Diễn biến đường học (Training Overfitting)**:
   - Ở Pilot C, sau `best epoch 4` (`val/cls_loss = 1.06795`), `train/cls_loss` tiếp tục giảm (`0.66290 → 0.59073`) trong khi `val/cls_loss` tại epoch 5–8 cao hơn epoch 4 (`1.11721` ở epoch 8, +4.61%) và `mAP50` giảm từ `47.68%` xuống `45.24%`, kích hoạt early stopping ở epoch 8 (`patience=4`). Tuy `val/cls_loss` không tăng đơn điệu (tăng 5, giảm 6, tăng 7, giảm 8) nên chỉ ở mức **`POSSIBLE / MILD`**, việc dừng sớm tại best epoch 4 đã tránh học thuộc sâu thêm như B (20 epoch) hay D (14 epoch).
2. **Khoảng cách Train–DEV44 (Generalization Gap)**:
   - Cả 4 model đều có chênh lệch lớn giữa tập TRAIN và DEV44 (đặc biệt ở `pillion_helmet`: Train AP50 của C `63.85%` vs DEV44 `17.80%`, gap `46.05 điểm %`; `rider_no_helmet`: `84.88%` vs `41.49%`, gap `43.39 điểm %`). Tuy nhiên, gap của Pilot C (`33.93 / 31.89 điểm %`) là **thấp nhất** trong 4 pilot, một phần vì DEV44 dày đặc đối tượng hơn (~15.4 bbox/ảnh vs ~9.8 bbox/ảnh ở Train C) và Pilot C dừng ở epoch 4 sớm hơn.
3. **Model-Selection Bias**:
   - `DEV44` đã được dùng lặp lại để chọn `best.pt`, chẩn đoán lỗi và quyết định bổ sung dữ liệu qua cả 4 vòng A → B → C → D. Vì vậy các chỉ số DEV44 mang thiên lệch lạc quan phát triển (*validation overfitting / selection bias*) và **không thể thay thế đánh giá tổng quát trên tập TEST độc lập**.

---

## 5. Lý do chọn Pilot C thay vì Pilot B hoặc Pilot D

1. **Hiệu năng tổng hợp cao nhất trên DEV44**: Pilot C đạt `mAP50 = 47.65%` và `mAP50–95 = 27.62%` — cao nhất cả 4 pilot (vượt Pilot B `+2.45 / +0.94 điểm %` và vượt Pilot D `+1.69 / +0.34 điểm %`).
2. **Generalization gap nhỏ nhất**: Khoảng cách Train–DEV44 của Pilot C (`33.93 / 31.89 điểm %`) nhỏ hơn rõ rệt so với Pilot B (`42.41 / 40.72`) và Pilot D (`38.62 / 36.12`), đồng nghĩa checkpoint ít bị khớp quá mức vào ảnh train hơn.
3. **Cân bằng thực tế giữa Precision, FP/FN và lỗi vai trò tại `conf=0.25`**:
   - **So với Pilot B**: Tuy Pilot B có TP nhiều hơn ở `pillion_helmet` (`12` vs `8`) và `pillion_no_helmet` (`8` vs `4`), Pilot B trả giá bằng sự bùng nổ báo động giả (`pillion_helmet` FP `45` vs `10`, `pillion_no_helmet` FP `14` vs `4`) và tăng vọt lỗi ngược `Rider → Pillion` (`27` ca vs `6` ca của C; tổng nhầm vai trò `43` vs `28`), đồng thời tụt AP50 lớp `rider_no_helmet` xuống `34.89%` (C đạt **`41.49%`**, cao nhất 4 pilot).
   - **So với Pilot D**: Tuy Pilot D đạt `Box-P` chung cao nhất (`58.99%`), giảm `heads_missed_geometry` (`145 → 133`) và cải thiện `pillion_no_helmet` @0.25 (`4 → 6 TP`, `4 → 3 FP`), nhưng Pilot D lại làm tăng `unmatched_pred_heads` (`94 → 118`, đặc biệt FP `pillion_helmet` tăng gần 3× `10 → 29`), làm suy giảm `rider_no_helmet` @0.25 (`TP 10 → 8`, `Recall @0.25` giảm `25.0% → 20.0%`, `AP50` giảm `41.49% → 37.72%`), giảm `motorcycle` (`TP 237 → 223`, FN `63 → 77`), tăng nhẹ nhầm vai trò cả hai chiều (`22/6 → 23/7`) và giảm Recall evaluator tổng (`44.11% → 43.08%`).
   - Do đó, **Pilot C** là lựa chọn cân bằng và ổn định nhất làm checkpoint cuối của nhánh nghiên cứu EXP4, trong khi vẫn giữ Pilot A/B/D làm hồ sơ đối chứng khoa học.

---

## 6. Giới hạn hiện tại & Quy định bắt buộc

- **Chưa có tập TEST độc lập (`FINAL_TEST_PENDING`)**: `NEW50` / `NEW70` chưa đạt chứng nhận QA toàn ảnh và độc lập scene, chưa từng được chạy inference cho bất kỳ pilot EXP4 nào. Tuyệt đối **không** công bố Pilot C đã qua kiểm thử độc lập hoặc đạt chuẩn triển khai sản xuất.
- **Mất cân bằng dữ liệu & các lỗi còn tồn tại**: `pillion_no_helmet` (`96` bbox train, `22` DEV44) và `rider_no_helmet` (`69` bbox train, `40` DEV44) còn rất ít; ở ngưỡng `0.25`, Pilot C vẫn bỏ sót hoặc nhầm sang `helmet` (`21` ca `no_helmet → helmet`), `pillion_helmet` AP50 mới đạt `17.80%` (`TP 8/55`), và vẫn còn `22` ca `pillion → rider` (bao gồm lỗi quan sát ở frame 601).
- **Bảo toàn demo chính thức**: Giữ **V25** là model mặc định của demo V29 (`RUN_DEMO.ps1`, `experiments/v29_video_ab_demo/runtime.py`) cho đến khi có kiểm thử tích hợp toàn diện và xác nhận của chủ dự án.

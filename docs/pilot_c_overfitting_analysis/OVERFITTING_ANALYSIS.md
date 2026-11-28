# Phân tích Overfitting và Giới hạn Khái quát hóa — EXP4 Pilot C

**Kết luận trung thực:** Pilot C có dấu hiệu **training overfitting mức nhẹ / khả nghi (`POSSIBLE / MILD`)** ở nhánh phân loại (`val/cls_loss`) trong 4 epoch sau đỉnh `best_epoch=4`, nhưng **chỉ dựa vào 8 epoch chưa đủ khẳng định training overfitting kéo dài là nguyên nhân chính**. Đồng thời, Pilot C thể hiện **generalization gap lớn (`33.93 điểm %` mAP50 giữa TRAIN và DEV44)** và sụt giảm rõ ở các lớp **người ngồi sau (`pillion_helmet`, `pillion_no_helmet`)** cũng như trên **Provisional Holdout Test (`149` / `123` ảnh)**. Khoảng cách này bắt nguồn từ **tổ hợp nhiều yếu tố**: quy mô dữ liệu nhỏ (`179` ảnh), mất cân bằng lớp nghiêm trọng, khác biệt phân phối nguồn/cảnh, chất lượng/độ dày đặc nhãn, thiếu ngữ cảnh cho phân biệt `rider/pillion` và thiên lệch chọn mẫu trên `DEV44`.

> **Lưu ý phương pháp luận:** `DEV44` (`44` ảnh web đông đối tượng, dùng để chọn checkpoint) và `Provisional Holdout Test` (`149` / `123` ảnh đa nguồn có nhãn QA) **không phải hai tập có cùng phân phối**, không gộp để so sánh ngang hàng như cùng một bộ chuẩn. Trong phân tích này **không** tự ý áp `dropout=0.3` hay chỉnh `BatchNorm` vào kiến trúc YOLOv8m Detection.

---

## 1. Phân tích Loss & Learning Curves (Epoch 1–8)

Dữ liệu trực tiếp từ [results.csv](<local-runs>/results.csv) và [HISTORY_ANALYSIS.json](<local-audit>/HISTORY_ANALYSIS.json):

| Thành phần | Epoch 1 | Best Epoch 4 | Last Epoch 8 | Δ (Epoch 8 − Epoch 4) | Xu hướng sau Epoch 4 |
|---|---:|---:|---:|---:|---|
| `train/box_loss` | 1.02436 | 0.96248 | 0.87757 | `-0.08491` (`-8.82%`) | Tiếp tục giảm |
| `val/box_loss` | 1.46927 | 1.39371 | 1.39414 | `+0.00043` (`+0.03%`) | Hạ tiếp tới đáy `1.37533` ở ep 7, ep 8 gần ngang ep 4 |
| `train/cls_loss` | 0.75056 | 0.66290 | 0.59073 | `-0.07217` (`-10.89%`) | Giảm đều qua từng epoch |
| `val/cls_loss` | 1.25025 | **1.06795** | 1.11721 | `+0.04926` (`+4.61%`) | Cả 4 epoch 5–8 cao hơn ep 4, nhưng dao động (`1.109 -> 1.086 -> 1.119 -> 1.117`) |
| `train/dfl_loss` | 1.06961 | 1.02020 | 0.99487 | `-0.02533` (`-2.48%`) | Giảm nhẹ |
| `val/dfl_loss` | 1.17302 | 1.13671 | 1.14462 | `+0.00791` (`+0.70%`) | Đi ngang ổn định (`1.1367–1.1498`) |
| `metrics/mAP50(B)` | 0.40308 | **0.47678** | 0.45241 | `-0.02437` (`-2.44 điểm %`) | Không tăng thêm sau ep 4 (`0.457 -> 0.455 -> 0.460 -> 0.452`) |
| `metrics/mAP50-95(B)` | 0.22753 | **0.27640** | 0.26814 | `-0.00826` (`-0.83 điểm %`) | Hồi gần đỉnh ở ep 7 (`0.27514`) rồi giảm nhẹ ep 8 |

- **Đánh giá training overfitting:** Sau epoch 4, chỉ nhánh `cls_loss` cho thấy phân kỳ nhẹ ổn định nhất (`train/cls_loss` giảm `-10.89%` trong khi `val/cls_loss` cao hơn đáy ep 4 khoảng `+4.61%`), còn `val/box_loss` thậm chí tiếp tục giảm tới epoch 7 (`1.37533`). Với chỉ `8` epoch và `patience=4`, đây là bằng chứng **`POSSIBLE / MILD`** (không phải phân kỳ mất kiểm soát) và chính `best.pt` ở epoch 4 đã chặn rủi ro học thuộc sâu hơn.

---

## 2. Khoảng cách TRAIN – DEV44 và Đối chiếu Provisional Holdout Test

Tổng hợp từ cùng giao thức evaluator (`imgsz=640`, `conf=0.001`, `IoU/NMS=0.70`, FP32, `augment=False`):

| Tập dữ liệu (số ảnh / bbox) | Precision (`0.001`) | Recall (`0.001`) | mAP50 | mAP50–95 | Vai trò & ghi chú |
|---|---:|---:|---:|---:|---|
| **TRAIN Pilot C** (`179` / `1.749`) | `79.54%` *(micro/macro @0.25 riêng)* | `73.43%` | **81.58%** | **59.51%** | Ảnh đã train (`66/179` họ `NVR154`) |
| **DEV44** (`44` / `677`) | **53.48%** | **44.11%** | **47.65%** | **27.62%** | Validation phát triển, **dùng lặp lại để chọn `best.pt`** |
| **Provisional Slice A** (`149` / `668`) | **44.81%** | **50.67%** | **46.16%** | **25.46%** | Đã loại trùng & Blind QA; có `26` ảnh dư đa-frame CCTV/clip |
| **Provisional Slice B** (`123` / `470`) | **49.75%** | **53.26%** | **50.32%** | **31.14%** | Khử lặp cảnh (1 ảnh đại diện / scene) từ Slice A |

### Per-class AP50 Across Splits ([fig8_per_class_ap50_train_dev44_provisional.png](figures/fig8_per_class_ap50_train_dev44_provisional.png))

| Class | Train C AP50 | DEV44 AP50 | Gap (Train − DEV44) | Prov. Slice A AP50 | Prov. Slice B AP50 |
|---|---:|---:|---:|---:|---:|
| `motorcycle` | 92.58% | 77.50% | `15.08 điểm %` | **86.08%** | **86.33%** |
| `pillion_helmet` | 63.86% | **17.80%** | **`46.06 điểm %`** | **11.63%** | **20.68%** |
| `pillion_no_helmet` | 84.31% | **38.43%** | **`45.88 điểm %`** | **29.69%** | **31.51%** |
| `rider_helmet` | 82.27% | 63.01% | `19.26 điểm %` | 51.87% | 58.52% |
| `rider_no_helmet` | 84.88% | 41.49% | **`43.39 điểm %`** | 51.52% | 54.54% |

---

## 3. Phân tích 6 nguyên nhân kỹ thuật góp phần gây suy giảm hiệu năng

1. **Quy mô dữ liệu nhỏ và lệ thuộc nguồn camera (`TRAIN = 179 ảnh`):**
   - Kiểm kê [TRAIN_MANIFEST.csv](<local-data-intake>/NEW_DATA_INTAKE/audit_20261126/blocker2_keep_integrated_1fbba220/TRAIN_MANIFEST.csv): `66/179` ảnh (~36.9%) thuộc họ `HOLD_NVR154_CHANNEL_FAMILY`, `28/179` từ `CAMERA_FAMILY_TV4_BONUS`, toàn bộ `179/179` đều `independent_scene_certified=False`. Model dễ bám các đặc trưng khung cảnh/góc máy cố định khi fine-tune từ `Pilot A`.
2. **Mất cân bằng class nghiêm trọng (`[749, 156, 96, 679, 69]`):**
   - Trong `1.749` bbox TRAIN Pilot C, `rider_helmet` (`679`) nhiều gấp **`4.35×`** `pillion_helmet` (`156`) và gấp **`9.84×`** `rider_no_helmet` (`69`), còn `pillion_no_helmet` chỉ có `96` bbox.
   - Bước B→C chỉ bổ sung `5` ảnh / `112` bbox (`[47, 17, 1, 46, 1]`): mỗi lớp không đội mũ chỉ thêm đúng **`1` bbox**, nên không đủ tạo ranh giới phân biệt bền vững cho `no_helmet` và `pillion`.
3. **Sai lệch phân phối & mật độ cảnh (`TRAIN` vs `DEV44` vs `Provisional Holdout`):**
   - Mật độ trung bình: `TRAIN C ~9.77` bbox/ảnh, `DEV44 ~15.39` bbox/ảnh (ảnh web nhiều xe chồng lấn, đầu nhỏ `<16px`), `Provisional Slice A ~4.48` bbox/ảnh (`149/668`) và chứa cụm **`21` frame CCTV cầu vượt (`SCENE_CCTV_OVERHEAD_BRIDGE_21`)** góc cao từ trên xuống rất khác góc ngang/chéo ở tập train.
   - Riêng `26` frame dư đa-frame trong Slice A chỉ đạt `mAP50=31.51%`, `P=28.10%` và sinh **`39` FP nền thành `pillion_helmet`**, kéo AP50 `pillion_helmet` toàn Slice A tụt từ `20.68%` (Slice B) xuống `11.63%`.
4. **Chất lượng & lịch sử nhãn không đồng nhất:**
   - Trong `179` ảnh TRAIN Pilot C, **`163/179`** ảnh kế thừa nhãn cũ (`UNCHANGED_INHERITED_CANDIDATE_NOT_NEW_QA_PASS`), chưa qua rà soát lại toàn ảnh cùng tiêu chuẩn với `16` ảnh mới.
   - Ngay trên Provisional TEST hậu đánh giá, trường hợp sát mép trên `C100_095` cho thấy bất kỳ vùng biên mập mờ nào (dù giữ nguyên theo policy) vẫn trực tiếp tạo FP/chẻ đôi bbox khi đánh giá.
5. **Bất lợi cấu trúc bài toán head-only đối với vai trò `rider ↔ pillion`:**
   - Bốn lớp đầu/mũ (`pillion_*`, `rider_*`) chỉ khoanh quanh hộp đầu rất nhỏ, thiếu bối cảnh trực tiếp của **thân người, vị trí ngồi trên yên và tay lái**.
   - Tại `conf=0.25`: DEV44 có `28` ca nhầm vai trò (`22` `pillion -> rider`, `6` `rider -> pillion`, ví dụ `frame 601` raw gán `rider_helmet` conf `0.8869`); Provisional Slice A có **`49` ca** (`24` `pillion_no_helmet -> rider_no_helmet`, `10` `pillion_helmet -> rider_helmet`, `15` chiều khác); Slice B có **`44` ca**.
   - Tương tự, nhầm `no_helmet -> helmet` (bỏ lọt vi phạm) còn **`21` ca** trên DEV44, **`20` ca** trên Slice A (`19` rider + `1` pillion) và **`15` ca** trên Slice B.
6. **Augmentation & Regularization thực tế (`args.yaml`) còn bảo thủ:**
   - Toàn bộ regularization/mixing mạnh đều **TẮT**: `dropout=0.0`, `mosaic=0.0`, `mixup=0.0`, `cutmix=0.0`, `copy_paste=0.0`, `degrees=0.0`, `shear=0.0`, `perspective=0.0`, `flipud=0.0`. Mô hình chỉ dùng jitter màu `hsv` nhẹ, `translate=0.1`, `scale=0.5`, `fliplr=0.5`, `erasing=0.4`, `weight_decay=0.0005`.
   - Với `179` ảnh, tắt `mosaic`/`mixup`/`copy_paste` giữ nguyên kích thước đối tượng giống tập gốc nhưng làm giảm đa dạng ngữ cảnh ghép nền và tỷ lệ xuất hiện các lớp hiếm. **Lưu ý:** Trong kiến trúc Ultralytics Detection head chuẩn (`v8Detect`), tham số `dropout` chủ yếu áp dụng ở classifier head chứ không tự chèn `Dropout`/`BatchNorm` mới vào Detection head nếu không hiểu rõ ảnh hưởng; vì vậy **không tự áp `dropout=0.3` hoặc thêm `BatchNorm` tùy tiện**.

---

## 4. Nhận định tổng hợp (Tránh ngộ nhận một nguyên nhân)

Hiệu năng còn thấp ở `pillion_helmet` (`AP50: 17.80% DEV44 / 11.63% Slice A / 20.68% Slice B`) và `pillion_no_helmet` (`38.43% / 29.69% / 31.51%`) **không chỉ do training overfitting** (vì ngay từ epoch 1–4 trên `DEV44`, lớp `pillion_helmet` chưa bao giờ vượt ~18% AP50). Điểm nghẽn cốt lõi nằm ở **thiếu mẫu đa dạng của người ngồi sau và trường hợp không đội mũ (`69–96` bbox train), góc quay thay đổi (CCTV góc cao), và đặc thù mất ngữ cảnh toàn thân khi dự đoán trực tiếp vai trò chỉ từ bbox đầu**.

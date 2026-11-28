# Xác minh Early Stopping — EXP4 Pilot C

Mục tiêu: Kiểm chứng cấu hình `epochs=20`, `patience=4`, `best_epoch=4`, `epochs_run=8` và tách bạch rạch ròi bằng chứng trong **log/artifact chạy thật** với **thông tin tổng hợp từ báo cáo/audit trước đó**.

---

## 1. Bảng xác minh thông số Early Stopping

| Thông số | Giá trị xác nhận | Nguồn xác minh trực tiếp |
|---|---:|---|
| Số epoch tối đa (`epochs`) | **20** | `args.yaml` dòng 5 (`epochs: 20`); `CONSOLE_TRAIN.log` dòng 45 (`Starting training for 20 epochs...`) |
| Ngưỡng kiên nhẫn (`patience`) | **4** | `args.yaml` dòng 7 (`patience: 4`); `CONSOLE_TRAIN.log` dòng 509–510 (`patience=4`, `last 4 epochs`) |
| Epoch tốt nhất (`best_epoch`) | **4** | `CONSOLE_TRAIN.log` dòng 509 (`Best results observed at epoch 4, best model saved as best.pt`); `results.csv` (`mAP50-95 = 0.2764` tại epoch 4) |
| Số epoch đã thực chạy | **8** | `CONSOLE_TRAIN.log` dòng 513 (`8 epochs completed in 0.030 hours.`); `results.csv` có đúng 8 dòng (`1..8`); `EPOCH_PROGRESS.json` ghi nhận đúng 8 callback |
| Thời điểm dừng sớm | **Sau epoch 8** | Epoch 5, 6, 7, 8 là đúng 4 epoch liên tiếp không vượt `best_fitness = 0.2764` (`0.26163`, `0.26469`, `0.27514`, `0.26814`) |

---

## 2. Phân biệt: Log gốc xác minh trực tiếp vs Báo cáo kiểm toán trước đó

### A. Thông tin được xác minh trực tiếp bởi Log gốc, `args.yaml` & `results.csv`
1. **Lệnh khởi tạo & tham số thực chạy:** `CONSOLE_TRAIN.log` dòng 1–45 và `ultralytics.log` ghi rõ model init từ `Pilot A best.pt`, `data.yaml` trỏ tới `179 images` train và `44 images / 677 instances` validation, `AdamW(lr=5e-05)`, `batch=4`, `epochs=20`, `patience=4`, `Starting training for 20 epochs...`.
2. **Tiến trình validation từng epoch (`1..8`):**
   - `CONSOLE_TRAIN.log` ghi nhận đủ 8 lần validation trên `44 images / 677 instances` (`PILOT_C_EPOCH_VALIDATED` callback khớp `EPOCH_PROGRESS.json` từng epoch 1..8).
   - Ở epoch 4 (`CONSOLE_TRAIN.log` dòng 271–278): `all 44 677 0.535 0.441 0.477 0.276` (`best_fitness=0.2764`).
   - Từ epoch 5 đến 8, trường `best_fitness` trong `PILOT_C_EPOCH_VALIDATED` đứng yên ở `0.2764` trong 4 epoch liên tiếp (`0.26163 -> 0.26469 -> 0.27514 -> 0.26814`).
3. **Thông báo dừng sớm nguyên văn của Ultralytics (`CONSOLE_TRAIN.log` dòng 509–513 & cuối `ultralytics.log`):**
   > `EarlyStopping: Training stopped early as no improvement observed in last 4 epochs. Best results observed at epoch 4, best model saved as best.pt.`
   > `8 epochs completed in 0.030 hours.`
   > `Validating .../weights/best.pt... -> all 44 677 0.534 0.441 0.476 0.276`
4. **Dữ liệu định lượng khớp 100%:** `results.csv` kết thúc đúng ở dòng `epoch=8` (`time=108.711s`), tất cả các cột đều hữu hạn.

### B. Thông tin đến từ Checkpoint metadata hoặc Báo cáo kiểm toán trước đó (KHÔNG đọc được chỉ từ log/weight riêng lẻ)
1. **Metadata bên trong file `.pt` bị strip optimizer (`CHECKPOINT_METADATA.json` trong `reports/exp4_overfitting_audit_20261127`):**
   - Khi inspect trực tiếp `best.pt` (`sha256=403e8e47...`) và `last.pt` (`sha256=25f81cd7...`), bước final stripping của Ultralytics đã đặt `stored_epoch = -1`, `best_fitness = null`, `optimizer = None`, còn trường `train_results` lưu đủ 8 phần tử của cả run. Vì vậy, **nếu chỉ mở riêng file `best.pt` thì không thể tự xác định `best_epoch = 4`**, mà phải đối chiếu từ `CONSOLE_TRAIN.log` + `results.csv`.
2. **Thông tin bổ sung từ các báo cáo kiểm toán trước (`TRAIN_REPORT.md`, `TRAINING_RESULT.json`, `OVERFITTING_AUDIT.md`, `FINAL_SUMMARY_REPORT.md`):**
   - Bối cảnh dữ liệu gia tăng giữa Pilot B → C (`+5` ảnh / `+112` bbox: `B115_001`, `B115_002`, `B39_009`, `B39_031`, `B39_035`; tăng batch/epoch từ `44 -> 45`).
   - Tổng hợp so sánh cùng evaluator với Pilot A (`20` epoch / `best 14`), Pilot B (`20` epoch / `best 17`), Pilot D (`14` epoch / `best 10`).
   - Kết quả đo FP32 tách riêng trên tập `TRAIN` (`179` ảnh) vs `DEV44` (`44` ảnh) và bảng chẩn đoán lỗi `@0.25` (các thông số này **không** nằm trong `CONSOLE_TRAIN.log` gốc).
   - Nhận định định tính `POSSIBLE / MILD` về xu hướng `val/cls_loss` sau epoch 4.

---

## 3. Kết luận xác minh

`EarlyStopping` hoạt động đúng chuẩn thiết kế của Ultralytics (`patience=4` đếm 4 epoch không vượt `best_fitness=0.2764` tại epoch 4, không có lỗi crash hay ngắt đột ngột; cả 8 epoch có validation đầy đủ). Dừng tại epoch 4–8 là hợp lệ cho mục tiêu giữ checkpoint tốt nhất trên `DEV44`, nhưng bản thân việc dừng sớm ở `patience=4` trên một tập validation nhỏ `44` ảnh **chỉ phản ánh đường fitness chưa vượt đỉnh 0.2764 trong 4 epoch**, chưa đủ một mình kết luận overfitting nặng.

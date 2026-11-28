# Báo cáo Learning Curves — EXP4 Pilot C

- **Run gốc:** `runs/v29_exp4_pilot_c/EXP4-PILOT-C_20261127`
- **Checkpoint tốt nhất:** `release/exp4_pilot_c_final/weights/best.pt` (SHA-256: `403e8e47b81e7cf3937834cbdd1f654cda943f86ab9e0b8d19d558427c527378`)
- **Dữ liệu nguồn gốc kiểm chứng:** [results.csv](<local-runs>/results.csv), [args.yaml](<local-runs>/args.yaml), [CONSOLE_TRAIN.log](<local-reports>/CONSOLE_TRAIN.log), [ultralytics.log](<local-reports>/ultralytics.log), [EPOCH_PROGRESS.json](<local-reports>/EPOCH_PROGRESS.json) (đối chiếu SHA-256 tại [SOURCE_ARTIFACTS_MANIFEST.csv](SOURCE_ARTIFACTS_MANIFEST.csv)).
- **Trạng thái bảo toàn:** Chỉ đọc artifact gốc; không train thêm, không sửa dữ liệu hay checkpoint.

---

## 1. Cấu hình huấn luyện thực tế (`args.yaml`)

- **Kiến trúc & khởi tạo:** YOLOv8m (`92 layers fused / 25,842,655 params / 78.7 GFLOPs` ở log validation cuối), khởi tạo từ `Pilot A best.pt` (`fe9c582bc388efc8d1bcac15a33137556e4e405054d3461d9044468d7ecbc9db`).
- **Tập dữ liệu trong run:** TRAIN `179` ảnh / `1.749` bbox (`45` batch/epoch với `batch=4`); VAL `DEV44` `44` ảnh / `677` bbox (`6` batch validation).
- **Optimizer & lịch LR:** `AdamW`, `lr0=5.0e-5`, `lrf=0.1`, `momentum=0.937`, `weight_decay=0.0005`, `warmup_epochs=1.0`, `warmup_momentum=0.8`, `warmup_bias_lr=0.1`, `cos_lr=False` (linear decay).
- **Lịch chạy & dừng sớm:** `epochs=20`, `patience=4`, `imgsz=640`, `batch=4`, `nbs=4`, `seed=42`, `deterministic=True`, `amp=False`, `val=True`, `conf=0.001`, `iou=0.7`, `max_det=300`.

---

## 2. Bảng số liệu gốc từng Epoch (`results.csv`)

| Epoch | Time (s) | Train Box | Val Box | Train Cls | Val Cls | Train DFL | Val DFL | P (DEV44) | R (DEV44) | mAP50 (DEV44) | mAP50–95 (DEV44) | `lr/pg0` = `lr/pg1` | `lr/pg2` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.86 | 1.02436 | 1.46927 | 0.75056 | 1.25025 | 1.06961 | 1.17302 | 0.42088 | 0.47348 | 0.40308 | 0.22753 | `4.88889e-05` | `0.00227111` |
| 2 | 27.57 | 0.98763 | 1.41957 | 0.70461 | 1.21163 | 1.02788 | 1.15268 | **0.60717** | 0.37211 | 0.40790 | 0.23313 | `4.775e-05` | `4.775e-05` |
| 3 | 40.86 | 0.95575 | 1.41884 | 0.67802 | 1.16274 | 1.02634 | 1.14657 | 0.47512 | 0.46612 | 0.44109 | 0.25296 | `4.55e-05` | `4.55e-05` |
| **4 (Best)** | **54.29** | 0.96248 | 1.39371 | 0.66290 | **1.06795** | 1.02020 | 1.13671 | 0.53491 | 0.44089 | **0.47678** | **0.27640** | `4.325e-05` | `4.325e-05` |
| 5 | 67.62 | 0.90356 | 1.41939 | 0.63215 | 1.10898 | 0.99744 | 1.14975 | 0.51051 | 0.45585 | 0.45734 | 0.26163 | `4.10e-05` | `4.10e-05` |
| 6 | 81.31 | 0.92315 | 1.37899 | 0.62006 | 1.08562 | 1.00722 | 1.13910 | 0.42802 | **0.49850** | 0.45473 | 0.26469 | `3.875e-05` | `3.875e-05` |
| 7 | 95.26 | 0.88915 | **1.37533** | 0.60454 | 1.11915 | **0.98785** | **1.13666** | 0.51150 | 0.46876 | 0.45977 | 0.27514 | `3.65e-05` | `3.65e-05` |
| 8 (Stop) | 108.71 | **0.87757** | 1.39414 | **0.59073** | 1.11721 | 0.99487 | 1.14462 | 0.45411 | 0.47336 | 0.45241 | 0.26814 | `3.425e-05` | `3.425e-05` |

> **Ghi chú kỹ thuật:** Tại epoch 1, `lr/pg2` (nhóm tham số bias) cao vượt trội (`0.00227111`) do cấu hình `warmup_epochs=1.0`, `warmup_bias_lr=0.1`; sang epoch 2 trở đi cả 3 nhóm `pg0`, `pg1`, `pg2` khớp nhau hoàn toàn và giảm tuyến tính từ `4.775e-05` về `3.425e-05`. Lưu ý các giá trị `results.csv` lấy từ validator trong vòng lặp train (có EMA); bản đánh giá `best.pt` FP32 rời trên `DEV44` đo `mAP50=47.65%`, `mAP50-95=27.62%` (chênh `<0.03 điểm %`).

---

## 3. Biểu đồ thực nghiệm (`figures/`)

- **1. Box Loss (Train vs Val):** [fig1_box_loss_train_val.png](figures/fig1_box_loss_train_val.png) — `train/box_loss` giảm từ `1.02436` xuống `0.87757`; `val/box_loss` hạ từ `1.46927` xuống đáy `1.37533` ở epoch 7 rồi lên nhẹ `1.39414` ở epoch 8 (gần ngang best epoch 4: `1.39371`).
- **2. Classification Loss (Train vs Val):** [fig2_cls_loss_train_val.png](figures/fig2_cls_loss_train_val.png) — `train/cls_loss` giảm đều từ `0.75056` xuống `0.59073` (`-0.07217` sau epoch 4), còn `val/cls_loss` chạm đáy `1.06795` ở epoch 4 rồi dao động cao hơn ở các epoch 5–8 (`1.10898`, `1.08562`, `1.11915`, `1.11721`).
- **3. DFL Loss (Train vs Val):** [fig3_dfl_loss_train_val.png](figures/fig3_dfl_loss_train_val.png) — `train/dfl_loss` giảm nhẹ `1.06961 -> 0.98785/0.99487`; `val/dfl_loss` ổn định quanh `1.13666–1.14975` từ epoch 3 trở đi.
- **4. mAP50 theo Epoch:** [fig4_map50_by_epoch.png](figures/fig4_map50_by_epoch.png) — tăng từ `0.40308` (ep 1) lên đỉnh `0.47678` (ep 4), sau đó giảm về vùng `0.45241–0.45977` ở ep 5–8.
- **5. mAP50–95 (Fitness) theo Epoch:** [fig5_map50_95_by_epoch.png](figures/fig5_map50_95_by_epoch.png) — tăng lên đỉnh `0.27640` (ep 4), giảm xuống `0.26163` (ep 5), hồi lên gần đỉnh tại `0.27514` (ep 7) rồi hạ về `0.26814` (ep 8).
- **6. Learning Rate theo Epoch:** [fig6_learning_rate_by_epoch.png](figures/fig6_learning_rate_by_epoch.png) — phản ánh chính xác giai đoạn warmup bias (`0.00227111` ở ep 1) và giảm tuyến tính `AdamW` từ `4.775e-05` xuống `3.425e-05` ở ep 8.
- **7. Precision & Recall trên DEV44 theo Epoch:** [fig7_precision_recall_by_epoch.png](figures/fig7_precision_recall_by_epoch.png) — dao động trade-off giữa P/R trên tập validation nhỏ `44` ảnh (ep 2 P cao `0.607` nhưng R tụt `0.372`; ep 4 cân bằng `P=0.535 / R=0.441`; ep 6 R cao nhất `0.499` nhưng P hạ `0.428`).
- **8. Đối chiếu gốc Ultralytics:** [results.png](<local-runs>/results.png) (trùng khớp 100% các điểm dữ liệu CSV).

# Hướng dẫn Tái lập Dữ liệu & Kiểm tra Toàn vẹn

## 1. Dữ liệu có thể tải hợp pháp từ bên ngoài
Các script chuẩn bị và kiểm toán dữ liệu trong `src/data_prep/` hỗ trợ làm việc với nguồn mở gốc:
- **Roboflow Helmet v4 (`CC BY 4.0`):** Tải từ Roboflow Universe (`helmet-wcj4j`, version 4), đặt vào `data/raw/roboflow_helmet_v4/helmet.v4i.yolov8` (không commit), rồi chạy:
  ```powershell
  python -m src.data_prep.roboflow_dataset audit --dataset data\raw\roboflow_helmet_v4\helmet.v4i.yolov8 --output reports\roboflow_v4_audit.json --class-table reports\roboflow_v4_class_table.csv
  ```
- **HELMET Dataset (`CC BY 4.0`):** Xem hướng dẫn khảo sát tại [docs/helmet_dataset_feasibility_report.md](../docs/helmet_dataset_feasibility_report.md) và [docs/helmet_pilot_plan.md](../docs/helmet_pilot_plan.md).

## 2. Dữ liệu nội bộ EXP4 Pilot C & Provisional Holdout
- Tập TRAIN `179` ảnh, `DEV44` `44` ảnh và `Provisional Holdout` `149` ảnh **không được phân phối công khai** trên GitHub vì lý do bản quyền và dữ liệu nội bộ.
- Đối với thành viên dự án có bản lưu trữ nội bộ gốc, quy trình khóa toàn vẹn sử dụng **SHA-256 manifest** cho từng cặp `image` + `label`:
  - Khóa danh sách lớp chuẩn: [configs/classes_experimental_v20.yaml](../configs/classes_experimental_v20.yaml) và [release/exp4_pilot_c_final/configs/pilot_c_classes.yaml](../release/exp4_pilot_c_final/configs/pilot_c_classes.yaml).
  - Kiểm tra unit test pipeline dữ liệu không cần raw images/reports cục bộ (`68` test portable):
    ```powershell
    python -m pytest tests --ignore=tests/test_detector_experimental_v20.py --ignore=tests/test_helmet_multisite_cvat.py --ignore=tests/test_helmet_multisite_pilot.py --ignore=tests/test_helmet_pillion_confirmation.py --ignore=tests/test_helmet_smart_crop_final.py --ignore=tests/test_helmet_smart_crop_pilot.py --ignore=tests/test_helmet_smart_crop_remaining.py -v
    ```

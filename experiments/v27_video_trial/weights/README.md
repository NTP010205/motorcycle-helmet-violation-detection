# Trọng số phụ trợ cho Pipeline Video (`experiments/v27_video_trial/weights/`)

Thư mục này **không** chứa file `.pt` trên GitHub công khai (`*.pt` bị chặn trong `.gitignore`).
Để chạy demo Streamlit (`RUN_DEMO.ps1`), cần đặt đúng 3 file trọng số sau vào thư mục này:

| File | Vai trò | Kích thước | SHA-256 |
|---|---|---:|---|
| `det_v1_experimental_v20.pt` | Detector TV1 V20 kiểm tra cấu trúc config adapter | `52.097.170` B | `70e6051c40609dd61496351fb88fdaf279bf1334f60040950307eed8d6f5506b` |
| `head_best_calibrated.pt` | Bộ phân loại kiểm định vùng đầu TV2 (`MobileNetV3-Small`) | `6.213.479` B | `4aa72920b51fc41078ebd2eae24605350e6fbb1677a552d9e12ae25ca5845c29` |
| `yolov8n.pt` | Model COCO dùng cho `PersonRecovery` & `VehicleCrossChecker` (`ultralytics` assets) | `6.549.796` B | `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` |

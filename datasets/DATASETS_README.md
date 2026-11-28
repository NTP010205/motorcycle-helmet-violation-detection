# Tổng quan Dữ liệu & Chính sách Phân phối (V1)

Thư mục `datasets/` lưu **metadata, kiểm kê thống kê, quy ước tách tập, nguồn gốc giấy phép và hướng dẫn tái lập**, **KHÔNG chứa ảnh thô, nhãn YOLO, video thực địa hay file ZIP gốc**.

## Lý do không đẩy dữ liệu ảnh/nhãn lên GitHub công khai
1. **Dữ liệu nội bộ & đa nguồn chưa đủ quyền phát hành:** Tập train EXP4 Pilot C (`179` ảnh) chứa ảnh tự thu thập nội bộ (`V25/NVR154`, `TV3`, `TV4`, `M58`, `HOC`, `B39`, `B115`, `T30`) chưa có giấy phép phân phối công khai.
2. **Dữ liệu ảnh thương mại / watermark / nguồn chưa xác minh trong Provisional Holdout:** Lô `150` ảnh đầu vào của Provisional Holdout chứa `31` ảnh có dấu hiệu stock/watermark (`istockphoto`, `CanStockPhoto`, `Alamy`, `Dreamstime`, `Shutterstock`, logo media) và `119` ảnh web/video chưa kèm giấy phép tái phân phối.
3. **Bảo vệ dữ liệu biển số/gương mặt:** Video phát triển và ảnh hiện trường không được đẩy trực tiếp để tránh lộ dữ liệu cá nhân.

## Danh mục tài liệu trong `datasets/`
- [DATASET_INVENTORY.csv](DATASET_INVENTORY.csv): Bảng kiểm kê chính xác số ảnh, tổng bbox và phân bố 5 class của từng tập.
- [DATASET_SPLITS.md](DATASET_SPLITS.md): Vai trò huấn luyện (`TRAIN`), phát triển (`DEV44`), đánh giá tạm thời (`Provisional Holdout Slice A / Slice B`) và các ranh giới chống rò rỉ.
- [DATASET_PROVENANCE_AND_LICENSE.md](DATASET_PROVENANCE_AND_LICENSE.md): Bảng đối chiếu nguồn dữ liệu, license gốc và mức độ được phép công khai.
- [DATASET_REPRODUCIBILITY.md](DATASET_REPRODUCIBILITY.md): Hướng dẫn tái lập pipeline dữ liệu công khai (`Roboflow v4`, `HELMET OSF`, kiểm tra SHA-256) và giới hạn tái lập phần nội bộ.

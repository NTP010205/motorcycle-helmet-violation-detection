# Roboflow Helmet v4 — Dataset Audit

Audit local được thực hiện ngày 18/10/2026 trên export tại:

```text
data/raw/roboflow_helmet_v4/helmet.v4i.yolov8
```

Nguồn được khai báo trong export: https://universe.roboflow.com/santhoshs-workspace-j1f08/helmet-wcj4j/dataset/4, version 4, license hiển thị `CC BY 4.0`.

## Tổng quan

| Split | Ảnh | Label files | Bbox | Empty label | Ảnh hỏng | Missing/orphan label | Bbox invalid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 9.853 | 9.853 | 23.330 | 0 | 0 | 0 / 0 | 11 |
| Validation | 300 | 300 | 873 | 0 | 0 | 0 / 0 | 0 |
| Test | 100 | 100 | 293 | 0 | 0 | 0 / 0 | 0 |
| **Tổng** | **10.253** | **10.253** | **24.496** | **0** | **0** | **0 / 0** | **11** |

Không phát hiện dòng sai số trường, giá trị không phải số, class ngoài 0–9 hoặc annotation trùng hoàn toàn.

## Phân bố class

| ID | Tên từ data.yaml | Train bbox | Val bbox | Test bbox | Tổng bbox | Tổng ảnh chứa class |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `0` | 722 | 201 | 101 | 1.024 | 1.000 |
| 1 | `1` | 3 | 1 | 0 | 4 | 4 |
| 2 | `2` | 630 | 184 | 89 | 903 | 815 |
| 3 | `3` | 22 | 4 | 3 | 29 | 29 |
| 4 | `4` | 703 | 201 | 100 | 1.004 | 979 |
| 5 | `motorcycle` | 9.140 | 100 | 0 | 9.240 | 9.237 |
| 6 | `pillion_helmet` | 15 | 0 | 0 | 15 | 15 |
| 7 | `pillion_no_helmet` | 3.044 | 84 | 0 | 3.128 | 3.013 |
| 8 | `rider_helmet` | 2.138 | 1 | 0 | 2.139 | 2.132 |
| 9 | `rider_no_helmet` | 6.913 | 97 | 0 | 7.010 | 7.006 |

Mất cân bằng rất mạnh: class lớn nhất có 9.240 bbox, class nhỏ nhất chỉ có 4 bbox. Test split chỉ chứa ID 0, 2, 3, 4; không có ID 5–9. Do đó test hiện tại không thể đánh giá đầy đủ detector 10 lớp và cũng cho thấy hai nguồn/schema có thể đã được ghép vào dataset.

Tỷ lệ class lớn nhất/nhỏ nhất là **2.310:1**. Nếu mapping many-to-one được xác nhận, cần chạy lại thống kê trên dataset 5 lớp trước khi quyết định sampling hoặc class weights.

## Độ phân giải và đối tượng nhỏ

Kích thước dưới đây được ghi theo `width × height`. “Đối tượng nhỏ” là bbox có diện tích dưới 1% diện tích ảnh; đây chỉ là chỉ báo tự động, không thay thế kiểm tra trực quan về che khuất.

| Split | Width min / median / max | Height min / median / max | Số kích thước khác nhau | Bbox < 1% ảnh |
|---|---:|---:|---:|---:|
| Train | 147 / 364 / 730 | 369 / 739 / 1.023 | 8.702 | 13 |
| Validation | 256 / 377 / 582 | 521 / 714 / 884 | 300 | 2 |
| Test | 253 / 390,5 / 545 | 550 / 734 / 888 | 100 | 0 |

Các ảnh có rất nhiều kích thước khác nhau; pipeline train vẫn dùng resize/letterbox của Ultralytics tại `imgsz=640` hoặc `imgsz=960`. Occlusion chưa thể kết luận tự động và được đánh dấu `UNVERIFIED` trong audit.

## Quyết định mapping

Kết luận: **Trường hợp B — REVIEW_REQUIRED**.

- Cả ID 0–4 và 5–9 đều xuất hiện thật.
- Không được xóa 0–4 hoặc chỉ lấy 5–9.
- Không được remap 5→0…9→4 nếu không xử lý đồng thời 0–4.
- Preview gợi ý mapping many-to-one sau, nhưng chưa được duyệt:

| Raw ID | Đề xuất final ID | Đề xuất tên |
|---:|---:|---|
| 0, 5 | 0 | `motorcycle` |
| 1, 6 | 1 | `pillion_helmet` |
| 2, 7 | 2 | `pillion_no_helmet` |
| 3, 8 | 3 | `rider_helmet` |
| 4, 9 | 4 | `rider_no_helmet` |

Bằng chứng trực quan: các contact sheet trong `reports/roboflow_v4_previews/`; bbox vàng là class focus. Cấu hình đề xuất nằm ở `configs/roboflow_v4_mapping_review.yaml` và đang khóa bằng `mapping_verified: false`.

## Path và chất lượng bbox

Các path gốc `../train/images`, `../valid/images`, `../test/images` không resolve tới các thư mục ảnh nằm trong export hiện tại. Không sửa `data.yaml` gốc. Adapter sẽ tạo YAML portable trong dataset chuẩn hóa sau khi mapping được duyệt.

Có 11 bbox train vượt biên theo kiểm tra nghiêm ngặt trên tọa độ hai góc. Clipping có kiểm soát cho processed copy đã được phê duyệt sau audit; raw labels vẫn giữ nguyên. Before/after, diện tích cắt và semantic review nằm trong `reports/roboflow_v4_bbox_review/` và `docs/roboflow_v4_visual_review.md`.

## Leakage và giới hạn

Không phát hiện nhóm trùng xuyên split bằng:

- Tên file giống hệt.
- SHA-256 nội dung ảnh giống hệt.
- Prefix nguồn trước hậu tố `.rf.*` giống nhau.
- Difference hash 64-bit giống nhau nhưng nội dung khác.

Đây không phải bằng chứng tuyệt đối rằng không có leakage. Roboflow metadata không cung cấp camera/video/source group, và perceptual-hash equality không bắt được mọi ảnh gần giống. Metadata export nói không áp dụng augmentation, nhưng tính độc lập theo cảnh quay vẫn `UNVERIFIED`.

## Artifact

- `reports/roboflow_v4_audit.json`: report máy đọc được; bị Git ignore vì chứa đường dẫn/filename local.
- `reports/roboflow_v4_class_table.csv`: bảng class tổng hợp.
- `reports/roboflow_v4_previews/index.html`: preview review thủ công; ảnh bị Git ignore.

## Trạng thái

- Audit: DONE; kết quả máy đọc được là `ERROR` vì ba path khai báo trong YAML không tồn tại và có 11 bbox vượt biên.
- Mapping: BLOCKED chờ xác nhận thủ công.
- Normalize: NOT RUN.
- Dataset validation sau normalize: NOT RUN.
- Training/checkpoint/evaluation: NOT RUN.

# Checkpoint đóng băng TV1 — Nguyễn Thành Phát

Ngày đóng băng: 18/10/2026  
Trạng thái: **FROZEN / NO-GO FOR TRAINING**

## Đã sẵn sàng

- Raw Roboflow Helmet v4 giữ nguyên: 10.253 ảnh, 24.496 bbox; checksum `data.yaml` là `47a1af62ce4969082aa8321e0ba8072d5a5b4132cb056206b1a20c4394cb97c4`.
- Semantic review hiện tại được đóng; không audit lặp lại nếu không có dữ liệu hoặc bằng chứng mới.
- Manifest cuối chứa đúng 11 relabel đã xác minh: `configs/roboflow_v4_relabels_final.yaml`.
- Bốn đề xuất xóa có danh sách, ảnh gốc và ảnh có bbox trong `reports/tv1_freeze_checkpoint_2026-10-18/deletion_candidates/`.
- Tám annotation chưa rõ được đưa vào danh sách cách ly, kèm ảnh gốc và ảnh bbox tại `reports/tv1_freeze_checkpoint_2026-10-18/needs_review_quarantine/`.
- Clipping 11 bbox đã sẵn sàng cho processed copy: 0 bbox rỗng, mất diện tích tối đa 0,009479%.
- Adapter correction/clipping có fail-closed, audit log và giữ nguyên raw.
- 37/37 unit test pass; không training hoặc model evaluation.

## Trạng thái khóa

- `configs/roboflow_v4_mapping_review.yaml`: `mapping_verified: false`.
- `configs/roboflow_v4_relabels_final.yaml`: `normalization_authorized: false`.
- Không tồn tại `data/yolo_roboflow_v4`; chưa normalization chính thức.
- Không sửa code hay artifact TV2/TV3/TV4.

## Điều kiện thực sự còn chặn training

1. Chưa có quyết định cuối cho 4 bbox đề xuất xóa.
2. Tám bbox `NEEDS_REVIEW` chưa được adjudicate; phải tiếp tục cách ly nếu chưa giải quyết.
3. `pillion_helmet` chỉ còn 11 bbox hợp lệ ở train, 0 ở val và 0 ở test.
4. ID 8 mới được xem 29/2.139 bbox theo mẫu có chủ đích; cần QA ngẫu nhiên phân tầng khi có vòng tích hợp dữ liệu mới.
5. Mapping 10→5 chưa được phê duyệt.
6. Chưa có nguồn bổ sung đạt yêu cầu license, nhãn và split độc lập.

Tiêu chí nguồn mới nằm tại `docs/tv1_supplement_dataset_acceptance.md`. Sau khi có dữ liệu mới, bước kế tiếp là audit nguồn mới một lần, adjudicate danh sách cách ly, xin duyệt mapping, normalize processed copy và validate; sau đó mới được bắt đầu YOLOv8m.

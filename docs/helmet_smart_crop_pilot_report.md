# HELMET smart crop pilot — Task 2680548

Ngày kiểm tra: 2026-10-19  
Phạm vi: tối đa 4/24 ảnh theo yêu cầu V14  
Trạng thái: **FROZEN / NO-GO FOR TRAINING**

## A. CVAT export status

Đã đọc đúng export:

```text
data/raw/helmet_multisite_cvat_exports/task_2680548_annotations_2026_10_19_06_50_07_ultralytics yolo detection 1.0.zip
SHA-256: 4fe479db25234b5140ca15c27c82f379aac7861d96f4b5e897dd7c272926359f
```

`data.yaml` giữ đúng mapping năm lớp TV1. `train.txt` liệt kê đúng 24 ảnh và ZIP có 24 label file.

| Class ID | Class | Bbox |
|---:|---|---:|
| 0 | motorcycle | 34 |
| 1 | pillion_helmet | 9 |
| 2 | pillion_no_helmet | 0 |
| 3 | rider_helmet | 12 |
| 4 | rider_no_helmet | 4 |
| | **Tổng** | **59** |

So với 24 bbox motorcycle khởi tạo, export giữ đủ 24 bbox mục tiêu và có thêm 35 bbox: 10 motorcycle, 9 pillion_helmet, 12 rider_helmet và 4 rider_no_helmet.

Sáu ảnh có bbox lớp 1–4:

- `Bago_urban_45__f052.jpg`
- `Bago_urban_45__f062.jpg`
- `Bago_urban_58__f050.jpg`
- `Mandalay_1_120__f016.jpg`
- `Bago_urban_58__f040.jpg`
- `Bago_urban_59__f050.jpg`

Đây là danh sách ảnh có bbox vùng đầu, không phải danh sách ảnh hoàn tất. Cả 24 ảnh vẫn mang trạng thái `REVIEW_REQUIRED`.

## B. Chọn bốn ảnh pilot

Pilot chọn bốn ảnh đầu trong nhóm có bbox đầu, ưu tiên ảnh có ba bbox motorcycle để kiểm tra khả năng loại bỏ xe hậu cảnh:

| Ảnh | Site | Track | Bbox nguồn |
|---|---|---|---:|
| `Bago_urban_45__f052.jpg` | Bago_urban | `_5ykaodtyx` | 8 |
| `Bago_urban_45__f062.jpg` | Bago_urban | `_5ykaodtyx` | 8 |
| `Bago_urban_58__f050.jpg` | Bago_urban | `_umof2ggyl` | 8 |
| `Mandalay_1_120__f016.jpg` | Mandalay_1 | `_4xglufs3m` | 7 |

Không xử lý hai candidate còn lại và không xử lý 18 ảnh chưa có bbox đầu.

## C. Smart crop results

Crop được tính từ bbox motorcycle mục tiêu trong manifest, với padding cơ sở 20%. Công cụ kiểm tra các bbox đầu có tâm nằm gần group mục tiêu và có thể mở rộng crop để giữ trọn chúng. Bốn ảnh này không cần mở rộng thêm ngoài padding cơ sở. Crop dùng pixel ảnh JPEG gốc, không resize hoặc AI upscaling.

| Kết quả | Bbox |
|---|---:|
| Được ghi đầy đủ trong audit | 31 |
| Nằm trọn trong crop | 16 |
| Giao crop nhưng bị cắt biên | 2 |
| Nằm ngoài crop, giữ nguyên ở nguồn và audit | 13 |

Hai bbox cắt biên đều là motorcycle CVAT bổ sung trong `Bago_urban_45__f052.jpg`. Chúng mang trạng thái `PARTIAL_OBJECT_REVIEW`; tọa độ giao crop chỉ dùng cho preview, không phải nhãn hợp lệ cho training. Không có bbox nằm ngoài kích thước ảnh crop sau chuyển đổi.

Tất cả 31 bbox nguồn đều có một dòng trong `bbox_audit.csv`. Class ID và tọa độ nguồn được giữ nguyên. Bbox nằm ngoài crop không bị xóa khỏi bằng chứng; chúng được ghi `OUTSIDE_CROP_SOURCE_ONLY`.

## D. Visual QA và hiệu quả

HTML hiển thị cạnh nhau ảnh toàn cảnh có bbox CVAT, crop sạch và crop có bbox chuyển đổi. Kiểm tra trực quan cho thấy cả bốn crop giữ được motorcycle mục tiêu, driver, passenger và các bbox vùng đầu liên quan. Crop loại phần lớn xe hậu cảnh khỏi khung xem và giúp vùng đầu chiếm phần lớn hơn trong giao diện mà không thay đổi độ phân giải pixel.

Không thể suy ra chính xác số đối tượng thiếu annotation chỉ từ YOLO export. Vì chưa có xác nhận rằng người dùng đã rà toàn bộ đối tượng trong bốn ảnh, tất cả crop được gắn:

```text
REVIEW_REQUIRED
INCOMPLETE_ANNOTATION
missing_object_count = UNKNOWN_REVIEW_REQUIRED
training_eligible = NO
```

Không công bố tỷ lệ tiết kiệm thời gian vì chưa đo thời gian gán nhãn trước/sau.

## E. Recommendation

Kết luận: **CONDITIONAL GO cho crop như giao diện hỗ trợ annotation; NO-GO cho tạo dataset crop hàng loạt hoặc training**.

Crop có ích để tập trung vào group mục tiêu và giảm nhiễu thị giác. Tuy nhiên một trong bốn ảnh đã tạo hai partial object ở biên. Nếu được phê duyệt áp dụng cho 20 ảnh còn lại, cần giữ các điều kiện:

1. Mỗi crop phải dựa vào track/bbox mục tiêu trong manifest.
2. Mở rộng hoặc yêu cầu review khi crop cắt bất kỳ bbox đã có.
3. Bảo toàn bảng audit cho bbox nằm ngoài crop.
4. Không coi vùng không có bbox là background đã xác minh.
5. Không nhập crop vào training trước khi hoàn tất annotation và review chéo.

V14 dừng ở bốn ảnh; chưa chạy crop cho 20 ảnh còn lại.

## F. Outputs

- `reports/helmet_smart_crop_pilot/index.html`
- `reports/helmet_smart_crop_pilot/cvat_export_image_status.csv`
- `reports/helmet_smart_crop_pilot/crop_manifest.csv`
- `reports/helmet_smart_crop_pilot/bbox_audit.csv`
- `reports/helmet_smart_crop_pilot/summary.json`
- `reports/helmet_smart_crop_pilot/overview_boxed/`
- `reports/helmet_smart_crop_pilot/crop_clean/`
- `reports/helmet_smart_crop_pilot/crop_boxed/`

Không sửa CVAT Task, raw export, ảnh gốc, gói V13, Roboflow v4, RideSafe, API `detect(frame)` hoặc phần TV2/TV3/TV4.

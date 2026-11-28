# HELMET multi-site — chuẩn bị dữ liệu xác nhận cho CVAT

Ngày đóng gói: 2026-10-19  
Phạm vi: 12 motorcycle track đã được Nguyễn Thành Phát xác nhận trực quan trong pilot multi-site  
Trạng thái TV1: **FROZEN / NO-GO FOR TRAINING**

## 1. Trạng thái xác nhận

`manual_track_review.csv` có đúng 12 dòng. Cả bốn trường `passenger_present`, `pillion_helmet_visible`, `head_bbox_feasible` và `motorcycle_bbox_correct` đều là `YES` ở cả 12 track.

| Phạm vi | Track USER_CONFIRMED | Ảnh | Site |
|---|---:|---:|---:|
| Multi-site mới: Mandalay_2, Mandalay_1, Bago_urban, NyaungU_rural | 12 | 24 | 4 |
| Xác nhận trước: Yangon_II | 1 | 1 bbox `pillion_helmet` đã xác nhận | 1 |
| **Tổng** | **13** | — | **5** |

`USER_CONFIRMED` ở đây xác nhận nội dung ảnh và tính phù hợp của bbox motorcycle mục tiêu. Trạng thái này **không có nghĩa 24 ảnh đã hoàn tất annotation YOLO 5 lớp**. Mỗi ảnh mới chỉ có một bbox khởi tạo cho class `0 — motorcycle`; chưa tạo bbox class 1–4.

## 2. Gói ảnh CVAT

- `reports/helmet_multisite_cvat/helmet_multisite_24_images.zip`
- 24 JPEG, 12 track, hai frame/track, filename duy nhất.
- ZIP chỉ chứa 24 ảnh ở thư mục gốc; không chứa thumbnail, crop, ảnh vẽ bbox hoặc file phụ.
- Payload ảnh trong ZIP giống byte-for-byte với ảnh nguồn V11. Tổng payload 8.399.620 byte; kích thước ZIP 8.402.614 byte.
- SHA-256: `29a694614fe2ab34ad5d406cb989965f96def3f9ab81b5649f57f750a650cb26`.

Không tạo gói crop cho CVAT vì ảnh gốc 1920×1080 đã sẵn sàng và giữ được toàn bộ bối cảnh. Crop V12 chỉ tiếp tục đóng vai trò preview.

## 3. Annotation motorcycle khởi tạo

- Gói import: `reports/helmet_multisite_cvat/helmet_multisite_motorcycle_init_yolo.zip`
- Bản giải nén để kiểm tra: `reports/helmet_multisite_cvat/motorcycle_initial_annotations/`
- 24 label file, mỗi file đúng một dòng class `0`.
- Tọa độ được chuyển từ bbox HELMET gốc `(x,y,w,h)` sang YOLO normalized trên ảnh 1920×1080.
- 24/24 bbox nằm trong ảnh; sai số round-trip sau khi ghi 8 chữ số thập phân không quá 0,001 pixel.
- Không có nhãn class 1–4 và không suy bbox vùng đầu từ metadata `D/P1/P2/P3`.
- SHA-256: `788ac978d7898c66e2dfd019a2b7516528d5fb85cf2515b725b0fa60dba4289b`.

Schema trong `data.yaml`:

```text
0 — motorcycle
1 — pillion_helmet
2 — pillion_no_helmet
3 — rider_helmet
4 — rider_no_helmet
```

Gói có cấu trúc giống export Ultralytics YOLO Detection 1.0 đã dùng thành công ở CVAT Task 2679773: `data.yaml`, `train.txt` và `labels/train/*.txt`. Vì chưa upload/import tự động, khả năng import được đánh giá là **READY_FOR_NEW_TASK_IMPORT**, nhưng vẫn phải kiểm tra bbox trong CVAT sau import trước khi tiếp tục gán nhãn.

## 4. Manifest và nguồn gốc

`reports/helmet_multisite_cvat/image_manifest.csv` ánh xạ từng ảnh đến site, clip, track, frame, label tổ hợp gốc, archive/member OSF, bbox pixel, bbox YOLO, đường dẫn nguồn, kích thước, CRC32 và SHA-256.

Trạng thái từng ảnh trong manifest:

- `user_content_status = USER_CONFIRMED`;
- `annotation_status = MOTORCYCLE_INITIALIZED_ONLY_HEAD_CLASSES_PENDING`.

Nguồn: HELMET Dataset, <https://osf.io/4pwj8/>. Bài báo: H. Lin và cộng sự, *Helmet Use Detection of Tracked Motorcycles Using CNN-Based Multi-Task Learning*, IEEE Access 2020, <https://doi.org/10.1109/ACCESS.2020.3021357>. Giấy phép: CC BY 4.0. Attribution và mô tả thay đổi được lưu ở `reports/helmet_multisite_cvat/ATTRIBUTION_AND_LICENSE.txt`.

## 5. Cách tạo CVAT Task mới

1. Tạo một Task mới; không dùng Task 2679773 và không upload vào task cũ.
2. Tạo đúng năm label với tên: `motorcycle`, `pillion_helmet`, `pillion_no_helmet`, `rider_helmet`, `rider_no_helmet`.
3. Ở bước chọn dữ liệu, upload `helmet_multisite_24_images.zip`. Kiểm tra task có đúng 24 ảnh và giữ nguyên filename.
4. Sau khi task tạo xong, chọn **Upload annotations** và định dạng **Ultralytics YOLO Detection 1.0**, rồi chọn `helmet_multisite_motorcycle_init_yolo.zip`.
5. Mở tối thiểu một ảnh của mỗi site để kiểm tra bbox class 0 khớp preview V12. Nếu importer báo lỗi tên ảnh hoặc label mapping, dừng; không sửa ID thủ công trên hàng loạt ảnh.
6. Vẽ thủ công bbox vùng đầu cho tất cả đối tượng thuộc class 1–4 nhìn thấy được. Dùng metadata chỉ để hỗ trợ định vị, không dùng metadata thay cho quan sát ảnh.
7. Chỉ đánh dấu ảnh hoàn tất sau khi rà đủ motorcycle, driver, passenger và helmet status. Sau đó export một ZIP mới và audit lần cuối trước khi đưa vào processed dataset.

CVAT có thể gán internal label ID riêng, nhưng tên class và mapping trong gói phải giữ đúng như `data.yaml`. Không import gói annotation này vào task có thứ tự/tên class khác mà chưa kiểm tra mapping.

## 6. AI-assisted annotation

Workspace chưa có checkpoint nhận diện vùng đầu/helmet với class, phiên bản và giấy phép đã xác minh. OpenCV HOG trước đây chỉ đề xuất `person`, không đủ để phân biệt driver/pillion hoặc helmet status. Vì vậy V13 không tạo AI pre-label giả lập. Hướng an toàn hiện tại là dùng bbox motorcycle khởi tạo và gán nhãn class 1–4 thủ công trong CVAT.

## 7. Kiểm tra và giới hạn trước training

- Đúng 24 ảnh từ 12 track; không mất ảnh và không trùng filename.
- 24 checksum nguồn khớp ảnh trong ZIP.
- 24 bbox motorcycle hợp lệ và chuyển đổi YOLO đúng; 0 bbox ngoài biên.
- Dữ liệu gốc HELMET, các ZIP CVAT cũ và CSV xác nhận không thay đổi.
- Hai frame của cùng track chưa được chia split và phải luôn ở cùng một split.
- Chưa có split độc lập phù hợp theo camera/site; không dùng 24 ảnh này làm validation/test giả lập.
- 24 ảnh chưa hoàn tất class 1–4, nên không được đưa vào training.
- Một track Yangon_II trước đó chỉ có một bbox `pillion_helmet` được xác nhận; toàn ảnh đó vẫn chưa được xác nhận hoàn tất.
- Trước YOLOv8m cần hoàn tất gán nhãn, review chéo, export/audit CVAT, khóa manifest processed, thiết kế split group-aware và có validation/test thật đủ đại diện.

Không training, normalization, download mới hoặc thay đổi Roboflow v4, RideSafe, API `detect(frame)` hay phần TV2/TV3/TV4 trong V13.

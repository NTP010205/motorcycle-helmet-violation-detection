# TV1 — V19 Rapid Dataset QA & Colab Experiment

Ngày kiểm tra: 2026-10-19  
Trạng thái: **NO-GO cho EXPERIMENTAL TRAINING; NO-GO cho PRODUCTION TRAINING**

## Kết luận nhanh

Không tìm thấy export mới sau khi người dùng sửa Task CVAT `#2680938`. Toàn workspace chỉ có một export của task này:

- File: `data/raw/helmet_smart_crop_cvat_exports/task_2680938_annotations_2026_10_19_08_52_50_ultralytics yolo detection 1.0.zip`
- SHA-256: `b5d450a5b4bf9396e590b9eec9d9858b57174a7986ddadcf8983d90aadf59eb0`
- Kích thước: 8.766 byte
- Last write time: `2026-10-19 15:55:43 +07:00`

Tên file, nội dung và SHA-256 đều trùng với export đã audit trong V18. Vì vậy không có bằng chứng rằng tám bbox Bago đã sửa xuất hiện trong workspace. Không tạo dataset split, ZIP huấn luyện hoặc notebook Colab từ bản này.

## Đối chiếu tám bbox Bago

Các class ID hiện có vẫn là giá trị V18 trước khi sửa:

| Ảnh | Dòng label | Class hiện tại | Class cần thấy sau sửa V18 | Kết quả |
|---|---:|---:|---:|---|
| `Bago_urban_45__f052.png` | 2 | 1 | 2 | Chưa xuất hiện sửa đổi |
| `Bago_urban_45__f052.png` | 6 | 3 | 4 | Chưa xuất hiện sửa đổi |
| `Bago_urban_45__f062.png` | 1 | 1 | 2 | Chưa xuất hiện sửa đổi |
| `Bago_urban_45__f062.png` | 2 | 3 | 4 | Chưa xuất hiện sửa đổi |
| `Bago_urban_59__f050.png` | 1 | 3 | 4 | Chưa xuất hiện sửa đổi |
| `Bago_urban_59__f050.png` | 3 | 1 | 2 | Chưa xuất hiện sửa đổi |
| `Bago_urban_59__f060.png` | 1 | 3 | 4 | Chưa xuất hiện sửa đổi |
| `Bago_urban_59__f060.png` | 3 | 1 | 2 | Chưa xuất hiện sửa đổi |

## Hai quyết định annotation còn bị chặn

1. `Bago_urban_59__f050.png` vẫn chỉ có 3 bbox như V18. Export hiện tại không thể hiện việc xử lý đối tượng bị cắt ở mép trái. Ảnh này phải bị loại khỏi tập thử nghiệm cho đến khi export mới chứng minh đối tượng đã được annotate hoặc có quyết định loại trừ nhất quán.
2. `Mandalay_1_17__f067.png` và `Mandalay_1_17__f077.png` đều vẫn có hai bbox class 2 (`pillion_no_helmet`), trong đó có tình huống P0. Hai frame đang nhất quán về mặt file, nhưng chưa có export mới hoặc quyết định được ghi nhận để chứng minh quy ước P0 đã được người dùng chốt. Cả track `Mandalay_1/Mandalay_1_17/_c645fzvwc` phải bị chặn, không chỉ chặn một frame.

## Thống kê của file hiện có

Đây là số liệu của bản V18 cũ, không phải số liệu sau sửa:

| ID | Class | Bbox | Ảnh | Track độc lập |
|---:|---|---:|---:|---:|
| 0 | motorcycle | 31 | 24 | 12 |
| 1 | pillion_helmet | 27 | 24 | 12 |
| 2 | pillion_no_helmet | 11 | 8 | 4 |
| 3 | rider_helmet | 27 | 20 | 10 |
| 4 | rider_no_helmet | 4 | 4 | 2 |
| **Tổng** |  | **100** | **24** | **12** |

Kiểm tra lại trực tiếp trong ZIP:

- 24 file label và 24 dòng trong `train.txt`.
- Class ID chỉ nằm trong `0–4`.
- Không có tọa độ normalized ngoài `[0,1]`, bbox có kích thước không dương hoặc dòng trùng chính xác.
- Có đúng 11 bbox `pillion_no_helmet`, nhưng đây vẫn là số của bản chưa sửa.

## Train/validation/test và Colab

Chưa tạo split. Nếu chia từ export cũ, tám nhãn sai và các quyết định chưa chốt sẽ đi thẳng vào ground truth; một split hợp lệ về track cũng không sửa được lỗi nguồn này.

Do đó:

- **EXPERIMENTAL TRAINING: NO-GO tạm thời** — blocker là thiếu export mới, không phải lỗi hình học.
- **PRODUCTION TRAINING: NO-GO** — 24 ảnh/12 track vẫn chỉ phù hợp thử nghiệm kỹ thuật sau khi QA đạt; chưa đủ bằng chứng về độ phủ, tính độc lập camera/site và support ổn định cho năm lớp.
- Không tạo `dataset.zip` và `.ipynb` trong V19 này để tránh người dùng vô tình chạy trên annotation cũ.

## Cách khắc phục nhanh nhất

1. Trong CVAT Task `#2680938`, xác nhận các sửa đổi đã được **Save**.
2. Export lại bằng `Ultralytics YOLO Detection 1.0`.
3. Đặt ZIP mới vào `data/raw/helmet_smart_crop_cvat_exports/`; nên giữ tên timestamp do CVAT sinh và không ghi đè file cũ.
4. Kiểm tra thư mục có ít nhất hai export hoặc ZIP mới có SHA-256 khác `b5d450a5b4bf9396e590b9eec9d9858b57174a7986ddadcf8983d90aadf59eb0`.
5. Chạy lại V19. Khi tám sửa đổi và hai quyết định annotation được xác minh, mới tạo split theo track, dataset YOLO và notebook Colab gắn nhãn `EXPERIMENTAL`.

## Kiểm thử project

Lệnh: `python -m unittest discover -s tests`  
Kết quả: **101 tests pass, 0 fail**.

Trạng thái TV1 giữ nguyên: **FROZEN / NO-GO FOR TRAINING**.

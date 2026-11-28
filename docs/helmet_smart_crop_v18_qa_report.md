# V18 — Final Annotation QA & Colab Readiness

Ngày kiểm tra: 2026-10-19.

## Export được chọn

- File: `data/raw/helmet_smart_crop_cvat_exports/task_2680938_annotations_2026_10_19_08_52_50_ultralytics yolo detection 1.0.zip`
- Task ID trong filename: `2680938`.
- SHA-256: `b5d450a5b4bf9396e590b9eec9d9858b57174a7986ddadcf8983d90aadf59eb0`.
- Đây là file duy nhất trong thư mục export và khớp đủ 24 filename Smart Crop V16.

## Thống kê

| ID | Class | Bbox | Ảnh | Track độc lập |
|---:|---|---:|---:|---:|
| 0 | motorcycle | 31 | 24 | 12 |
| 1 | pillion_helmet | 27 | 24 | 12 |
| 2 | pillion_no_helmet | 11 | 8 | 4 |
| 3 | rider_helmet | 27 | 20 | 10 |
| 4 | rider_no_helmet | 4 | 4 | 2 |

Tổng cộng: 24 ảnh, 24 label, 100 bbox và 12 track độc lập. Mỗi track có đúng hai frame.

## Kiểm tra hình học

- Class ID ngoài 0–4: 0.
- Bbox không hữu hạn, kích thước không dương hoặc ngoài ảnh: 0.
- Dòng trùng chính xác: 0.
- Bbox cùng class có IoU từ 0,95 trở lên trong cùng ảnh: 0.
- Bbox khác class có cùng hình học: 0.
- Ảnh không có motorcycle: 0.

## Lỗi ngữ nghĩa phải sửa trong CVAT

Các box dưới đây bao quanh mũ công trường hoặc mũ vành, không phải mũ bảo hiểm xe máy. Chưa thay đổi annotation trong project.

| Ảnh | Dòng export | Hiện tại | Cần kiểm tra/sửa |
|---|---:|---|---|
| `Bago_urban_45__f052.png` | 2 | `1 pillion_helmet` | `2 pillion_no_helmet` — mũ bảo hộ trắng |
| `Bago_urban_45__f052.png` | 6 | `3 rider_helmet` | `4 rider_no_helmet` — mũ bảo hộ vàng |
| `Bago_urban_45__f062.png` | 1 | `1 pillion_helmet` | `2 pillion_no_helmet` — mũ bảo hộ trắng |
| `Bago_urban_45__f062.png` | 2 | `3 rider_helmet` | `4 rider_no_helmet` — mũ bảo hộ vàng |
| `Bago_urban_59__f050.png` | 1 | `3 rider_helmet` | `4 rider_no_helmet` — mũ vành, không phải helmet xe máy |
| `Bago_urban_59__f050.png` | 3 | `1 pillion_helmet` | `2 pillion_no_helmet` — mũ bảo hộ vàng |
| `Bago_urban_59__f060.png` | 1 | `3 rider_helmet` | `4 rider_no_helmet` — mũ vành, không phải helmet xe máy |
| `Bago_urban_59__f060.png` | 3 | `1 pillion_helmet` | `2 pillion_no_helmet` — mũ bảo hộ vàng |

`Bago_urban_59__f050.png` còn có một motorcycle/rider đội mũ bảo hộ vàng bị cắt một phần ở mép trái nhưng chưa được gán nhãn. Người dùng cần quyết định annotate đối tượng mép ảnh này hoặc đặt quy tắc loại trừ nhất quán; không được để nó mặc nhiên trở thành background.

Hai ảnh `Mandalay_1_17__f067.png` và `Mandalay_1_17__f077.png` có hai `pillion_no_helmet`, gồm cả hành khách ngồi phía trước. Hình học box hợp lệ, nhưng cần xác nhận quy ước project có coi hành khách phía trước/P0 là `pillion` hay không.

Các chênh lệch metadata còn lại xuất phát từ xe phụ trong crop hoặc đầu bị che khuất; không có đủ bằng chứng để tự thêm/xóa bbox.

## Train/validation/test

- Có thể group theo `site/clip_id/track_id`; hai frame cùng track phải ở cùng một split.
- Export hiện có 12 group, mỗi group hai ảnh.
- `pillion_no_helmet` chỉ có 4 track; có thể phân bố vào cả ba split nhưng rất mỏng.
- `rider_no_helmet` chỉ có 2 track, nên không thể có class này trong cả train, validation và test mà vẫn giữ split theo track.
- Sau khi sửa tám box mũ không hợp lệ, số track chứa class 2 và 4 dự kiến tăng; phải thống kê lại từ export mới trước khi tạo split.
- Split theo track vẫn chưa độc lập hoàn toàn theo camera/site. Dataset chỉ có bốn site.

## Quyết định readiness

- Colab technical smoke: `NOT_READY` với export hiện tại vì có lỗi class đã xác định và ít nhất một đối tượng mép ảnh chưa xử lý.
- Huấn luyện mô hình đủ chất lượng: `NOT_READY` vì chỉ có 24 ảnh/12 track, lớp hiếm và test độc lập chưa đáng tin cậy.
- Dataset YOLO và notebook Colab chưa được tạo từ export lỗi này.
- Trạng thái project giữ nguyên: `FROZEN / NO-GO FOR TRAINING`.

## Cách khắc phục nhanh nhất

1. Sửa tám box nêu trên trong Task #2680938.
2. Xử lý đối tượng mép trái của `Bago_urban_59__f050.png` theo một quy tắc nhất quán.
3. Xác nhận policy cho hành khách ngồi phía trước/P0.
4. Save và export lại `Ultralytics YOLO Detection 1.0` vào thư mục export.
5. Chạy lại QA ngắn; nếu sạch, tạo split 8/2/2 track và notebook Colab chỉ cho thử nghiệm kỹ thuật.

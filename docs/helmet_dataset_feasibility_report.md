# HELMET Dataset — báo cáo khả thi cho TV1

Ngày kiểm tra: 19/10/2026. Phạm vi: đọc metadata OSF, `Readme.txt`, `data_split.csv` và `annotation.zip`; không tải 7 archive ảnh, không tích hợp, normalize hoặc training. Trạng thái TV1 giữ nguyên **FROZEN / NO-GO FOR TRAINING**.

Nguồn chính:

- OSF: <https://osf.io/4pwj8/>
- OSF API: <https://api.osf.io/v2/nodes/4pwj8/>
- Bài báo: H. Lin và cộng sự, “Helmet Use Detection of Tracked Motorcycles Using CNN-Based Multi-Task Learning”, IEEE Access 2020, DOI <https://doi.org/10.1109/ACCESS.2020.3021357>
- Giấy phép: CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>

## 1. Khả năng truy cập và danh sách file thực tế

OSF API truy cập được và project đang ở trạng thái public. Cây file thực tế trong `HELMET_DATASET`:

| File | Byte | Dung lượng gần đúng | Mục đích |
|---|---:|---:|---|
| `annotation.zip` | 3.012.229 | 2,873 MiB | 910 CSV annotation |
| `data_split.csv` | 21.336 | 0,020 MiB | Train/validation/test theo clip |
| `Readme.txt` | 791 | <0,001 MiB | Mô tả định dạng |
| `F-measure.zip` | 1.014.623 | 0,968 MiB | Mã MATLAB đánh giá |
| `image/part_1.zip` | 4.693.924.414 | 4,372 GiB | Ảnh |
| `image/part_2.zip` | 4.763.012.557 | 4,436 GiB | Ảnh |
| `image/part_3.zip` | 4.487.756.257 | 4,180 GiB | Ảnh |
| `image/part_4.zip` | 4.729.671.413 | 4,405 GiB | Ảnh |
| `image/part_5.zip` | 4.744.737.081 | 4,419 GiB | Ảnh |
| `image/part_6.zip` | 4.349.041.754 | 4,050 GiB | Ảnh |
| `image/part_7.zip` | 1.092.842.740 | 1,018 GiB | Ảnh |

Bảy archive ảnh tổng cộng **28.860.491.216 byte, khoảng 26,879 GiB**. Không archive ảnh nào được tải trong lần khảo sát này.

## 2. Thông tin công bố trong bài báo

Bài báo mô tả 91.000 frame từ 910 clip, mỗi clip 10 giây ở 10 FPS và độ phân giải 1920×1080. Dữ liệu đến từ 12 observation site tại 7 thành phố ở Myanmar. Annotation được tạo bằng BeaverDam và được một annotator thứ hai kiểm tra.

Đơn vị annotation chính là một motorcycle track hay “continuous helmet use event” (CHUE). Bài báo mô tả:

- bbox hình chữ nhật bao quanh motorcycle đang hoạt động;
- liên kết bbox của cùng motorcycle qua nhiều frame;
- số rider;
- vai trò `D` cho driver, `P1`–`P3` cho passenger phía sau, và `P0` cho trẻ đứng phía trước driver;
- helmet status riêng cho từng vị trí rider.

Các thông tin trên là mô tả công bố. Việc bbox có thật sự là bbox đầu/người hay không được kiểm tra riêng từ file annotation thực tế ở phần sau.

## 3. Cấu trúc annotation thực tế

`annotation.zip` chứa đúng **910 CSV**. Tất cả có cùng header:

```text
track_id,frame_id,x,y,w,h,label
```

Ví dụ label thực tế:

```text
DHelmet
DNoHelmetP1NoHelmet
DHelmetP1Helmet
DHelmetP1NoHelmetP2Helmet
```

Kết quả đọc toàn bộ annotation nhỏ:

| Chỉ số | Kết quả |
|---|---:|
| CSV/clip | 910 |
| Dòng bbox theo frame | 283.377 |
| Motorcycle track/CHUE duy nhất | 10.006 |
| Số label tổ hợp | 36 |
| Track đổi label giữa các frame | 0 |
| Track có ít nhất một P1–P3 đội mũ | 2.644 |
| Sự kiện vị trí P1–P3 đội mũ | 2.673 |
| Track có ít nhất một P1–P3 | 4.415 |
| Tổng sự kiện vị trí P1–P3 | 4.979 |
| Track có driver đội mũ | 7.381 |

Điểm quan trọng: mỗi dòng chỉ có **một bbox `(x,y,w,h)` cho toàn motorcycle/nhóm rider** và một label tổ hợp cho cả xe. Không có `rider_id`, không có bbox riêng cho driver, passenger hoặc vùng đầu. Vì vậy có thể thống kê `pillion_helmet` ở cấp motorcycle event, nhưng không thể xuất trực tiếp bbox YOLO cho lớp `rider_helmet` hoặc `pillion_helmet`.

`P0` là trẻ đứng phía trước driver theo định nghĩa của bài báo; không được tự ép thành `PILLION` của đề tài.

## 4. Train/validation/test và tính độc lập

`data_split.csv` ánh xạ đủ 910 clip:

| Split | Clip | Motorcycle track | Track có P1–P3 đội mũ |
|---|---:|---:|---:|
| Training | 636 | 7.216 | 1.909 |
| Validation | 92 | 1.002 | 257 |
| Test | 182 | 1.788 | 478 |

Tên clip chứa site/camera proxy như `Bago_highway`, `Mandalay_1`, `Naypyitaw_2`. Cả 12 site prefix đều xuất hiện đồng thời trong training, validation và test. Do đó split công bố là độc lập theo clip, **không độc lập theo observation site/camera**.

Metadata không cung cấp timestamp hay session ID đủ để chứng minh các clip cùng site không liền kề trong video nguồn. Nếu dùng cho đánh giá của đề tài, cần tạo split mới theo site/camera group hoặc session provenance sau khi xác minh ảnh; không được dùng frame/clip gần nhau ở nhiều split rồi gọi là đánh giá độc lập.

## 5. Giấy phép

OSF API gắn project với **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Giấy phép cho phép sao chép, sử dụng và tạo bản phái sinh, kể cả chia sẻ, với điều kiện ghi công nguồn, dẫn giấy phép và nêu rõ các thay đổi.

Vì vậy nguồn phù hợp để sử dụng cho đồ án về mặt giấy phép, với điều kiện README/báo cáo/model card giữ attribution cho Lin và cộng sự, liên kết OSF/DOI/CC BY 4.0 và mô tả phần annotation bổ sung hoặc chuyển đổi do nhóm thực hiện.

## 6. Khoảng cách tới detector YOLOv8m 5 lớp

HELMET có đúng thông tin ngữ nghĩa cần tìm — vị trí driver/passenger và helmet status — nhưng không có bbox riêng cho đầu/người. Để dùng với kiến trúc hiện tại, cần:

1. Chọn frame đại diện từ các CHUE có `P1`–`P3` đội mũ, không đếm nhiều frame cùng track thành nhiều tình huống độc lập.
2. Dùng label tổ hợp chỉ để chọn candidate; người gán nhãn vẫn phải xem ảnh và xác nhận đúng rider.
3. Vẽ thủ công bbox phù hợp với quy ước 5 lớp của project cho `rider_helmet`, `rider_no_helmet`, `pillion_helmet`, `pillion_no_helmet`; bbox motorcycle hiện có có thể chuyển sang lớp `motorcycle` sau khi kiểm tra hình học.
4. Ghi manifest liên kết bbox mới với `video_id`, `track_id`, frame, vị trí D/P1–P3, người duyệt và lý do.
5. Kiểm tra chéo các trường hợp che khuất, nhiều passenger và P0; không suy bbox đầu từ bbox toàn xe.
6. Chia lại theo site/camera hoặc session trước khi train/validation/test.

Không thay kiến trúc sang classifier theo crop motorcycle và không triển khai association trong bước khảo sát này.

## 7. Kết luận và quyết định tải tiếp

- **Có tiềm năng cao về ngữ nghĩa:** 2.644 motorcycle track có ít nhất một passenger P1–P3 đội mũ.
- **Không dùng trực tiếp cho YOLOv8m 5 lớp:** thiếu bbox đầu/người riêng.
- **Giấy phép phù hợp:** CC BY 4.0, cần attribution và ghi thay đổi.
- **Split cần làm lại:** split có sẵn không độc lập theo site/camera.

Khuyến nghị **CONDITIONAL GO** cho một pilot ảnh nhỏ, chỉ khi nhóm chấp nhận gán bbox thủ công có kiểm chứng. Bước hợp lý tiếp theo là tải duy nhất `part_7.zip` — archive nhỏ nhất, khoảng 1,018 GiB — rồi chọn một số CHUE `P1Helmet/P2Helmet/P3Helmet` thuộc nhiều site để ước lượng tỷ lệ ảnh dùng được và công sức gán nhãn. Không tải cả 26,879 GiB ở thời điểm này.

Nếu nhóm không thể dành nguồn lực gán bbox đầu/người, kết luận chuyển thành **NO-GO cho tích hợp detector**, dù dataset vẫn hữu ích cho bài toán classification/tracking gốc của tác giả.

## 8. Cập nhật pilot `part_7.zip`

Central directory của `part_7.zip` đã được đọc bằng HTTP Range mà không tải archive. Archive chứa 28 clip/2.800 ảnh thuộc duy nhất site `Yangon_II`, 174 motorcycle track và 8 track có P1–P3 đội mũ. Đã lấy riêng 18 ảnh đại diện, tổng 6,60 MiB, để chuẩn bị CVAT.

Vì số track và site ít, quyết định hiện tại là **GO cho pilot gán nhãn 8 track/18 ảnh đã chọn lọc** nhưng **NO-GO cho tải toàn `part_7.zip`**. Xem [kế hoạch pilot](helmet_pilot_plan.md).

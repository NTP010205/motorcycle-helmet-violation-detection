# RideSafe-400 — kế hoạch pilot kiểm chứng hình ảnh TV1

Ngày lập: 18/10/2026. Đóng pilot: 19/10/2026. Phạm vi chỉ gồm nghiên cứu nguồn bổ sung; không tích hợp, normalize, train hoặc evaluate. Trạng thái pilot là **NO-GO_FOR_PILLION_HELMET_SUPPLEMENT**; trạng thái TV1 và Roboflow v4 vẫn **FROZEN / NO-GO FOR TRAINING**.

## 1. Video được chọn

Đơn vị review là chuỗi liên tục và nhóm track, không phải từng frame lặp. Năm video dưới đây đều nằm trong `videoset1_videos_part2.zip`, giúp tránh phải tải cả hai archive nếu phương án HTTP Range không dùng được.

| Video ID | Frame gốc đại diện cần xem | Chuỗi | Nhóm track | Candidate frame | Lý do |
|---|---|---:|---:|---:|---|
| `20211125125221_0060` | 80, 190, 1100, 1125, 1150, 1180, 1245 | 7 | 5 | 46 | Nhiều chuỗi/nhóm nhất; gồm tình huống 2–4 rider và cả helmet/no_helmet |
| `20211125153718_0060` | 10, 1305, 1425 | 3 | 3 | 4 | Ba motorcycle/nhóm rider độc lập tại các đoạn xa nhau |
| `20220824142116_0060` | 1080, 1105, 1120 | 3 | 1 | 4 | Đợt ghi năm 2022; kiểm tra độ ổn định của cùng nhóm qua các đoạn rời |
| `20211125145036_0060` | 710, 775 | 2 | 1 | 2 | Helmet track thay đổi giữa hai đoạn; hữu ích để kiểm tra chất lượng nhãn |
| `20221010143306_0060` | 615 | 1 | 1 | 5 | Đợt ghi 2022-10, tăng đa dạng thời gian metadata |

Tổng pilot: **16 chuỗi review, 11 candidate track group, 61 candidate frame**. Chỉ 16 frame keyframe thủ công đại diện được chọn; các frame liên tiếp không được tính thành mẫu độc lập.

Tất cả frame review có bbox hợp lệ, `keyframe=1`, đúng một motorcycle, ít nhất hai rider liên kết bằng `association_id == motor_track_id` trong cùng frame và không thuộc trường hợp association mơ hồ. Helmet vẫn không có liên kết trực tiếp tới rider, vì vậy role và helmet status ban đầu đều là `UNKNOWN`.

Chi tiết từng chuỗi và track nằm tại `reports/ridesafe_pilot_selection.csv`.

## 2. Xác minh nguồn và archive

- Manifest Parquet do Hugging Face sinh cho dataset ghi đường dẫn đầy đủ dạng `zip://videoset1_videos_part2/<video>.mp4::.../videoset1_videos_part2.zip` cho cả năm video. Membership không được suy ra từ thứ tự filename.
- Central directory của ZIP đã được đọc qua HTTP Range và xác nhận chính xác cả năm member.
- `videoset1_videos_part2.zip` có kích thước **4.502.074.382 byte** (4,19 GiB; giao diện Hugging Face làm tròn 4,5 GB).
- Máy chủ trả `Accept-Ranges: bytes`, HTTP `206` và `Content-Range` đúng khi yêu cầu một byte.
- Năm MP4 có tổng kích thước nén **452.262.657 byte** (431,3 MiB), giải nén **503.316.480 byte** (480 MiB). Do đó có thể lấy riêng member đáng tin cậy mà không tải toàn bộ ZIP.

Nguồn kiểm tra:

- Dataset: <https://huggingface.co/datasets/DeepBug/RideSafe-400/tree/main>
- Archive part2: <https://huggingface.co/datasets/DeepBug/RideSafe-400/blob/main/videoset1_videos_part2.zip>
- Tài liệu HTTP Range/streaming: <https://huggingface.co/docs/hub/datasets-streaming>

### Lệnh chỉ kiểm tra metadata, không tải MP4

```powershell
python src/data_prep/fetch_hf_zip_members.py `
  --archive part2 `
  --member 20211125125221_0060.mp4 `
  --member 20211125153718_0060.mp4 `
  --member 20220824142116_0060.mp4 `
  --member 20211125145036_0060.mp4 `
  --member 20221010143306_0060.mp4
```

### Lệnh lấy riêng năm MP4 — chỉ chạy sau khi được phê duyệt

Yêu cầu tối thiểu khoảng 1 GiB trống cho MP4 và biên an toàn. Script từ chối ghi đè file có sẵn, kiểm tra dung lượng đĩa và xác minh kích thước sau giải nén.

```powershell
python src/data_prep/fetch_hf_zip_members.py `
  --archive part2 `
  --member 20211125125221_0060.mp4 `
  --member 20211125153718_0060.mp4 `
  --member 20220824142116_0060.mp4 `
  --member 20211125145036_0060.mp4 `
  --member 20221010143306_0060.mp4 `
  --extract `
  --output-dir data/raw/ridesafe_candidate/pilot_videos
```

### Phương án dự phòng tải một archive

Nếu HTTP Range bị chặn hoặc không ổn định ở mạng thực tế, chỉ tải part2, không tải toàn bộ dataset 37,8 GB. Cần tối thiểu **6 GiB trống** để giữ ZIP 4,19 GiB, trích năm MP4 và có biên an toàn; cần khoảng **10 GiB** nếu giải nén toàn archive.

```powershell
hf download hf://datasets/DeepBug/RideSafe-400/videoset1_videos_part2.zip `
  --local-dir data/raw/ridesafe_candidate/downloads
```

Lệnh dự phòng trên chưa được chạy.

## 3. Visual review đã chuẩn bị

Sau khi năm MP4 có mặt cục bộ:

```powershell
python src/data_prep/review_ridesafe_pilot.py `
  --video-dir data/raw/ridesafe_candidate/pilot_videos `
  --xml-dir data/raw/ridesafe_candidate/videoset1_xml_annots_with_rider_motor_poly `
  --plan reports/ridesafe_pilot_selection.csv `
  --candidates reports/ridesafe_pillion_candidates.csv `
  --output-dir reports/ridesafe_pilot_review `
  --context-steps 2
```

Công cụ thực hiện:

1. Kiểm tra `start_frame`, `stop_frame`, `size` và `frame_filter` của CVAT. Với cả năm XML: `start=0`, `stop=1495`, `size=300`, `step=5`, mọi box frame đều thẳng hàng; trạng thái `VERIFIED_DIRECT_SOURCE_FRAME_INDEX`.
2. Dùng trực tiếp chỉ số frame gốc trong XML, không nhân 5. Context `±2 step` tương ứng các frame nguồn cách 5 và 10 frame.
3. Đọc frame count, FPS và độ phân giải từ MP4. XML không khai báo FPS nên FPS chỉ lấy từ video và được ghi rõ; công cụ dừng nếu FPS không hợp lệ.
4. Dừng nếu độ phân giải video khác XML `2560×1440` hoặc video không chứa frame yêu cầu.
5. Vẽ `motorcycle`, `rider`, `helmet`, `no_helmet`, track ID, `motor_track_id` và `association_id`.
6. Sinh `index.html`, `review_metadata.json`, ảnh context và `manual_review.csv` mà không thay đổi video/XML.

Bảng duyệt đã được khởi tạo với 35 hàng rider tại `reports/ridesafe_pilot_review_template.csv`. Các cột bắt buộc gồm video, frame, motorcycle/group, rider, helmet status, `DRIVER/PILLION/UNKNOWN`, label quality, reviewer decision và notes.

## 4. Điều kiện GO/NO-GO sau pilot

`GO` ở đây chỉ có nghĩa tiếp tục gán nhãn RideSafe như nguồn bổ sung, **không phải GO training**.

- GO khi có ít nhất **3 candidate track group độc lập thuộc ít nhất 2 video** cho thấy rõ người ngồi sau đội mũ, bbox/association đúng và người duyệt có thể xác định role mà không dựa đơn thuần vào vị trí trái/phải.
- Chỉ đếm một track group/tình huống một lần; frame và đoạn lặp không tăng số mẫu độc lập.
- Nếu đạt GO: gán thủ công helmet→rider và role trên toàn chuỗi phù hợp, lưu manifest bằng chứng, kiểm tra chéo người duyệt, rồi chia train/val/test theo video hoặc phiên ghi hình trước khi training.
- NO-GO nếu có dưới 3 tình huống rõ, kết quả chỉ tập trung trong một video, helmet box thường không thuộc rider, hoặc role vẫn không xác định. Khi đó không tải thêm hàng chục GB.

Cho đến khi pilot được duyệt thủ công, RideSafe chỉ là **nguồn bổ sung tiềm năng** và TV1 vẫn FROZEN / NO-GO.

## 5. Detailed visual review

Sau khi ảnh toàn cảnh ban đầu không đủ lớn để duyệt vai trò, công cụ đã được mở rộng và kết quả mới được đặt tại `reports/ridesafe_pilot_review_detailed/`; báo cáo cũ được giữ nguyên.

- Mỗi frame có cặp ảnh sạch/có bbox cho toàn cảnh, crop toàn bộ motorcycle+rider liên kết và crop vùng đầu.
- Crop được tạo từ frame MP4 decode ở `2560×1440`, không lấy từ thumbnail và không resize/upscale.
- Mỗi chuỗi có ba frame trước/sau theo `step=5`; tất cả được đặt dưới 11 track group độc lập.
- Rider có vùng đầu ước lượng nhỏ hơn 24 px hoặc `occluded=1` được đánh dấu `INSUFFICIENT_VISUAL_EVIDENCE`.
- File `manual_group_review.csv` có một hàng trên mỗi rider trong mỗi track group. Script giữ lại quyết định đã nhập khi chạy lại.
- Giá trị điền khuyến nghị: role `DRIVER/PILLION/UNKNOWN`; helmet status `HELMET/NO_HELMET/UNKNOWN`; visual quality `CLEAR/PARTIAL/INSUFFICIENT_VISUAL_EVIDENCE`; reviewer decision `CONFIRMED/NEEDS_REVIEW/REJECTED`.
- `review_summary.json` chỉ đếm group `pillion_helmet` khi có đồng thời `role=PILLION`, `helmet_status=HELMET`, `reviewer_decision=CONFIRMED`.

Lệnh tổng hợp lại CSV sau khi người dùng điền, không decode video:

```powershell
python src/data_prep/review_ridesafe_pilot.py `
  --summarize-csv reports/ridesafe_pilot_review_detailed/manual_group_review.csv
```

## 6. Đóng pilot RideSafe-400

Quyết định ngày 19/10/2026: **`NO-GO_FOR_PILLION_HELMET_SUPPLEMENT`**.

- Đã kiểm tra 5 video, 16 chuỗi và 11 track group độc lập; 25 hàng rider đã được xem trực tiếp.
- Không có track group nào cung cấp bằng chứng đủ rõ để đề xuất `PILLION + HELMET`.
- Các CSV đề xuất vẫn là `NEEDS_REVIEW`; không có đề xuất nào được tự chuyển thành `CONFIRMED`.
- Kết luận chỉ áp dụng cho pilot hiện tại và mục tiêu bổ sung `pillion_helmet`. Không suy rộng thành khẳng định toàn bộ RideSafe-400 không có người ngồi sau đội mũ.
- Không tải thêm RideSafe, không tích hợp, không normalize và không training từ nguồn này.
- XML, MP4, ảnh review và các báo cáo cũ được giữ nguyên làm bằng chứng audit.

Nguồn bổ sung tiếp theo được khảo sát là HELMET Dataset; xem [báo cáo khả thi](helmet_dataset_feasibility_report.md).

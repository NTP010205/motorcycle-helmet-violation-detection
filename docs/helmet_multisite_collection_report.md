# HELMET multi-site data collection — V11

Ngày kiểm tra: 2026-10-19  
Phạm vi: chọn candidate và xác định cách tải riêng từng ảnh bằng HTTP Range  
Trạng thái TV1: `FROZEN / NO-GO FOR TRAINING`

## A. Dữ liệu và xác nhận V10

Đường dẫn manifest đúng là:

```text
reports/helmet_pilot_confirmation/pillion_helmet_review.csv
```

File tồn tại và SHA-256 trước/sau V11 vẫn là:

```text
9e1aa80175eba1a684abb01bc6332e0a1d8e45e783fac027ce65fdb1d034b293
```

Hai quyết định được giữ nguyên:

- `Yangon_II_27__f035.jpg`: `USER_CONFIRMED`.
- `Yangon_II_29__f001.jpg`: `NEEDS_REVIEW`.

V11 không sửa CVAT ZIP, raw dataset hoặc manifest xác nhận.

## B. Selection 12 track

Selection được tạo từ `annotation.zip` và `data_split.csv`. Candidate phải có `P1Helmet`, `P2Helmet` hoặc `P3Helmet`; `P0` không được tính là pillion. Mỗi track cần hai frame cách nhau ít nhất 10 frame, bbox motorcycle/group có diện tích tối thiểu 20.000 px² và cách biên ảnh ít nhất 24 px.

Metadata không có trường che khuất. Vì vậy `occlusion` và chất lượng vùng đầu vẫn là `UNKNOWN` cho tới khi xem ảnh.

| Site | Candidate có P1–P3 Helmet | Đủ 2 frame theo lọc hình học | Đã chọn |
|---|---:|---:|---:|
| Mandalay_2 | 1.459 | 429 | 3 |
| Mandalay_1 | 630 | 486 | 3 |
| Bago_urban | 107 | 70 | 3 |
| NyaungU_rural | 119 | 92 | 3 |
| **Tổng** | **2.315** | **1.077** | **12** |

Mười hai track có track ID và clip ID khác nhau. Metadata chứng minh đây là 12 track annotation độc lập; chưa đủ provenance để khẳng định các clip khác nhau không ghi lại cùng một xe ngoài đời.

| Site | Clip / track | Label metadata | Frame | Archive |
|---|---|---|---|---|
| Mandalay_2 | `Mandalay_2_68` / `_hm4p97gtr` | `DHelmetP1NoHelmetP2NoHelmetP3Helmet` | 2, 12 | `part_4.zip` |
| Mandalay_2 | `Mandalay_2_181` / `_er3c2wyxw` | `DHelmetP1NoHelmetP2Helmet` | 86, 96 | `part_4.zip` |
| Mandalay_2 | `Mandalay_2_47` / `_8tm4drmmr` | `DHelmetP1Helmet` | 54, 64 | `part_3.zip` |
| Mandalay_1 | `Mandalay_1_17` / `_c645fzvwc` | `DHelmetP0NoHelmetP1NoHelmetP2Helmet` | 67, 77 | `part_2.zip` |
| Mandalay_1 | `Mandalay_1_120` / `_4xglufs3m` | `DHelmetP1Helmet` | 16, 26 | `part_2.zip` |
| Mandalay_1 | `Mandalay_1_216` / `_ytkfc2kny` | `DHelmetP1Helmet` | 10, 23 | `part_3.zip` |
| Bago_urban | `Bago_urban_58` / `_umof2ggyl` | `DNoHelmetP1HelmetP2Helmet` | 40, 50 | `part_2.zip` |
| Bago_urban | `Bago_urban_59` / `_x65x71zik` | `DHelmetP1Helmet` | 50, 60 | `part_2.zip` |
| Bago_urban | `Bago_urban_45` / `_5ykaodtyx` | `DHelmetP1Helmet` | 52, 62 | `part_2.zip` |
| NyaungU_rural | `NyaungU_rural_3` / `_8jufvdk7d` | `DHelmetP1NoHelmetP2Helmet` | 90, 100 | `part_5.zip` |
| NyaungU_rural | `NyaungU_rural_26` / `_dbepqqa38` | `DNoHelmetP1Helmet` | 68, 78 | `part_5.zip` |
| NyaungU_rural | `NyaungU_rural_10` / `_a70gml214` | `DHelmetP1Helmet` | 61, 71 | `part_5.zip` |

Track `Mandalay_1_17` có P0 trong label, nhưng candidate được chọn vì `P2Helmet`; P0 không được sử dụng như pillion.

## C. Archive và dung lượng

Đã đọc central directory thật của `part_1.zip` đến `part_6.zip` bằng HTTP Range. `part_7.zip` dùng inventory đã có. Mỗi archive mới trả đúng partial content; không archive đầy đủ và không ảnh candidate nào được tải.

| Archive | Member | Range request | Byte central directory đã đọc |
|---|---:|---:|---:|
| `part_1.zip` | 13.434 | 4 | 1.320.342 |
| `part_2.zip` | 15.555 | 4 | 1.528.531 |
| `part_3.zip` | 14.848 | 4 | 1.456.078 |
| `part_4.zip` | 14.142 | 4 | 1.399.015 |
| `part_5.zip` | 16.262 | 4 | 1.628.553 |
| `part_6.zip` | 14.848 | 4 | 1.479.345 |

Sáu central directory mới dùng tổng cộng 8.811.864 byte, khoảng 8,40 MiB. Selection chỉ dùng bốn archive: `part_2`, `part_3`, `part_4`, `part_5`.

| Archive | Ảnh chọn | Payload nén |
|---|---:|---:|
| `part_2.zip` | 10 | 3.493.357 byte |
| `part_3.zip` | 4 | 1.293.573 byte |
| `part_4.zip` | 4 | 1.520.125 byte |
| `part_5.zip` | 6 | 2.038.735 byte |
| **Tổng** | **24** | **8.345.790 byte (7,96 MiB)** |

Kích thước ảnh sau giải nén dự kiến chính xác theo ZIP directory là 8.399.620 byte, khoảng 8,01 MiB. Lệnh tải chọn lọc phải đọc lại khoảng 5,73 MiB central directory của bốn archive, nên tổng truyền dự kiến khoảng 13,7 MiB cộng phần header nhỏ. Dành 20 MiB ổ đĩa là đủ cho source image và bản đổi tên dùng review.

HTTP Range đã được xác minh ở cấp archive. Công cụ có thể lấy member riêng và kiểm tra kích thước cùng CRC-32. V11 chưa chạy nhánh tải member nên `new_images_downloaded = 0`.

## D. Visual review đã chuẩn bị

`reports/helmet_multisite_pilot/index.html` tái sử dụng hàm HTML review hiện có. Trang đã có 12 nhóm track và 24 vị trí ảnh; liên kết ảnh sẽ hoạt động sau khi chạy lệnh tải chọn lọc.

`track_review.csv` có một hàng cho mỗi track và các trường cần điền:

- `actual_rear_passenger`: `YES / NO / UNKNOWN`.
- `rear_passenger_helmet`: `YES / NO / UNKNOWN`.
- `head_clear_for_annotation`: `YES / NO / UNKNOWN`.
- `motorcycle_bbox_correct`: `YES / NO / UNKNOWN`.
- `reviewer_decision`: giữ `PENDING` cho đến khi người dùng duyệt.
- `evidence_frame_ids` và `notes`: ghi frame làm bằng chứng và vấn đề quan sát.

Không track mới nào được đánh dấu `CONFIRMED`.

## E. Lệnh tải chọn lọc sau khi người dùng đồng ý

Kiểm tra kế hoạch trước khi tải:

```powershell
Set-Location '.'
Import-Csv -LiteralPath '.\reports\helmet_multisite_pilot\image_download_plan.csv' |
    Select-Object image_name, observation_site, track_id, archive, member, compressed_bytes |
    Format-Table -AutoSize
```

Tải đúng 24 member đã khóa trong kế hoạch, kiểm tra size/CRC, đổi tên cho review và cập nhật HTML:

```powershell
Set-Location '.'
python .\reports\helmet_multisite_pilot\prepare.py --download-approved
```

Mở trang review:

```powershell
Start-Process '.\reports\helmet_multisite_pilot\index.html'
```

Sau khi xem hai frame của từng track, điền `track_review.csv`. Mục tiêu pilot là tối thiểu 3 track `pillion_helmet` được người dùng xác nhận từ ít nhất 2 site. Đạt mục tiêu này chỉ cho phép cân nhắc mở rộng annotation; trạng thái training vẫn giữ `FROZEN / NO-GO`.

## File tạo hoặc sửa

- `reports/helmet_multisite_pilot/selection.csv`
- `reports/helmet_multisite_pilot/image_tasks.csv`
- `reports/helmet_multisite_pilot/image_download_plan.csv`
- `reports/helmet_multisite_pilot/track_review.csv`
- `reports/helmet_multisite_pilot/index.html`
- `reports/helmet_multisite_pilot/summary.json`
- `reports/helmet_multisite_pilot/archive_catalog.json`
- `reports/helmet_multisite_pilot/inventory/part_1.zip.json` đến `part_6.zip.json`
- `reports/helmet_multisite_pilot/prepare.py`
- `docs/helmet_multisite_collection_report.md`
- `src/data_prep/helmet_pilot.py`
- `tests/test_helmet_pilot.py`
- `tests/test_helmet_multisite_pilot.py`

## Kiểm thử

Đã chạy `python -m unittest discover -s tests`: **72 tests pass, 0 fail**.

Các test V11 kiểm tra cân bằng 3 track/site, 12 track và 24 ảnh không trùng, archive membership, tổng byte từ central directory, trạng thái `NOT_DOWNLOADED`/`PENDING`, và việc giữ nguyên manifest xác nhận V10.

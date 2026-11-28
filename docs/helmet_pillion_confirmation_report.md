# HELMET Dataset — xác nhận pillion_helmet và kế hoạch giai đoạn tiếp theo

Ngày kiểm tra: 2026-10-19  
Phạm vi: CVAT Task 2679773 và metadata HELMET đã có trong workspace  
Trạng thái: `FROZEN / NO-GO FOR TRAINING`

## A. CVAT EXPORT STATUS

Đã đọc đúng export mới nhất:

```text
data/raw/helmet_cvat_pilot/task_2679773_annotations_2026_10_18_20_26_41_ultralytics yolo detection 1.0.zip
SHA-256: 32da1bdff84c6e9e1d584d83d3f08ced297a06b7616465b3198df87b3de266f4
```

ZIP có `data.yaml`, `train.txt` và 10 label file. Mapping khớp schema TV1:

| ID | Class | Bbox |
|---:|---|---:|
| 0 | motorcycle | 29 |
| 1 | pillion_helmet | 2 |
| 2 | pillion_no_helmet | 23 |
| 3 | rider_helmet | 17 |
| 4 | rider_no_helmet | 9 |
| | **Tổng** | **80** |

| Chỉ số | Kết quả |
|---|---:|
| Ảnh trong `train.txt` | 18 |
| Ảnh có label file | 10 |
| Ảnh chưa có label file | 8 |
| Bbox YOLO hợp lệ về tọa độ | 80/80 |
| Ảnh được người dùng xác nhận hoàn tất toàn bộ | 0 |

`YOLO bbox hợp lệ`, `bbox được người dùng xác minh` và `ảnh hoàn tất annotation` là ba trạng thái độc lập. Export hợp lệ không tự động chứng minh nhãn đúng hoặc ảnh đã gán đủ.

So với export `20_08_30`, bản mới thêm hai label file, mỗi file 3 bbox:

- `Yangon_II_27__f035.jpg`: class 0, 1 và 4.
- `Yangon_II_29__f001.jpg`: class 0, 1 và 3.

Không phát hiện bbox bị xóa hoặc đổi class trong hai ảnh này. Một số file khác chỉ thay đổi thứ tự dòng.

## B. CONFIRMATION RESULT

Mỗi ảnh mục tiêu có đúng một bbox class 1, vì vậy không có `ANNOTATION_MATCH_AMBIGUOUS`.

| Ảnh | Track | Bbox YOLO `x_center y_center width height` | Pixel `x1 y1 x2 y2` trên ảnh 1920×1080 | Review |
|---|---|---|---|---|
| `Yangon_II_27__f035.jpg` | `_h1516e9mc` | `0.097633 0.620347 0.012516 0.021083` | `175.440 658.590 199.471 681.360` | `USER_CONFIRMED` |
| `Yangon_II_29__f001.jpg` | `_z14lnc692` | `0.327396 0.621231 0.006167 0.027000` | `622.680 656.349 634.521 685.509` | `NEEDS_REVIEW` |

Kết quả review:

- `Yangon_II_27__f035.jpg`: Nguyễn Thành Phát xác nhận bbox class 1 là người ngồi sau đội mũ bảo hiểm xe máy thật. Chỉ bbox này được xác nhận. Ảnh chưa được đánh dấu hoàn tất.
- `Yangon_II_29__f001.jpg`: bbox class 1 vẫn `NEEDS_REVIEW`. Không đổi sang `pillion_no_helmet`, không xóa và không dùng như ground truth.
- Metadata của track `_h1516e9mc` là `DHelmetP1Helmet`, nhưng export của `Yangon_II_27__f035.jpg` đang có class 4 `rider_no_helmet`. Đây là mâu thuẫn cần duyệt riêng. Nó không làm mất xác nhận class 1, nhưng chặn việc coi toàn ảnh là hoàn chỉnh.

Thống kê review class 1:

| Trạng thái | Bbox | Track độc lập |
|---|---:|---:|
| `USER_CONFIRMED` | 1 | 1 |
| `NEEDS_REVIEW` | 1 | 1 |

Không đếm hai frame hay nhiều frame của một motorcycle track thành nhiều tình huống độc lập.

## C. DATASET FEASIBILITY

Kết luận: **CONDITIONAL GO cho thu thập chọn lọc và gán nhãn bổ sung; NO-GO cho training**.

Điểm thuận lợi:

- HELMET metadata chứa role D/P1/P2/P3 và helmet status theo vị trí.
- Toàn bộ metadata có 2.644 motorcycle track mang ít nhất một `P1Helmet`, `P2Helmet` hoặc `P3Helmet`.
- Một bbox `pillion_helmet` đã được người dùng xác minh trực tiếp, chứng minh nguồn có thể cung cấp ví dụ phù hợp với detector 5 lớp.
- Nguồn dùng giấy phép CC BY 4.0, phù hợp cho đồ án nếu ghi công và mô tả phần annotation bổ sung.

Giới hạn:

- Một track được xác nhận không đủ đại diện để huấn luyện hoặc đánh giá.
- 18 ảnh pilot hiện tại đều thuộc `Yangon_II`; chưa đo được đa dạng địa điểm/camera.
- HELMET gốc chỉ có bbox toàn motorcycle/group. Bbox vùng đầu là annotation mới của nhóm và phải được kiểm tra nhất quán.
- Hai bbox class 1 rất nhỏ: khoảng 24×23 px và 12×29 px. Bbox nhỏ, che khuất và lệch vài pixel có thể làm chất lượng nhãn không ổn định.
- Split gốc độc lập theo clip nhưng 12 site đều xuất hiện ở train/validation/test. Không thể coi đây là đánh giá độc lập theo camera/site.
- Các frame cùng track hoặc clip gần nhau có nguy cơ leakage. Mọi frame của một track phải ở cùng split; ưu tiên giữ cả site/camera/session trong cùng group khi chia dữ liệu.

## D. NEXT DATA COLLECTION PLAN

Số liệu dưới đây là candidate theo metadata, chưa phải ảnh đã xác minh:

| Observation site | Track metadata có P1–P3 Helmet |
|---|---:|
| Mandalay_2 | 1.459 |
| Mandalay_1 | 630 |
| NyaungU_rural | 119 |
| Bago_urban | 107 |
| Pakokku_urban | 88 |
| NyaungU_urban | 68 |
| Naypyitaw_2 | 48 |
| Naypyitaw_1 | 42 |
| Bago_highway | 39 |
| Pathein_rural | 21 |
| Bago_rural | 12 |
| Yangon_II | 11 |

`P3Helmet` chỉ xuất hiện ở 7 track metadata và đều thuộc `Mandalay_2`; đây là candidate hiếm, chưa được xác minh bằng ảnh.

### Đợt 0 — hoàn tất pilot hiện tại

- Không tải thêm dữ liệu.
- Duyệt 8 ảnh chưa có label file và rà lại các ảnh đã có label nhưng chưa xác nhận hoàn tất.
- Giải quyết bbox class 1 của `_z14lnc692` và mâu thuẫn rider của `_h1516e9mc`.
- Báo cáo kết quả theo 8 motorcycle track của pilot, không theo 18 frame.
- Công sức kế hoạch: khoảng 1–2 giờ gồm annotation và một lượt review. Đây là ước lượng lập kế hoạch, chưa phải thời gian đo thực tế.

Gate đề xuất: chỉ sang đợt mới khi đã biết tỷ lệ track dùng được trong đủ 8 track hiện tại và có ít nhất vài track `pillion_helmet` rõ, bbox đầu nhất quán. Một trường hợp hiện tại chưa đạt gate này.

### Đợt 1 — 12 track đa site

1. Chỉ đọc central directory của các archive chưa inventory bằng HTTP Range. Không tải toàn ZIP. Nếu server không trả `206 Partial Content`, dừng và xin quyết định.
2. Ánh xạ clip candidate sang archive bằng membership thực tế, không đoán theo filename hay số part.
3. Chọn 12 track độc lập từ ít nhất 4 site ngoài `Yangon_II`:
   - 4 track `Mandalay_2`, ưu tiên P2/P3 và góc nhìn rõ.
   - 3 track `Mandalay_1`.
   - 3 track `Bago_urban`.
   - 2 track `NyaungU_rural`.
4. Mỗi track lấy 2 frame cách nhau đủ xa, ưu tiên bbox group lớn và đầu passenger không che khuất. Tổng dự kiến 24 ảnh.
5. Không dùng `P0` làm pillion. Metadata chỉ dùng để chọn candidate; reviewer vẫn xác nhận ảnh.

Dựa trên pilot 18 ảnh có tổng 6,60 MiB, 24 ảnh tương tự ước khoảng 8,8 MiB. Nên dành 20 MiB cho ảnh và artifact review. Dữ liệu HTTP Range phục vụ central directory dự kiến nhỏ hơn nhiều so với archive, nhưng phải ghi lại byte thực tế. Công sức review dự kiến 2–4 giờ gồm gán nhãn và kiểm tra chéo.

### Đợt 2 — chỉ khi đợt 1 đạt chất lượng

- Chọn thêm 20 track từ ít nhất 6 site, 1–2 frame/track.
- Ưu tiên cân bằng P1/P2/P3, góc quay, ánh sáng và kích thước đầu; không chỉ lấy từ `Mandalay_2` dù site này có nhiều candidate.
- Dự kiến 20–40 ảnh, khoảng 7,3–14,7 MiB theo kích thước trung bình pilot; dành 30 MiB.
- Chia dữ liệu theo track và site/camera group trước khi train. Không đưa cùng track hoặc chuỗi gần nhau sang nhiều split.

Không công bố số mẫu dùng được cho đến khi reviewer xem ảnh. Nếu đợt 1 không tạo được nhiều track `pillion_helmet` rõ, dừng HELMET thay vì tải thêm hàng chục GiB.

## E. FILES CHANGED

Tạo mới:

- `reports/helmet_pilot_confirmation/pillion_helmet_review.csv`
- `docs/helmet_pillion_confirmation_report.md`
- `tests/test_helmet_pillion_confirmation.py`

Không sửa raw image, metadata, CVAT ZIP, Roboflow v4, RideSafe, API `detect(frame)` hoặc code TV2/TV3/TV4.

## F. TEST RESULTS

Manifest được đối chiếu với export `20_26_41`, `helmet_pilot_selection.csv` và hình học YOLO. Unit test kiểm tra:

- SHA-256 và thống kê snapshot của export mới.
- Mapping và phân bố 80 bbox.
- Mỗi ảnh mục tiêu có đúng một bbox class 1.
- `bbox_xywh`, status, reviewer và motorcycle track khớp nguồn.
- Bbox nằm trong biên ảnh.

Kết quả:

- Test mới: **3 pass, 0 fail**.
- Toàn bộ test suite: **69 pass, 0 fail** (`python -m unittest discover -s tests`).

## G. NEXT COMMANDS

Chỉ cần xem manifest và chạy lại test cục bộ:

```powershell
Import-Csv -LiteralPath '.\reports\helmet_pilot_confirmation\pillion_helmet_review.csv' | Format-Table -AutoSize
python -m unittest discover -s tests
```

Chưa có lệnh tải ảnh mới cần chạy. Trước đợt 1 phải chọn archive từ central-directory inventory và được người dùng chấp thuận. Không chạy lệnh tải toàn archive.

## AI-assisted annotation

OpenCV HOG trước đó chỉ tạo proposal `person` và ROI đầu `UNKNOWN`. Không dùng chúng như nhãn 5 lớp. Workspace chưa có checkpoint head/helmet phù hợp với class và giấy phép đã xác minh.

Nếu thử checkpoint mới, phải ghi nguồn, class thực tế, version/checkpoint và giấy phép; chạy trên task clone; giữ prediction `PENDING`; không chuyển `person` thành rider/pillion và không tự xác nhận helmet status. Không fine-tune mô hình 5 lớp bằng vài ảnh pilot.

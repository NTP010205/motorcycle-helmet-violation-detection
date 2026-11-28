# HELMET Dataset — pilot selection và khả năng gán nhãn

Ngày lập: 19/10/2026. Phạm vi chỉ gồm `part_7.zip`, chọn candidate và chuẩn bị gán nhãn thủ công. Không tích hợp dataset chính, không normalization, không training. TV1 vẫn **FROZEN / NO-GO FOR TRAINING**.

## 1. Dữ liệu đầu vào và ánh xạ đã xác minh

Ba file metadata nhỏ được sao chép nguyên trạng từ bản tải OSF trước đó vào:

```text
data/raw/helmet_candidate/annotation.zip
data/raw/helmet_candidate/data_split.csv
data/raw/helmet_candidate/Readme.txt
```

Không tải lại các file này. `part_7.zip` hỗ trợ HTTP Range: yêu cầu thử một byte trả `206 Partial Content`. Central directory được đọc bằng 3 range request, tổng 271.467 byte, thay vì tải archive 1.092.842.740 byte.

Cấu trúc member thực tế:

```text
part_7/<clip_id>/<frame_id>.jpg
```

Trong đó frame 1–9 dùng zero padding hai chữ số (`01.jpg`–`09.jpg`), frame 10–99 dùng hai chữ số, frame 100 là `100.jpg`. Ví dụ đã tải và đối chiếu thật:

```text
clip_id: Yangon_II_15
frame_id: 40
image member: part_7/Yangon_II_15/40.jpg
annotation member: annotation/Yangon_II_15.csv
track_id: _613168m0n
```

Kết quả inventory:

| Chỉ số | Kết quả |
|---|---:|
| ZIP member | 2.829 |
| File JPG | 2.800 |
| Clip | 28 |
| Ảnh mỗi clip | 100 |
| Observation site | 1 (`Yangon_II`) |
| Annotation CSV khớp clip | 28/28 |
| Annotation frame có ảnh tương ứng | 100% |
| Motorcycle track trong 28 clip | 174 |
| Track có P1/P2/P3 đội mũ | 8 |

Ánh xạ được xác định từ central directory thật và CSV thật, không suy luận membership theo thứ tự filename.

## 2. Selection pilot

`part_7.zip` chỉ có 8 track phù hợp, nên không cố nâng lên 20–30. Mỗi track chỉ được tính một tình huống độc lập; 1–3 frame đại diện được chọn theo diện tích bbox motorcycle lớn, cách nhau tối thiểu 10 frame khi độ dài track cho phép.

| Clip | Track | Label tổ hợp | Pillion đội mũ | Driver | Frame chọn | Split gốc |
|---|---|---|---|---|---|---|
| Yangon_II_15 | `_613168m0n` | `DNoHelmetP1NoHelmetP2Helmet` | P2 | NoHelmet | 30, 40, 50 | training |
| Yangon_II_16 | `_pny1n9m46` | `DHelmetP1HelmetP2NoHelmet` | P1 | Helmet | 97 | training |
| Yangon_II_19 | `_stra5yx1v` | `DNoHelmetP1NoHelmetP2Helmet` | P2 | NoHelmet | 74, 84, 94 | validation |
| Yangon_II_23 | `_pjqy5qsgn` | `DHelmetP1Helmet` | P1 | Helmet | 97 | training |
| Yangon_II_25 | `_8r552ltn3` | `DHelmetP1Helmet` | P1 | Helmet | 1, 11, 21 | training |
| Yangon_II_27 | `_h1516e9mc` | `DHelmetP1Helmet` | P1 | Helmet | 35 | test |
| Yangon_II_29 | `_z14lnc692` | `DHelmetP1Helmet` | P1 | Helmet | 1, 11, 21 | test |
| Yangon_II_33 | `_h91nws9p1` | `DNoHelmetP1Helmet` | P1 | NoHelmet | 61, 71, 97 | test |

Phân bố: 6 track có `P1Helmet`, 2 track có `P2Helmet`, 0 track có `P3Helmet`; driver gồm 5 Helmet và 3 NoHelmet. Tất cả thuộc một site nên pilot này không đo được tính đa dạng nguồn quay.

File truy xuất:

- `reports/helmet_part7_inventory.json`: central-directory inventory.
- `reports/helmet_pilot_selection.csv`: một hàng trên mỗi motorcycle track.
- `reports/helmet_pilot_annotation_tasks.csv`: một hàng trên mỗi ảnh cần duyệt.
- `reports/helmet_pilot_review/index.html`: ảnh và metadata đặt cạnh nhau.

## 3. Tải chọn lọc và dung lượng

Công cụ đã lấy riêng 18 member bằng HTTP Range, không tải toàn archive:

```text
reports/helmet_pilot_images/<clip_id>/<frame>.jpg
```

Tất cả 18 ảnh đọc được ở 1920×1080, tổng dung lượng lưu **6.917.525 byte, khoảng 6,60 MiB**. Bản đóng gói để tải vào CVAT:

```text
reports/helmet_pilot_cvat_images.zip
```

Nếu tải toàn bộ `part_7.zip`:

- Download: 1.092.842.740 byte, khoảng 1,018 GiB.
- Tổng member giải nén: 1.110.163.997 byte, khoảng 1,034 GiB.
- Giữ cả ZIP và ảnh giải nén cần khoảng 2,06 GiB; nên dành tối thiểu 3 GiB trống để có biên an toàn.

Vì đã lấy riêng ảnh thành công, chưa có lý do tải toàn archive cho pilot 8 track.

## 4. Workflow CVAT

1. Tạo project/task mới, không liên kết dataset chính.
2. Khai báo đúng 5 label theo `configs/helmet_pilot_classes.yaml`:
   - `motorcycle`
   - `pillion_helmet`
   - `pillion_no_helmet`
   - `rider_helmet`
   - `rider_no_helmet`
3. Upload `reports/helmet_pilot_cvat_images.zip` gồm 18 ảnh. Tên ảnh dạng `<clip_id>__f<frame>.jpg` để tránh trùng.
4. Dùng `helmet_pilot_annotation_tasks.csv` để đối chiếu clip, frame, track, label tổ hợp và bbox motorcycle nguồn.
5. Xem các frame của cùng track cạnh nhau trước khi quyết định role hoặc helmet status.
6. Bbox `motorcycle` nguồn chỉ là tham chiếu. Chọn `ACCEPT`, `REDRAW` hoặc `REJECT` sau khi kiểm tra quy ước hình học; không import mù bbox toàn nhóm.
7. Với bốn lớp người, vẽ bbox vùng đầu chặt và nhất quán với Roboflow v4:
   - Helmet: bao vùng đầu và toàn bộ mũ nhìn thấy, không kéo xuống thân người.
   - No helmet: bao vùng đầu/tóc nhìn thấy, không coi khăn, mũ thời trang hoặc bóng đổ là helmet.
   - Nếu đầu quá nhỏ, che khuất hoặc không gán chắc cho đúng người: không vẽ bbox; ghi `NEEDS_REVIEW`.
8. Chỉ gán `rider_*` khi đủ bằng chứng người đó điều khiển xe. Cho phép nhiều `pillion_*`; không chuyển `P0` thành pillion.
9. Mỗi annotator ghi tên và thời gian; reviewer kiểm tra độc lập trước khi dùng `CONFIRMED`.
10. Export YOLO từ CVAT chỉ là artifact pilot. Chưa nhập vào train/validation/test chính.

Manifest kiểm tra có schema tại `reports/helmet_pilot_annotation_manifest_template.csv`. Mỗi object sau khi vẽ cần một hàng, gồm nguồn ảnh, clip/frame/track, label metadata, bbox motorcycle nguồn, role, helmet status, class ID/name, bbox pixel, kích thước ảnh, annotator, reviewer, quyết định và notes.

## 5. Đánh giá công sức cần ghi thủ công

Chưa có số liệu thực nghiệm vì chưa ai gán bbox. Trong phiên CVAT, cần ghi:

- tổng ảnh bắt đầu/kết thúc và tổng phút thực tế;
- số ảnh nhìn rõ đầu pillion;
- số track có label tổ hợp khớp ảnh;
- số bbox motorcycle ACCEPT/REDRAW/REJECT;
- số bbox đầu mới theo từng lớp;
- số ảnh/track bị loại vì che khuất hoặc không xác định role;
- số track độc lập dùng được, không phải số frame;
- lỗi trùng cùng track/clip và nguồn quay.

Thời gian trung bình chỉ được tính sau khi có thời gian thật. Không dùng augmentation để bù validation/test và không chia frame cùng track qua nhiều split.

## 6. GO/NO-GO

- **GO** cho pilot gán nhãn thủ công trên 8 track/18 ảnh đã lấy chọn lọc.
- **NO-GO cho tải toàn `part_7.zip` ở thời điểm hiện tại**: archive chỉ có 8 track pillion đội mũ và một site, trong khi lấy riêng member đã hoạt động.
- Để đạt 20–30 track và đa dạng site, sau khi hoàn thành pilot này mới xem xét đọc central directory của một archive khác. Không chọn archive theo số thứ tự; phải tiếp tục kiểm tra membership thật trước khi tải ảnh.
- Chỉ đề xuất tích hợp khi reviewer xác nhận đủ track có bbox đầu rõ, nhãn metadata đáng tin cậy và công sức gán nhãn chấp nhận được.

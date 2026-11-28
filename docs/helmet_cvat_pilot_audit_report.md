# Báo cáo kiểm tra annotation pilot CVAT — Task 2679773

## Kết luận ngắn

Pilot vẫn ở trạng thái `FROZEN / NO-GO FOR TRAINING`.

Export CVAT có mapping class đúng theo cấu hình 5 lớp nhưng chưa đủ điều kiện đưa vào training. Archive chứa **6 file label**, không phải 5 như mô tả ban đầu. Cả 6 ảnh có label và 12 ảnh chưa có label đều giữ `REVIEW_REQUIRED`; không ảnh nào được tự đặt `CONFIRMED`, và 12 ảnh không label không được coi là negative samples.

Không có lỗi hình học YOLO hoặc bbox trùng được phát hiện bằng kiểm tra tự động. Vấn đề còn chặn là chất lượng ngữ nghĩa, quy ước bbox `motorcycle`, phạm vi hoàn tất của từng ảnh và việc class `pillion_helmet` đang có 0 bbox.

## Nguồn và cấu trúc archive

- CVAT task: `2679773`.
- Archive annotation được phát hiện duy nhất trong `data/raw/helmet_cvat_pilot/`.
- Archive có 8 member: `data.yaml`, `train.txt` và 6 file trong `labels/train/`.
- `train.txt` liệt kê đủ 18 tên ảnh nguồn.
- ZIP ảnh nguồn có đủ 18 ảnh; không có label mồ côi, ảnh được liệt kê nhưng thiếu trong ZIP, hoặc ảnh nguồn bị thiếu khỏi `train.txt`.
- Công cụ chỉ đọc archive. Dữ liệu raw không bị giải nén, sửa hoặc ghi đè.

## Class mapping

| ID | Class trong `data.yaml` | Class mong muốn | Bbox | Kết quả |
|---:|---|---|---:|---|
| 0 | motorcycle | motorcycle | 24 | Khớp |
| 1 | pillion_helmet | pillion_helmet | 0 | Khớp mapping, không có mẫu |
| 2 | pillion_no_helmet | pillion_no_helmet | 21 | Khớp |
| 3 | rider_helmet | rider_helmet | 15 | Khớp |
| 4 | rider_no_helmet | rider_no_helmet | 6 | Khớp |

`mapping_matches_expected=true` chỉ xác nhận ID và tên class trong `data.yaml`. Trạng thái này không xác nhận bbox đúng ngữ nghĩa và không cho phép remap/relabel tự động.

## Kết quả theo ảnh có annotation

| Ảnh | Tổng bbox | Phân bố class | Trạng thái |
|---|---:|---|---|
| Yangon_II_15__f030.jpg | 10 | motorcycle 3; pillion_no_helmet 4; rider_helmet 2; rider_no_helmet 1 | REVIEW_REQUIRED |
| Yangon_II_15__f040.jpg | 10 | motorcycle 3; pillion_no_helmet 4; rider_helmet 2; rider_no_helmet 1 | REVIEW_REQUIRED |
| Yangon_II_15__f050.jpg | 10 | motorcycle 3; pillion_no_helmet 4; rider_helmet 2; rider_no_helmet 1 | REVIEW_REQUIRED |
| Yangon_II_16__f097.jpg | 15 | motorcycle 8; pillion_no_helmet 2; rider_helmet 5 | REVIEW_REQUIRED |
| Yangon_II_19__f074.jpg | 9 | motorcycle 3; pillion_no_helmet 3; rider_helmet 2; rider_no_helmet 1 | REVIEW_REQUIRED |
| Yangon_II_19__f084.jpg | 12 | motorcycle 4; pillion_no_helmet 4; rider_helmet 2; rider_no_helmet 2 | REVIEW_REQUIRED |

Tổng cộng có 66 bbox. Tất cả tọa độ có 5 trường, class ID hợp lệ, giá trị hữu hạn, kích thước dương và nằm trong biên ảnh. Không có cặp bbox cùng class có IoU từ 0,98 và không có cặp bbox vùng đầu xung đột với IoU từ 0,70.

Kích thước bbox vùng đầu trải từ khoảng 12 đến 72 pixel chiều rộng và 18 đến 75 pixel chiều cao trên ảnh 1920 × 1080. Một số bbox ở ngưỡng quá nhỏ để xác minh helmet status đáng tin cậy.

## Nghi vấn ngữ nghĩa

### Pillion có vật đội đầu màu xanh nhưng được gán `pillion_no_helmet`

Có 5 annotation ở hai chuỗi độc lập cần xem lại:

- `Yangon_II_15`: frame 030 dòng 6, frame 040 dòng 4, frame 050 dòng 2.
- `Yangon_II_19`: frame 074 dòng 6, frame 084 dòng 6.

Các bbox này bao vật đội đầu màu xanh có vỏ cứng. Hình ảnh chưa đủ để phân biệt chắc chắn mũ bảo hiểm xe máy với mũ công trường/mũ thường. Metadata nguồn của cả hai track có `P2Helmet`, trong khi export CVAT gán class 2. Đây là bằng chứng cần review, không phải căn cứ để tự chuyển sang class 1. Năm bbox chỉ đại diện cho hai người/chuỗi độc lập, không phải năm mẫu độc lập.

### `rider_helmet` có loại mũ chưa rõ

Ba annotation của cùng một rider trong `Yangon_II_15` (frame 030 dòng 1, frame 040 dòng 9, frame 050 dòng 9) có vật đội đầu màu xám với hình dáng chưa rõ. Cần xác nhận đây là mũ bảo hiểm xe máy hay mũ thường. Ba frame không được tính thành ba trường hợp độc lập.

### Bằng chứng hình ảnh không đủ

- `Yangon_II_16__f097`: dòng 11, 12, 13.
- `Yangon_II_19__f084`: dòng 11, 12.

Các vùng đầu này quá nhỏ/tối để xác nhận class và vai trò. Giữ `REVIEW_REQUIRED`; không tự xóa hoặc relabel.

### Quy ước bbox `motorcycle`

Qua 6 ảnh, các bbox class 0 thường bao cả xe và người/nhóm người. Đây là quy ước group-level của nguồn HELMET, không phải bbox thân xe thuần túy. Cần chốt quy ước của detector TV1 trước khi sử dụng. Nếu class `motorcycle` của project yêu cầu bbox của xe, 24 bbox này phải được vẽ lại; không được tự suy bbox xe từ bbox nhóm.

### Khả năng thiếu annotation

Cả 6 ảnh là cảnh giao thông đông và còn các đối tượng nhỏ/xa/sát biên có thể thuộc 5 lớp nhưng chưa được gán. Chưa có bằng chứng task yêu cầu gán toàn ảnh hay chỉ các đối tượng ưu tiên, cũng chưa có quy tắc tối thiểu về kích thước, che khuất và cắt biên. Vì ảnh dùng cho detector sẽ coi vùng không gán là background, file label hiện diện không đủ để kết luận ảnh hoàn tất.

## Ảnh chưa có annotation

12 ảnh không có file label trong export:

- Yangon_II_19__f094.jpg
- Yangon_II_23__f097.jpg
- Yangon_II_25__f001.jpg, Yangon_II_25__f011.jpg, Yangon_II_25__f021.jpg
- Yangon_II_27__f035.jpg
- Yangon_II_29__f001.jpg, Yangon_II_29__f011.jpg, Yangon_II_29__f021.jpg
- Yangon_II_33__f061.jpg, Yangon_II_33__f071.jpg, Yangon_II_33__f097.jpg

Các ảnh này có trạng thái `REVIEW_REQUIRED / NOT_ANNOTATED`. Không được coi là negative samples.

## Ảnh đủ điều kiện cho bước tiếp theo

Sáu ảnh có label đủ điều kiện vào **manual semantic review**, chưa đủ điều kiện vào training. Trước khi duyệt, người dùng cần xác nhận ảnh nào trong 6 ảnh thực sự đã hoàn tất trên CVAT, đặc biệt xác định ảnh thứ sáu ngoài mô tả “đã gán 5 ảnh”.

Điều kiện tối thiểu để một ảnh chuyển khỏi `REVIEW_REQUIRED`:

1. Xác nhận phạm vi annotation là toàn ảnh và kiểm tra các đối tượng có thể bị bỏ sót.
2. Chốt mũ bảo hiểm hợp lệ, đặc biệt vật đội đầu màu xanh/xám.
3. Xác nhận driver/pillion bằng toàn cảnh và quan hệ với xe; không chỉ dựa vào trái/phải.
4. Chốt bbox class `motorcycle` là thân xe hay toàn nhóm.
5. Xử lý các bbox có bằng chứng hình ảnh không đủ bằng frame rõ hơn hoặc quyết định reviewer có audit log.

## Khả năng AI pre-labeling

Pilot không đủ để huấn luyện hoặc fine-tune một model mới: chỉ có 6 ảnh có label, 66 bbox, không có bbox class `pillion_helmet`, và còn nghi vấn policy/semantic.

AI pre-labeling chỉ nên dùng như công cụ đề xuất:

- Dùng detector có sẵn để đề xuất `motorcycle` hoặc vùng người, sau đó annotator chỉnh từng bbox.
- Không tự suy driver/pillion từ vị trí trong ảnh.
- Không tự suy vùng đầu hoặc helmet status từ bbox nhóm motorcycle.
- Metadata HELMET chỉ dùng để ưu tiên frame và đối chiếu; không thay thế xác minh hình ảnh.
- Mọi proposal phải qua reviewer, và ảnh chỉ được hoàn tất sau kiểm tra missing annotations.

Đối với 12 ảnh còn lại, hướng an toàn là hoàn thiện quy ước trên 2–3 ảnh rõ trước, review chéo, rồi mới bật model-assisted labeling. Không nên dùng 6 ảnh hiện tại để tạo pseudo-label cho toàn bộ dữ liệu.

## Trạng thái

- Raw CVAT ZIP và ZIP ảnh: không sửa.
- Roboflow v4 và RideSafe: không sửa.
- Không normalization, training hoặc evaluation.
- Không tự remap/relabel, không tự đặt `CONFIRMED`.
- TV1: `FROZEN / NO-GO FOR TRAINING`.


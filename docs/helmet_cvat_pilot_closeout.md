# Chốt annotation pilot HELMET Dataset

## Trạng thái hiện tại

TV1 giữ `FROZEN / NO-GO FOR TRAINING`.

- 18 ảnh pilot thuộc 8 track group độc lập.
- 6 ảnh có file label CVAT, tổng cộng 66 bbox.
- 12 ảnh chưa có file label; không ảnh nào được coi là negative sample.
- Không ảnh nào được xác nhận hoàn tất.
- Class `pillion_helmet` có 0 bbox.
- Cả 18 ảnh đều có metadata tổ hợp chứa ít nhất một `P1Helmet` hoặc `P2Helmet`.

## Đối chiếu metadata với CVAT

| Track group | Ảnh pilot | Metadata pillion helmet | Ảnh có label | Bbox pillion_helmet | Trạng thái |
|---|---:|---|---:|---:|---|
| Yangon_II_15 / `_613168m0n` | 3 | P2 | 3 | 0 | Mâu thuẫn cần review loại mũ xanh |
| Yangon_II_16 / `_pny1n9m46` | 1 | P1 | 1 | 0 | Chưa tìm được bbox P1Helmet đáng tin cậy |
| Yangon_II_19 / `_stra5yx1v` | 3 | P2 | 2 | 0 | Mâu thuẫn cần review loại mũ xanh; f094 chưa gán |
| Yangon_II_23 / `_pjqy5qsgn` | 1 | P1 | 0 | 0 | Chưa gán |
| Yangon_II_25 / `_8r552ltn3` | 3 | P1 | 0 | 0 | Chưa gán |
| Yangon_II_27 / `_h1516e9mc` | 1 | P1 | 0 | 0 | Chưa gán; đối tượng nhỏ |
| Yangon_II_29 / `_z14lnc692` | 3 | P1 | 0 | 0 | Chưa gán |
| Yangon_II_33 / `_h91nws9p1` | 3 | P1 | 0 | 0 | Chưa gán; f061 ưu tiên trước |

Metadata không chứng minh người cụ thể trong ảnh là pillion đội mũ. Nó chỉ cho biết track nguồn được công bố với trạng thái tổ hợp tương ứng. Không bbox nào được tạo hoặc đổi class từ metadata.

## Sáu ảnh cần xác nhận để đóng phần annotation đã làm

1. `Yangon_II_15__f030.jpg`
2. `Yangon_II_15__f040.jpg`
3. `Yangon_II_15__f050.jpg`
4. `Yangon_II_16__f097.jpg`
5. `Yangon_II_19__f074.jpg`
6. `Yangon_II_19__f084.jpg`

Với từng ảnh, người dùng cần xác nhận:

- Ảnh đã được review toàn bộ hay chỉ gán đối tượng ưu tiên.
- Có còn đối tượng thuộc 5 lớp bị bỏ sót hay không.
- Vật đội đầu xanh/xám là mũ bảo hiểm xe máy, mũ công trường/mũ thường hay không đủ bằng chứng.
- Vai trò driver/pillion có đủ bằng chứng từ toàn cảnh và chuỗi frame hay không.
- Bbox `motorcycle` phải bao thân xe hay toàn nhóm xe-người.
- Quyết định cuối: `ACCEPT`, `CORRECT`, `NEEDS_REVIEW` hoặc `REJECT_IMAGE`.

Không dùng `CONFIRMED` cho đến khi các mục trên được trả lời.

## Ưu tiên kiểm tra 12 ảnh chưa gán

Chỉ cần kiểm tra một frame đại diện trước cho mỗi group, không gán toàn bộ ngay:

1. `Yangon_II_19__f094.jpg`: ngữ cảnh bổ sung cho group P2Helmet đã có nghi vấn.
2. `Yangon_II_33__f061.jpg`: group mới, đối tượng nguồn lớn nhất trong ba frame.
3. `Yangon_II_23__f097.jpg`: group mới, một frame duy nhất.
4. `Yangon_II_25__f001.jpg`: frame nguồn lớn nhất của group.
5. `Yangon_II_29__f001.jpg`: frame đại diện; chỉ xem thêm f011/f021 nếu cần.
6. `Yangon_II_27__f035.jpg`: kiểm tra cuối vì đối tượng nguồn nhỏ và có thể không đủ bằng chứng.

Các frame f011/f021 hoặc f071/f097 còn lại chỉ dùng làm ngữ cảnh sau khi frame đại diện chưa đủ kết luận.

## Điều kiện quyết định khai thác HELMET Dataset

### Tiếp tục khai thác có kiểm soát

Chỉ đề xuất tiếp tục nếu manual review xác nhận được pillion đội mũ rõ ràng ở nhiều track group độc lập và có thể vẽ bbox vùng đầu nhất quán. Tối thiểu cần:

- Có bằng chứng trực quan rõ ở ít nhất 2 track group độc lập trong pilot.
- Phân biệt được mũ bảo hiểm xe máy với mũ công trường/mũ thường.
- Xác định được driver/pillion mà không chỉ dựa vào vị trí trái/phải.
- Chốt được quy ước bbox `motorcycle` phù hợp detector 5 lớp.
- Ước lượng công gán nhãn thủ công chấp nhận được sau khi review các group đại diện.

### Dừng khai thác cho detector 5 lớp

Đề xuất `NO-GO_FOR_5_CLASS_DETECTOR_SUPPLEMENT` nếu sau khi xem các group đại diện vẫn không có ít nhất 2 tình huống pillion đội mũ rõ, hoặc nếu phần lớn vùng đầu quá nhỏ/mơ hồ và bbox motorcycle phải vẽ lại toàn bộ.

Hiện tại khuyến nghị chỉ tiếp tục **manual visual review có giới hạn** theo danh sách ưu tiên, chưa mở rộng annotation toàn dataset và chưa training.


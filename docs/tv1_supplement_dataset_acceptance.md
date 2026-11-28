# Tiêu chí tiếp nhận dataset bổ sung cho TV1

Trạng thái áp dụng: Roboflow Helmet v4 đã được đóng băng ở mức `NO-GO`; chỉ mở lại tích hợp khi có nguồn dữ liệu mới và bằng chứng provenance/nhãn tương ứng.

## 1. Ưu tiên `pillion_helmet`

- Phải có người ngồi sau đội **mũ bảo hiểm thật**; tóc, khăn, nón vải và đầu trần không được gán là helmet.
- Phải phân biệt rõ rider và pillion trong ảnh nhiều người.
- Bbox của bốn class người phải bao vùng đầu theo quy ước hiện tại; không trộn bbox toàn thân với bbox vùng đầu.
- Cần cảnh đa dạng: góc sau/nghiêng, che khuất, hai hoặc ba người, ngày/đêm, thời tiết, camera và mật độ giao thông khác nhau.
- Mục tiêu thực dụng trước khi dựa vào metric per-class: hàng trăm ảnh train hợp lệ và khoảng 100 ảnh độc lập cho mỗi val/test của `pillion_helmet`. Đây là ngưỡng thu thập khuyến nghị, không phải bảo đảm thống kê.

## 2. Độ tin cậy nhãn

- Có guideline bằng ảnh cho helmet/tóc/khăn/đầu trần và rider/pillion.
- Annotation lớp hiếm phải được người thứ hai kiểm tra; bất đồng được adjudicate và lưu audit log.
- Mỗi bbox phải truy vết được tới filename, annotation line, người/phiên bản gán nhãn và quyết định sửa.
- Chạy kiểm tra hình học: tọa độ hữu hạn, diện tích dương, clip có log nếu vượt biên; không xóa bbox nhỏ chỉ vì diện tích dưới 1%.
- Lấy mẫu QA ngẫu nhiên phân tầng theo class, split, nguồn và điều kiện khó; không chỉ chọn ảnh đẹp.

## 3. Nguồn gốc và quyền sử dụng

- Có URL/đơn vị cung cấp, phiên bản, ngày lấy, license và quyền sử dụng cho nghiên cứu/demo.
- Lưu checksum hoặc fingerprint của metadata/dataset nhận vào.
- Không nhận nguồn thiếu license, provenance mơ hồ hoặc không cho phép tạo artifact dẫn xuất cần thiết.
- Ghi rõ ảnh nào là dữ liệu mới, ảnh nào đến từ Roboflow v4; không trộn mất dấu nguồn.

## 4. Tính độc lập train/val/test

- Chia theo video/chuỗi sự kiện/camera/nguồn trước, rồi mới chia split; các frame gần nhau phải ở cùng một split.
- Kiểm tra trùng filename, source key, exact hash và near-duplicate giữa các split.
- Val/test phải là ảnh thật độc lập; không copy, oversample hay augmentation từ train.
- Bảo đảm mọi class cần đánh giá có support thật trong cả val và test; luôn báo support count cùng metric.

## 5. Gate tích hợp

Nguồn bổ sung chỉ được nhập pipeline khi đồng thời đạt:

1. License/provenance đầy đủ.
2. Class và quy ước bbox tương thích hoặc có mapping được duyệt bằng ảnh.
3. `pillion_helmet` có support train/val/test độc lập, không phải dữ liệu sinh.
4. QA nhãn lớp hiếm và kiểm tra leakage pass.
5. Audit tạo ra manifest máy đọc được; raw nguồn mới vẫn bất biến.

Sau khi đạt gate mới mở checkpoint TV1, hợp nhất vào processed copy, validate và xin phê duyệt mapping. Không training/evaluation trước các bước này.

# Roboflow Helmet v4 — semantic audit, clipping và quyết định GO/NO-GO

Ngày review: 18/10/2026. Dataset raw chỉ được đọc. `mapping_verified` vẫn là `false`; chưa normalize, train hoặc evaluate.

## 1. Phạm vi và kết quả semantic review

| Raw ID | Phạm vi đã xem | Giữ nguyên đã xác minh | Relabel đã duyệt | Đề xuất xóa | `NEEDS_REVIEW` |
|---:|---:|---:|---:|---:|---:|
| 1 | 4/4 | 1 | 3 | 0 | 0 |
| 3 | 29/29 | 18 | 4 | 0 | 7 |
| 6 | 15/15 | 10 | 3 | 2 | 0 |
| 8 | 29/2.139 | 25 | 1 | 2 | 1 |
| **Tổng phần đã xem** | **77 bbox** | **54** | **11** | **4** | **8** |

ID 1, 3 và 6 đã được xem toàn bộ. ID 8 chỉ là mẫu có chủ đích gồm ca đa dạng/khó và bbox vượt biên, nên tỷ lệ 25/29 không được suy rộng thành độ chính xác của toàn bộ 2.139 annotation ID 8.

Correction manifest máy đọc được nằm tại `configs/roboflow_v4_corrections_review.yaml`. Mỗi mục có image filename, label filename, số dòng, nguyên văn annotation cũ, class cũ/mới, lý do, action và trạng thái duyệt.

### Kết luận theo cặp

- **0/5 — `motorcycle`:** 15 + 15 ảnh mẫu đều là bbox lớn bao quanh xe và người trên xe. Không thấy phản ví dụ trong mẫu; chưa đủ để tự duyệt mapping toàn bộ.
- **1/6 — `pillion_helmet`:** đã xem toàn bộ 19 annotation. Chỉ **11 bbox hợp lệ**; 6 bbox được relabel vì là tóc/khăn/đầu trần hoặc nhầm vai trò, 2 bbox nằm trên đèn/yên xe được đề xuất xóa. Cặp này không thể dùng nguyên trạng.
- **2/7 — `pillion_no_helmet`:** 15 + 15 ảnh mẫu đều dùng bbox vùng đầu người ngồi sau, không phải toàn thân. Có ca tóc/khăn và che khuất nhưng chưa thấy mâu thuẫn rõ trong mẫu.
- **3/8 — `rider_helmet`:** bbox có ý định bao vùng đầu/mũ, không phải toàn thân. ID 3 đã review hết: 18 giữ nguyên, 4 đổi sang `rider_no_helmet`, 7 chưa đủ ngữ cảnh do crop/role. ID 8 mới review 29 mẫu: phát hiện tóc/đầu trần, top-box và balô bị gán thành helmet.
- **4/9 — `rider_no_helmet`:** 15 + 15 ảnh mẫu đều dùng bbox vùng đầu người lái. Không thấy phản ví dụ rõ trong mẫu; chưa đủ để tự duyệt mapping toàn bộ.

Các class đầu người (`pillion_*`, `rider_*`) dùng bbox **vùng đầu**, trong khi `motorcycle` dùng bbox **toàn xe kèm người**. Đây là hai quy ước hình học khác nhau nhưng không mâu thuẫn nếu model cuối có đúng năm class đã mô tả.

## 2. Annotation cần hành động

- **11 relabel đủ bằng chứng, đã được phép cho processed:** ID 1→7 (3), ID 6→9 (1), ID 6→8 (1), ID 6→7 (1), ID 3→9 (4), ID 8→9 (1).
- **4 đề xuất xóa, chưa áp dụng:** hai ID 6 trên đèn/yên xe; hai ID 8 trên top-box/balô. Giữ trạng thái `NEEDS_USER_APPROVAL` vì không có class thay thế hợp lệ.
- **8 ca chưa xác định:** bảy ID 3 bị crop mạnh hoặc thiếu ngữ cảnh rider/pillion và một ID 8 có mũ thật nhưng vai trò chưa chắc. Giữ `NEEDS_REVIEW`.

Adapter chỉ áp dụng entry có `APPROVED_FOR_PROCESSED`, kiểm tra đúng file/dòng/nguyên văn raw row, ghi `annotation_correction_audit.json`, và không sửa raw. Chỉ cần còn `NEEDS_REVIEW` hoặc `NEEDS_USER_APPROVAL`, normalize sẽ dừng.

## 3. Kết quả clipping 11 bbox

Quy trình: YOLO `(xc,yc,w,h)` → hai góc → clip vào `[0,1]` → đổi lại YOLO. Nếu diện tích bằng 0 thì drop và ghi log.

- 11/11 bbox còn diện tích dương; **0 drop**.
- Mất diện tích lớn nhất **0,009479%**; **0** ca vượt ngưỡng review 5%.
- 10/11 đúng cả hình học lẫn ngữ nghĩa.
- Bbox ID 8 tại `NVR154_CH2_40741_...e2c33a.txt`, dòng 3 đúng hình học sau clip nhưng sai class: ảnh rõ là đầu trần người lái. Đã duyệt correction chính xác **8→9 trong processed trước khi clip**.
- Không bbox nhỏ hợp lệ nào bị xóa chỉ vì diện tích dưới 1% ảnh.

Ảnh trước/sau và tọa độ/diện tích nằm tại `reports/roboflow_v4_bbox_review/index.html` và `bbox_clipping_audit.json` trong cùng thư mục.

## 4. Phân bố class

### Dự kiến từ raw nếu mapping 10→5 được duyệt (chưa correction)

| Class cuối | Train | Val | Test | Tổng |
|---|---:|---:|---:|---:|
| `motorcycle` | 9.862 | 301 | 101 | 10.264 |
| `pillion_helmet` | 18 | 1 | 0 | 19 |
| `pillion_no_helmet` | 3.674 | 268 | 89 | 4.031 |
| `rider_helmet` | 2.160 | 5 | 3 | 2.168 |
| `rider_no_helmet` | 7.616 | 298 | 100 | 8.014 |

### Sau 11 relabel đã duyệt, nhưng chưa xóa 4 bbox và chưa giải quyết 8 ca khó

| Class cuối | Train | Val | Test | Tổng | Có thể gọi là “hợp lệ” chưa? |
|---|---:|---:|---:|---:|---|
| `motorcycle` | 9.862 | 301 | 101 | 10.264 | Chỉ audit mẫu |
| `pillion_helmet` | 13 | **0** | **0** | 13 | Không; còn 2 bbox sai đang chờ xóa |
| `pillion_no_helmet` | 3.677 | 269 | 89 | 4.035 | Chỉ audit mẫu cho ID 2/7 |
| `rider_helmet` | 2.156 | 5 | 3 | 2.164 | Không; còn 2 bbox sai và ca chưa rõ |
| `rider_no_helmet` | 7.622 | 298 | 100 | 8.020 | Chỉ audit mẫu cho ID 4/9 |

Nếu duyệt xóa bốn false-positive rõ ràng, `pillion_helmet` còn đúng **11 bbox hợp lệ, tất cả ở train**; `rider_helmet` giảm thêm 2. Với các class lớn, chưa thể công bố “số annotation hợp lệ toàn bộ” vì chưa review mọi bbox. Con số trên là phân bố vận hành sau correction đã duyệt, không phải chứng nhận chất lượng toàn dataset.

## 5. Độ tin cậy của validation/test

- `pillion_helmet`: sau review có **0 val, 0 test**; hoàn toàn không thể đo generalization hay AP/recall cho class này.
- `rider_helmet`: chỉ 5 val và 3 test trước khi giải quyết các ca khó; metric sẽ có phương sai rất lớn.
- Các class còn lại có support tốt hơn, nhưng cần giữ split theo nguồn/camera/chuỗi thời gian để tránh các frame gần nhau làm metric lạc quan.
- Không được dùng augmentation/copy từ train để lấp val/test; augmentation chỉ phù hợp với train sau khi dữ liệu thật và nhãn đã sạch.

## 6. GO/NO-GO

**NO-GO cho huấn luyện YOLOv8m chính thức và đánh giá đề tài trên dataset hiện tại.** Lý do quyết định là `pillion_helmet` chỉ còn 11 bbox train, không có val/test; mapping chưa được phê duyệt; còn 12 annotation cần quyết định; và ID 8 chưa được audit đại diện đủ để ước lượng tỷ lệ lỗi toàn class.

**Conditional GO để tiếp tục dùng dataset làm nguồn nền**, không cần sửa thủ công hàng nghìn annotation, nếu:

1. Duyệt/giải quyết 4 đề xuất xóa và 8 `NEEDS_REVIEW` trong manifest.
2. Bổ sung dữ liệu thật, có giấy phép và nhãn hai người kiểm tra cho `pillion_helmet`; phải có support độc lập ở train/val/test. Mục tiêu thực dụng trước khi dựa vào metric per-class là khoảng 100 ảnh độc lập ở mỗi val và test, nhiều hơn sẽ ổn định hơn.
3. Audit ngẫu nhiên phân tầng thêm ID 8 (và spot-check ID 0/2/4/5/7/9) theo split/camera/thời điểm; nếu tỷ lệ lỗi vượt ngưỡng đã thống nhất thì mới mở rộng làm sạch, không mặc định sửa hàng nghìn bbox.
4. Duyệt mapping 10→5 bằng quyết định riêng; chỉ khi đó đổi `mapping_verified: true`.
5. Normalize sang processed với correction + clipping audit, rồi chạy validator dữ liệu. Chỉ sau đó mới bắt đầu train YOLOv8m.

Không cần chuyển dataset ngay nếu có thể bổ sung đủ dữ liệu thật cho class hiếm và audit mẫu ID 8 đạt yêu cầu. Nếu không thể thu thập/label `pillion_helmet` cho val/test, nên **chuyển sang dataset khác hoặc kết hợp một nguồn có giấy phép**, thay vì huấn luyện rồi báo metric năm class không được kiểm chứng.

## 7. Bằng chứng còn thiếu trước khi kết luận chất lượng toàn bộ

- Quyết định của người dùng cho 4 `PROPOSED_DELETE` và 8 `NEEDS_REVIEW`.
- Audit đại diện có thiết kế cho 2.110 bbox ID 8 chưa xem.
- Dữ liệu thật `pillion_helmet` cho validation/test và provenance/license của phần bổ sung.
- Phê duyệt mapping many-to-one; file hiện vẫn giữ `mapping_verified: false`.

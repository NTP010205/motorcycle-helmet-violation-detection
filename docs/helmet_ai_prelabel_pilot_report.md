# Báo cáo pilot AI-assisted annotation — TV1

Ngày kiểm tra: 2026-10-19  
Phạm vi: 18 ảnh HELMET pilot, CVAT Task 2679773  
Trạng thái project: `FROZEN / NO-GO FOR TRAINING`

## Kết luận ngắn

- Export CVAT mới `2026_10_18_20_08_30` hợp lệ và được chọn làm mốc làm việc. Export này giữ nguyên 66 bbox cũ, bổ sung 8 bbox trên 2 ảnh, không xóa bbox và không đổi class.
- Mapping vẫn đúng 5 lớp TV1. Tuy nhiên `pillion_helmet` vẫn có **0 bbox**.
- Không có checkpoint YOLO/COCO hoặc head/helmet cục bộ phù hợp. Không tải thêm model.
- OpenCV HOG cục bộ tạo 64 proposal `person` và 64 ROI đầu suy ra hình học. Tất cả đều là `PENDING`; không proposal nào được chuyển thành class TV1.
- Kết luận pilot AI: `LIMITED_GO_FOR_VISUAL_HINTS_ONLY`, đồng thời `NO-GO_FOR_DIRECT_CVAT_IMPORT`.
- Không tạo ZIP nhập CVAT vì proposal `person`/ROI `UNKNOWN` không tương thích schema 5 lớp và có cả bỏ sót lẫn false positive.

## A. So sánh hai export CVAT

| Thuộc tính | Export cũ | Export mới |
|---|---:|---:|
| Timestamp | `2026_10_18_19_26_05` | `2026_10_18_20_08_30` |
| SHA-256 | `d93b140c...3738ab0` | `5142b870...9ed608` |
| Ảnh trong `train.txt` | 18 | 18 |
| Ảnh có label | 6 | 8 |
| Tổng bbox | 66 | 74 |
| Mapping đúng schema TV1 | Có | Có |

Thay đổi thực tế:

- `Yangon_II_23__f097.jpg`: thêm file label với 5 bbox.
- `Yangon_II_33__f061.jpg`: thêm file label với 3 bbox.
- `Yangon_II_16__f097.jpg`, `Yangon_II_19__f074.jpg`, `Yangon_II_19__f084.jpg`: chỉ thay đổi thứ tự dòng; tập bbox không đổi.
- Bbox thêm: 8; bbox xóa: 0; bbox đổi class: 0.

Mapping của export mới:

| ID | Class | Số bbox |
|---:|---|---:|
| 0 | motorcycle | 27 |
| 1 | pillion_helmet | 0 |
| 2 | pillion_no_helmet | 23 |
| 3 | rider_helmet | 16 |
| 4 | rider_no_helmet | 8 |
| | **Tổng** | **74** |

Hai ảnh mới có label vẫn là `REVIEW_REQUIRED`; việc xuất label từ CVAT không được xem là bằng chứng ảnh đã hoàn tất review.

## B. Model và môi trường khả dụng

| Thành phần | Trạng thái | Ghi chú |
|---|---|---|
| YOLO/COCO detector | `MODEL_NOT_AVAILABLE` | Không có checkpoint cục bộ; không có Ultralytics, PyTorch hoặc ONNX Runtime. |
| Head/helmet detector | `MODEL_NOT_AVAILABLE` | Không có checkpoint cục bộ với class và giấy phép kiểm chứng được. |
| OpenCV HOG person | Đã dùng | OpenCV 4.13.0, CPU, detector dựng sẵn, package Apache-2.0. |

HOG chỉ là detector người đứng tổng quát. Điểm HOG/SVM không phải xác suất đã hiệu chỉnh. Nó không nhận diện motorcycle, helmet/no-helmet hay driver/pillion.

## C. Kết quả pilot AI

- 64 proposal `person` trên đủ 18 ảnh.
- 64 ROI vùng đầu, lấy theo 30% phía trên bbox người, chỉ để hướng dẫn kiểm tra.
- 2/64 proposal có IoU từ 0,30 với bbox thủ công; cả hai chồng lên class `motorcycle`, cho thấy không thể dùng overlap để tự gán class người.
- 0 prediction thuộc trực tiếp 5 class TV1.
- 100% proposal và ROI ở trạng thái `PENDING`.
- Quan sát preview cho thấy HOG bắt được một số người đứng, nhưng bỏ sót nhiều người đang ngồi trên xe và có false positive ở bảng quảng cáo, xe hoặc vùng che khuất.
- Không tính precision, recall hay mAP vì chưa có ground truth đã được người dùng xác nhận hoàn chỉnh cho cả 18 ảnh.

Do đó, proposal chỉ có thể dùng như gợi ý thị giác. Không được remap `person` thành `rider_*`/`pillion_*`, và không được dùng ROI đầu như bbox helmet/no-helmet.

## D. File đã tạo

- `reports/helmet_ai_prelabel_pilot/index.html`: review bốn cột original/manual/AI/comparison.
- `reports/helmet_ai_prelabel_pilot/ai_person_suggestions.csv`: 64 proposal người, có confidence, `bbox_xyxy`, model/version/checkpoint, overlap và lý do.
- `reports/helmet_ai_prelabel_pilot/head_roi_suggestions.csv`: 64 ROI đầu `UNKNOWN`.
- `reports/helmet_ai_prelabel_pilot/cvat_version_comparison.csv`: so sánh theo ảnh.
- `reports/helmet_ai_prelabel_pilot/cvat_bbox_change_events.csv`: 8 bbox mới cần review.
- `reports/helmet_ai_prelabel_pilot/image_review_status.csv`: trạng thái đủ 18 ảnh.
- `reports/helmet_ai_prelabel_pilot/metadata_motorcycle_reference.csv`: bbox motorcycle từ metadata, chỉ là reference.
- `reports/helmet_ai_prelabel_pilot/model_availability.json`: model, version, checkpoint, license và giới hạn.
- `reports/helmet_ai_prelabel_pilot/summary.json`: số liệu máy đọc được và trạng thái an toàn.
- `reports/helmet_ai_prelabel_pilot/cvat_import_notes.md`: lý do không tạo gói import.

Raw ZIP, hai export CVAT và label thủ công không bị sửa; hash trước/sau khớp.

## E. Việc người duyệt cần làm

Ưu tiên 1 — xác minh 8 bbox vừa thêm:

1. `Yangon_II_23__f097.jpg` — 5 bbox.
2. `Yangon_II_33__f061.jpg` — 3 bbox.

Ưu tiên 2 — hoàn tất thủ công 10 ảnh chưa có label, không xem chúng là negative sample:

1. `Yangon_II_19__f094.jpg`
2. `Yangon_II_25__f001.jpg`
3. `Yangon_II_25__f011.jpg`
4. `Yangon_II_25__f021.jpg`
5. `Yangon_II_27__f035.jpg`
6. `Yangon_II_29__f001.jpg`
7. `Yangon_II_29__f011.jpg`
8. `Yangon_II_29__f021.jpg`
9. `Yangon_II_33__f071.jpg`
10. `Yangon_II_33__f097.jpg`

Khi xem HTML:

1. Dùng cột `Original` để quyết định bằng chứng thật.
2. Dùng `Manual` để kiểm tra bbox/class hiện có.
3. Xem `AI` như gợi ý vị trí người; bỏ proposal sai hoặc bỏ sót.
4. Dùng `Comparison` để phát hiện chồng lấn, nhưng tự xác định rider/pillion và helmet/no-helmet.
5. Chỉ đánh dấu hoàn tất sau khi kiểm tra cả motorcycle group, tất cả rider/pillion và vùng đầu trong ảnh.

## F. Bước tiếp theo ngắn nhất

Không nhập 64 proposal HOG vào Task 2679773. Cách ngắn và an toàn nhất là dùng HTML làm reference rồi hoàn tất thủ công 10 ảnh còn lại trong CVAT, ưu tiên tìm và gán đúng `pillion_helmet`. Sau đó xuất một phiên bản mới và audit chênh lệch một lần cuối.

Nếu muốn thử pre-label tốt hơn trước khi gán tiếp, cần cung cấp một checkpoint cục bộ đã xác minh class, giấy phép và nguồn gốc. Nên thử trên bản clone của Task 2679773; không ghi đè task gốc. Nếu checkpoint chỉ nhận diện `person`, nó vẫn không giải quyết được driver/pillion hoặc helmet status.

Điều kiện để quyết định tiếp tục khai thác HELMET Dataset:

- Có ít nhất một số ảnh `pillion_helmet` rõ ràng và bbox vùng đầu nhất quán sau review người dùng.
- Cả 18 ảnh có trạng thái hoàn tất minh bạch, không coi ảnh chưa gán là negative.
- Quy ước motorcycle group và vai trò rider/pillion áp dụng nhất quán.
- Chỉ sau đó mới cân nhắc mở rộng annotation. Trạng thái training hiện tại vẫn là `FROZEN / NO-GO`.

## Kiểm thử

Đã chạy `python -m unittest discover -s tests`: **66 tests pass**, không có lỗi.

# TV1 — V19 Updated QA & Colab Readiness

Ngày kiểm tra: 2026-10-19  
Quyết định: **GO cho EXPERIMENTAL TRAINING có loại trừ; NO-GO cho PRODUCTION TRAINING**

## 1. Export UPDATED

| Bản export | SHA-256 |
|---|---|
| V18 | `b5d450a5b4bf9396e590b9eec9d9858b57174a7986ddadcf8983d90aadf59eb0` |
| UPDATED | `ead7074d47cb2799f394e703e1108b216afa131ff918b6810dad79bd6a7bfe04` |

Hai ZIP khác nhau. Export UPDATED có 24 label, 100 bbox, class ID chỉ trong `0–4`, tọa độ normalized hợp lệ, kích thước bbox dương và không có dòng bbox trùng chính xác.

### Kiểm tra tám bbox Bago

Diff theo tọa độ bbox, không dựa vào thứ tự dòng, chỉ tìm thấy **4/8 thay đổi class**:

- `Bago_urban_45__f052.png`: một bbox `rider_helmet → rider_no_helmet`.
- `Bago_urban_45__f062.png`: một bbox `rider_helmet → rider_no_helmet`.
- `Bago_urban_59__f050.png`: một bbox `pillion_helmet → pillion_no_helmet`.
- `Bago_urban_59__f060.png`: một bbox `pillion_helmet → pillion_no_helmet`.

Bốn bbox còn lại vẫn mang class helmet: hai bbox `pillion_helmet` của track `Bago_urban_45` và hai bbox `rider_helmet` của track `Bago_urban_59`. Ngoài ra bbox motorcycle trong `Bago_urban_59__f050.png` thay đổi rất nhỏ ở tọa độ tâm Y, không phải thay đổi class.

Phân bố toàn export UPDATED:

| ID | Class | Bbox |
|---:|---|---:|
| 0 | motorcycle | 31 |
| 1 | pillion_helmet | 25 |
| 2 | pillion_no_helmet | 13 |
| 3 | rider_helmet | 25 |
| 4 | rider_no_helmet | 6 |
| **Tổng** |  | **100** |

## 2. Loại trừ blocker, không sửa ground truth

Loại toàn bộ 3 track, gồm 6 ảnh:

1. `Bago_urban/Bago_urban_45/_5ykaodtyx`: export chỉ thể hiện 2/4 sửa đổi dự kiến của track.
2. `Bago_urban/Bago_urban_59/_x65x71zik`: export chỉ thể hiện 2/4 sửa đổi dự kiến; đối tượng mép trái trong `f050` chưa có quyết định được ghi nhận.
3. `Mandalay_1/Mandalay_1_17/_c645fzvwc`: hai frame nhất quán về file khi gán P0 thành `pillion_no_helmet`, nhưng quy ước đưa P0 vào class pillion chưa được phê duyệt rõ ràng.

Không bbox nào bị sửa, xóa hoặc đổi class trong quá trình đóng gói. Dataset thử nghiệm chỉ sao chép nguyên trạng 18 image/label còn lại từ ảnh crop sạch và export UPDATED.

## 3. Dataset thử nghiệm

Dataset sau loại trừ có **18 ảnh, 9 track, 73 bbox**:

| ID | Class | Bbox |
|---:|---|---:|
| 0 | motorcycle | 23 |
| 1 | pillion_helmet | 20 |
| 2 | pillion_no_helmet | 7 |
| 3 | rider_helmet | 19 |
| 4 | rider_no_helmet | 4 |

Split không rò rỉ track:

| Split | Ảnh | Track | motorcycle | pillion_helmet | pillion_no_helmet | rider_helmet | rider_no_helmet |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 10 | 5 | 13 | 12 | 3 | 11 | 2 |
| val | 4 | 2 | 6 | 4 | 2 | 4 | 2 |
| test | 4 | 2 | 4 | 4 | 2 | 4 | **0** |

Train và validation có đủ năm lớp. Test chỉ có support cho class `0–3`; metric test của `rider_no_helmet` phải ghi **N/A**. Không chuyển track giữa các tập để tạo support giả.

## 4. Artifact Colab

- Dataset: `reports/helmet_smart_crop_experiment_v19/helmet_smart_crop_experimental_yolo_v19.zip`
  - SHA-256: `c4872686e73d8db9cbc7b0b7af59377dd5785f3e2ba3c314df719a42e4fb6aec`
- Notebook: `reports/helmet_smart_crop_experiment_v19/TV1_HELMET_YOLOv8m_Experimental_Colab.ipynb`
  - SHA-256: `db15475ed2aefc6f891de41cfea0584a682f6f890c3e3b73b935f2ddfdea2176`
- QA machine-readable: `reports/helmet_smart_crop_experiment_v19/qa_summary.json`
- Split/provenance: nằm trong ZIP tại `split_manifest.json`.

Kiểm tra artifact:

- 18/18 ảnh giải mã được; không có ảnh trùng byte.
- 18 image/label stem khớp nhau.
- 73 bbox hợp lệ, không duplicate path trong ZIP.
- Train/val/test lần lượt 5/2/2 track và giao ba tập bằng rỗng.
- Notebook JSON hợp lệ; tất cả code cell qua kiểm tra cú pháp sau khi loại dòng magic `!`.

## 5. Chạy Google Colab

1. Upload ZIP dataset vào `MyDrive/TV1/helmet_smart_crop_experimental_yolo_v19.zip`.
2. Mở notebook bằng Google Colab và chọn `Runtime → Change runtime type → T4 GPU`.
3. Chạy cell theo thứ tự. Notebook sẽ dừng nếu GPU, schema, bbox, image/label hoặc split không đúng manifest.
4. Fine-tune từ `yolov8m.pt`, `epochs=50`, `imgsz=960`, batch tự chọn theo GPU, checkpoint mỗi 5 epoch và early stopping patience 15.
5. Nếu runtime bị ngắt, đổi `RESUME=True`; notebook tiếp tục từ `last.pt` trên Google Drive.
6. Cell đánh giá chạy riêng `val` và `test`, in ground-truth support trước precision, recall, mAP50 và mAP50-95.
7. `best.pt` được sao chép thành `MyDrive/TV1/checkpoints/TV1_HELMET_V19_YOLOv8m_EXPERIMENTAL_best.pt`.

Lệnh train tương đương:

```bash
yolo detect train model=yolov8m.pt data=/content/tv1_helmet_v19/data_colab.yaml epochs=50 imgsz=960 batch=-1 device=0 workers=2 project=/content/drive/MyDrive/TV1/runs name=helmet_v19_yolov8m_experimental exist_ok=True save_period=5 patience=15 seed=42 deterministic=True
```

Ultralytics chính thức vẫn liệt kê `yolov8m.pt` hỗ trợ train/val; tài liệu train xác nhận `save_period` và `resume=True`, còn validation hỗ trợ `split=test`:

- https://docs.ultralytics.com/models/yolov8/
- https://docs.ultralytics.com/modes/train/
- https://docs.ultralytics.com/modes/val/
- https://docs.ultralytics.com/integrations/google-colab/

## 6. Cập nhật TV1 sau khi tải checkpoint

Không ghi đè model chính. Lưu checkpoint cục bộ, ví dụ `weights/det_v1_experimental.pt`, rồi trỏ cấu hình thử nghiệm bằng biến môi trường:

```powershell
$env:HELMET_DETECTOR_WEIGHTS = "weights\det_v1_experimental.pt"
```

`detect(frame)` không thay đổi. Chỉ mở gate production sau khi có thêm dữ liệu độc lập, semantic QA hoàn chỉnh và test có support đủ năm lớp.

## 7. Kiểm thử

- `python -m unittest discover -s tests`: **101 pass, 0 fail**.
- Generator: `src/data_prep/prepare_helmet_v19_experiment.py`.

Kết luận cuối: **GO_EXPERIMENTAL_ONLY / NO-GO_PRODUCTION**.

# Nguồn gốc Dữ liệu & Giấy phép (Provenance & License Audit)

## 1. Các nguồn bên ngoài có thông tin giấy phép rõ ràng (công khai theo liên kết nguồn)

| Nguồn | Tham chiếu chính thức | Giấy phép ghi nhận | Trạng thái sử dụng trong dự án |
|---|---|---|---|
| **HELMET Dataset (OSF)** | `https://osf.io/4pwj8/` (Lin et al., *IEEE Access*, 2020, DOI `10.1109/ACCESS.2020.3021357`) | **CC BY 4.0** | Đã khảo sát metadata/pilot 18 ảnh đại diện và trích crop hạn chế; **không** tái phân phối archive raw trong repo |
| **Roboflow Helmet v4** | `https://universe.roboflow.com/santhoshs-workspace-j1f08/helmet-wcj4j/dataset/4` | **CC BY 4.0** *(ghi trong export)* | Đã kiểm toán `10.253` ảnh / `24.496` bbox (`NO-GO` training chính thức do mâu thuẫn nhãn ở cặp class `1/6` và `3/8`) |
| **Wikimedia Commons (một số mẫu)** | Nguồn mở công cộng được nhắc trong hồ sơ tiền đề | **CC BY-SA 4.0** | Không phân phối lại ảnh thô trong repo GitHub V1 |

## 2. Nguồn dùng trong EXP4 Pilot C & Provisional Holdout (KHÔNG phân phối raw)

| Nhóm dữ liệu | Thành phần thực tế | Trạng thái provenance & quyền phân phối |
|---|---|---|
| **Pilot C TRAIN (`179` ảnh)** | `66` `V25:V25` (họ camera `HOLD_NVR154_CHANNEL_FAMILY`), `41` `M58`, `28` `TV4`, `12` `HOC`, `9` `B39`, `8` `BATCH30`, `7` `B115`, `6` `T30`, `2` `TV3:vn` | `independent_scene_certified=False`; chứa ảnh thu thập nội bộ nhóm chưa có giấy phép phát hành công khai → **giữ private, không đẩy lên GitHub** |
| **EXP4 DEV44 (`44` ảnh)** | `EVAL_001`..`EVAL_067` (`43` cụm nguồn) | Ảnh web tập phát triển chưa có chứng nhận nguồn/license công khai → **không đẩy ảnh/nhãn lên GitHub** |
| **Provisional Holdout (`149` ảnh QA_PASS)** | Gồm `BATCH_100` (`99` ảnh) & `BATCH_50` (`50` ảnh) | Kiểm toán intake ghi nhận: **`31` ảnh có dấu hiệu bản quyền/watermark thương mại hoặc logo media** (`istockphoto`, `CanStockPhoto`, `Alamy`, `Dreamstime`, `Shutterstock`, media logos) và **`119` ảnh** web/clip (`BikesHelmets`/CCTV/web) thiếu hồ sơ license gốc → **nghiêm cấm công khai ảnh/nhãn** |

## 3. Tóm tắt quy tắc công bố V1
- Chỉ đưa metadata kiểm kê (`datasets/*.md`, `datasets/*.csv`) và `data/splits.json` (placeholder) lên GitHub.
- Không đẩy bất kỳ ảnh mẫu `.jpg`/`.png`, tệp `.txt` nhãn YOLO, file `.xml` hay video `.mp4`/`.mkv` nào thuộc dữ liệu train/dev/test lên repository.

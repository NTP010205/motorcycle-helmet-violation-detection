# Giả thuyết Cải tiến Cho Nhánh V2 (Chưa Thực hiện Trong V1)

> **Trạng thái:** Tài liệu định hướng nghiên cứu sau khi chốt **EXP4 Pilot C** cho V1. **Tuyệt đối chưa train V2 trong lượt này** và chưa thay cấu trúc YOLOv8m Detection hay tự ý đặt `dropout=0.3` / thêm `BatchNorm`.

---

## 1. Nhóm giả thuyết về Dữ liệu & Nhãn (Ưu tiên cao nhất)

1. **H1 — Tăng mẫu thực địa cho 3 lớp yếu (`pillion_helmet`, `pillion_no_helmet`, `rider_no_helmet`) theo cụm scene độc lập:**
   - **Cơ sở số liệu V1:** Train Pilot C chỉ có `156` `pillion_helmet`, `96` `pillion_no_helmet`, `69` `rider_no_helmet` trên tổng `179` ảnh (nhiều ảnh thuộc cùng họ `NVR154`/`TV4`). Khi thử trên Provisional Slice A/B, `pillion_no_helmet` chỉ đạt Recall@0.25 `14.3%–14.5%` và `pillion_helmet` bị `45` FP nền ở Slice A.
   - **Thử nghiệm V2 đề xuất:** Thu bổ sung ảnh/clip có nhãn **Blind QA đầy đủ** nhắm vào xe có **2 người trở lên** và trường hợp **không đội mũ**, kiểm soát tối đa `1–2` frame/scene cho CCTV/clip để tránh thiên lệch lặp cảnh (như bài học từ 21 frame `SCENE_CCTV_OVERHEAD_BRIDGE_21`).
2. **H2 — Đồng bộ hóa tiêu chuẩn QA toàn bộ tập TRAIN gốc (`163` ảnh kế thừa từ Pilot A):**
   - **Cơ sở:** `163/179` ảnh train mang trạng thái `UNCHANGED_INHERITED_CANDIDATE_NOT_NEW_QA_PASS`; nhãn thiếu nhất quán ở ca nhỏ/sát biên/che khuất tạo nhiễu trực tiếp cho classification & IoU matching.
   - **Thử nghiệm V2 đề xuất:** Chạy Blind QA chuẩn hóa trên `163` ảnh cũ (kiểm tra đặc biệt các vùng đầu ngồi sau, xe sát biên ảnh và ca mũ lưỡi trai/nón vải).
3. **H3 — Tách rạch ròi `DEV_VAL` cố định và `INDEPENDENT_EXTERNAL_TEST` mới có provenance đầy đủ:**
   - **Cơ sở:** `DEV44` đã bị dùng lặp qua A/B/C/D (`selection bias`), còn Provisional `149` ảnh vẫn chưa có provenance gốc (`FINAL_TEST_PENDING`).
   - **Thử nghiệm V2 đề xuất:** Chỉ dùng nguồn video/camera thực địa mới có metadata quay rõ ràng + Blind QA mù làm **Independent External Test** chạy đúng 1 lần sau khi đóng băng V2.

---

## 2. Nhóm giả thuyết về Huấn luyện & Augmentation có kiểm soát

4. **H4 — Phục hồi có kiểm soát `mosaic` / `copy-paste` theo ràng buộc cặp xe–người và replay dữ liệu nền:**
   - **Cơ sở:** Pilot C tắt hoàn toàn `mosaic=0.0`, `mixup=0.0`, `copy_paste=0.0` nên không sinh thêm tổ hợp bối cảnh góc quay mới trên tập `179` ảnh nhỏ.
   - **Thử nghiệm V2 đề xuất:** Đánh giá có đối chứng (`A/B` cùng `DEV` cố định) việc bật `mosaic` tỷ lệ vừa phải ở giai đoạn đầu (và tắt bằng `close_mosaic` ở cuối run) kèm kiểm thử xem liệu bbox nhỏ bị ghép có làm tăng nhầm `rider/pillion` hay không.
5. **H5 — Kiểm thử phân tầng lấy mẫu (class-balanced sampling) hoặc tinh chỉnh trọng số hàm mất mát `cls` / Focal:**
   - **Cơ sở:** Lớp `rider_helmet` gấp `9.84×` `rider_no_helmet` và `val/cls_loss` là nhánh phân kỳ đầu tiên sau epoch 4.
   - **Thử nghiệm V2 đề xuất:** Thử image-weighted sampling / lặp mẫu có kiểm soát ở ảnh chứa `no_helmet` & `pillion` trước khi thay đổi kiến trúc mạng.
6. **H6 — Giảm phụ thuộc vào `head-only` khi phân biệt `rider` vs `pillion`:**
   - **Cơ sở:** Trong Provisional TEST Slice B (`123` ảnh), có tới **`24/62`** ca `pillion_no_helmet` bị gán nhầm thành `rider_no_helmet` và **`9/18`** ca `pillion_helmet` bị gán nhầm thành `rider_helmet` ngay ở raw detector (`44` lỗi vai trò tổng cộng). Điều này cho thấy hộp đầu đơn lẻ quá thiếu ngữ cảnh thân người–tay lái.
   - **Thử nghiệm V2 đề xuất:**
     - (a) Ở tầng post-processing `TV3` (vốn đang tách `H` và `B` bằng heuristic hình học): bổ sung kiểm tra hình học theo **vectơ chuyển động quang học / hướng di chuyển của tracklet xe `B`** kết hợp vị trí tương đối các đầu `H` trên cùng xe máy để suy luận `front (rider)` vs `rear (pillion)` thay vì để raw YOLO tự đoán độc lập.
     - (b) Ở tầng detector (nếu thu thêm dữ liệu V2): thử nghiệm phát hiện phân cấp `vehicle + person_whole_body + head_status` hoặc 2-stage (`detector xe+người` → `bộ phân loại head/role có ROI ngữ cảnh toàn xe`).

---

## 3. Ranh giới an toàn trước V2

- Mọi thí nghiệm V2 phải có manifest dữ liệu khóa SHA-256 trước khi train, không dùng lại bất kỳ ảnh nào thuộc tập TEST làm tập phát triển, và không chỉnh kiến trúc (như tự thêm `Dropout`/`BatchNorm` vào YOLOv8m Detection head) khi chưa có thí nghiệm đối chứng hợp lệ trên tập dữ liệu đủ lớn.

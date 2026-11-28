# Thông báo Giấy phép & Nghĩa vụ Pháp lý (License Notices)

> **Trạng thái đã chốt (`PUBLIC_READY`):** File [LICENSE](LICENSE) ở thư mục gốc (`GNU Affero General Public License v3.0`) là **nguyên văn chuẩn không chỉnh sửa điều khoản**, đã được chủ dự án phê duyệt áp dụng cho **phần mã nguồn do nhóm tác giả phát triển và các phần kết hợp chịu nghĩa vụ AGPL-3.0 từ `ultralytics`**. Tài liệu này cung cấp thông báo quyền tác giả và danh sách nghĩa vụ bên thứ ba; **không thay thế tư vấn pháp lý chính thức**.

---

## 0. Thông báo Quyền tác giả & Phạm vi áp dụng của file `LICENSE`

- **Thông báo quyền tác giả mã nguồn dự án:**  
  `Copyright (C) 2026 NTP010205 và nhóm tác giả đồ án Hệ thống Phát hiện Xe máy & Vi phạm Mũ bảo hiểm` (`https://github.com/NTP010205/motorcycle-helmet-violation-detection`).
- **Chỉ áp dụng `GNU AGPL-3.0` cho:** Mã nguồn phần mềm do nhóm phát triển trong repository này (`src/`, `experiments/`, `RUN_DEMO.ps1`, cấu hình/tài liệu kỹ thuật kèm theo) cùng phần mềm kết hợp chịu nghĩa vụ copyleft khi import `ultralytics`.
- **Không nhận quyền sở hữu mã nguồn bên thứ ba:** Nhóm tác giả giữ nguyên và **không nhận quyền sở hữu** đối với các thư viện, công cụ mã nguồn mở bên thứ ba được liệt kê tại Mục 2 (`ultralytics`, `lap`, `torch`, `torchvision`, `av`, `streamlit`, `opencv-python`, `numpy`, `pandas`, `pillow`, `PyYAML`, `polars`, `matplotlib`, `openpyxl`); các thành phần này thuộc bản quyền của tác giả gốc tương ứng.
- **TUYỆT ĐỐI KHÔNG áp dụng `LICENSE` cho:**
  1. Dữ liệu thô hoặc dẫn xuất chưa đủ quyền phân phối công khai (`TRAIN 179`, `DEV44`, `Provisional Holdout 149`).
  2. Ảnh/video của bên thứ ba (`31` ảnh có dấu hiệu stock/watermark trong lô Provisional hoặc nguồn web chưa xác minh).
  3. Các checkpoint `.pt` không phát hành trong Git hoặc chưa xác minh quyền phân phối.

---

## 1. Nghĩa vụ Giấy phép Ultralytics (**AGPL-3.0**)

Thành phần detector và tracker cốt lõi của dự án (`src/detector/*`, `experiments/v27_video_trial/*`, `experiments/v29_video_ab_demo/*`, `release/exp4_pilot_c_final/smoke_test/*`) import và xây dựng trực tiếp trên:
- **`ultralytics==8.4.182`** — **`AGPL-3.0`** (`GNU Affero General Public License v3.0 or later`)
- **`ultralytics-thop==2.2.5`** — **`AGPL-3.0`**
- Liên kết tham chiếu: https://github.com/ultralytics/ultralytics/blob/main/LICENSE

### Ý nghĩa bắt buộc đối với dự án:
1. **Phân phối công khai mã nguồn (Copyleft mạnh):** Khi công bố hoặc phân phối công khai phần mềm tích hợp/phụ thuộc trực tiếp `ultralytics`, toàn bộ phần mềm kết hợp phải tuân thủ **AGPL-3.0** (cung cấp đầy đủ mã nguồn tương ứng, giữ nguyên thông báo bản quyền & giấy phép AGPL-3.0), trừ trường hợp mua **Ultralytics Enterprise License** thương mại.
2. **Nghĩa vụ ứng dụng web / qua mạng (AGPL-3.0 Mục 13):** Dự án có giao diện web Streamlit (`experiments/v29_video_ab_demo/app.py`). Nếu triển khai cho người dùng tương tác qua mạng, AGPL-3.0 yêu cầu người dùng từ xa cũng phải có quyền tiếp cận **Corresponding Source** của ứng dụng dưới điều khoản AGPL-3.0.
3. **Chính sách đã chốt của chủ dự án (Repository `PUBLIC`):**
   - Áp dụng **`GNU AGPL-3.0`** cho phần mã nguồn tự viết + phần kết hợp từ `ultralytics` (giữ nguyên toàn văn điều khoản chuẩn tại [LICENSE](LICENSE), không tự cấp phép cho dữ liệu/trọng số ngoài Git).

---

## 2. Giấy phép các Thư viện Bên thứ ba khác (tất cả đều tương thích kết hợp trong AGPL-3.0)

Kiểm tra thực tế từ metadata gói trong môi trường kiểm thử (`.venv_v25_trial`):

| Thư viện | Phiên bản đã khóa | Giấy phép ghi nhận | Ghi chú trong repo |
|---|---:|---|---|
| **`lap`** (`requirements_release.txt`, `requirements.txt`) | `0.5.12` | **BSD-2-Clause** | Cài qua `pip` (`lap==0.5.12` wheels có sẵn trên PyPI); đã loại bỏ hoàn toàn bản `vendor/lap/` không đầy đủ khỏi staging để tránh xung đột shadow import. |
| **`openpyxl`** | `3.1.5` (`>=3.1,<4`) | **MIT** | Xuất bảng `.xlsx` ở module `presentation.py`. |
| **`torch` / `torchvision`** | `2.6.0` / `0.21.0` | **BSD-3-Clause** / **BSD** | Cài đặt bên ngoài từ PyTorch wheel (cu126 hoặc CPU). |
| **`av` (PyAV)** | `17.1.0` | **BSD-3-Clause** | Giải mã / mã hóa luồng MP4. |
| **`numpy` / `pandas`** | `2.5.4` / `2.3.3` | **BSD-3-Clause** *(NumPy gồm 0BSD/MIT/Zlib/CC0-1.0)* | Xử lý mảng & bảng kết quả. |
| **`streamlit` / `opencv-python`** | `1.67.0` / `5.0.0.93` | **Apache-2.0** | Giao diện web & xử lý ảnh. |
| **`pillow`** | `13.0.0` | **MIT-CMU** | Đọc/ghi ảnh tĩnh. |
| **`PyYAML` / `polars`** | `6.0.3` / `2.1.0` | **MIT** | Đọc YAML cấu hình & phụ trợ bảng. |
| **`matplotlib`** | `3.11.2` | **Matplotlib License** *(PSF-like permissive)* | Sinh các biểu đồ phân tích Phase A (`docs/pilot_c_overfitting_analysis/figures/`). |

---

## 3. Trọng số `.pt` và Dữ liệu (KHÔNG tự gán AGPL-3.0 hay giấy phép mở)

- **Toàn bộ 7 file trọng số `.pt`** (`PILOT_C`, `V25`, `EXP2`, `EXP3`, `det_v1_experimental_v20.pt`, `head_best_calibrated.pt`, `yolov8n.pt`) **không nằm trong Git** (`*.pt` bị chặn bởi `.gitignore`). Do `EXP4 Pilot C` (và các model baseline) được huấn luyện trên hỗn hợp ảnh nguồn mở và ảnh thu thập nội bộ chưa đủ hồ sơ cấp phép phân phối lại, **tuyệt đối không tự gán giấy phép mở hay upload công khai trọng số lên GitHub Releases** khi chưa được chủ dự án phê duyệt pháp lý riêng.
- **Dữ liệu (`TRAIN 179`, `DEV44`, `Provisional Holdout 149`):**
  - Nguồn mở tham khảo có công bố gốc: **HELMET Dataset (OSF)** `CC BY 4.0` (`https://osf.io/4pwj8/`), **Roboflow Helmet v4** `CC BY 4.0` (đánh dấu `NO-GO` huấn luyện chính thức).
  - Tập nội bộ nhóm (`NVR154/M58/TV4/HOC/B39/B115/T30/TV3`) và lô Provisional Holdout (`31` ảnh dấu hiệu stock/watermark + `119` ảnh web/clip chưa có chứng nhận license gốc) **không được phân phối công khai và không được tự gán giấy phép sử dụng**.

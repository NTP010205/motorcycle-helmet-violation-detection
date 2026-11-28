# Báo cáo HELMET Smart Crop cuối

## Approval summary

- 20/20 ảnh V15: `APPROVED` trong CSV người dùng.
- 4/4 ảnh V14: người dùng phê duyệt trực tiếp.
- Tổng cộng 24 crop duy nhất được duyệt về chất lượng vùng ảnh.
- `Bago_urban_45__f052.jpg` sử dụng `V15_CORRECTED`, không dùng crop V14 có 2 bbox PARTIAL.

## Package summary

- ZIP ảnh: 24 crop PNG sạch, 8229097 byte.
- ZIP annotation: 24 label, 6990 byte.
- Bbox chuyển đổi: 44.
- Bbox ngoài crop giữ trong audit: 15.
- Bbox PARTIAL: 0.
- Bbox cần semantic review: 7.
- Ảnh chưa có bbox vùng đầu trong gói: 18.

| Class ID | Class | Bbox chuyển đổi |
|---:|---|---:|
| 0 | `motorcycle` | 27 |
| 1 | `pillion_helmet` | 8 |
| 2 | `pillion_no_helmet` | 0 |
| 3 | `rider_helmet` | 7 |
| 4 | `rider_no_helmet` | 2 |

## Kích thước crop

| Ảnh crop | Kích thước | Phiên bản |
|---|---:|---|
| `Bago_urban_45__f052.png` | 753×474 | V15_CORRECTED |
| `Bago_urban_45__f062.png` | 353×422 | V14_ORIGINAL |
| `Bago_urban_58__f040.png` | 255×370 | V15_REMAINING |
| `Bago_urban_58__f050.png` | 308×416 | V14_ORIGINAL |
| `Bago_urban_59__f050.png` | 401×484 | V15_REMAINING |
| `Bago_urban_59__f060.png` | 367×488 | V15_REMAINING |
| `Mandalay_1_120__f016.png` | 551×643 | V14_ORIGINAL |
| `Mandalay_1_120__f026.png` | 561×701 | V15_REMAINING |
| `Mandalay_1_17__f067.png` | 286×487 | V15_REMAINING |
| `Mandalay_1_17__f077.png` | 434×634 | V15_REMAINING |
| `Mandalay_1_216__f010.png` | 567×663 | V15_REMAINING |
| `Mandalay_1_216__f023.png` | 567×663 | V15_REMAINING |
| `Mandalay_2_181__f086.png` | 479×519 | V15_REMAINING |
| `Mandalay_2_181__f096.png` | 766×629 | V15_REMAINING |
| `Mandalay_2_47__f054.png` | 472×519 | V15_REMAINING |
| `Mandalay_2_47__f064.png` | 780×633 | V15_REMAINING |
| `Mandalay_2_68__f002.png` | 329×371 | V15_REMAINING |
| `Mandalay_2_68__f012.png` | 579×476 | V15_REMAINING |
| `NyaungU_rural_10__f061.png` | 257×377 | V15_REMAINING |
| `NyaungU_rural_10__f071.png` | 555×659 | V15_REMAINING |
| `NyaungU_rural_26__f068.png` | 289×438 | V15_REMAINING |
| `NyaungU_rural_26__f078.png` | 486×625 | V15_REMAINING |
| `NyaungU_rural_3__f090.png` | 669×752 | V15_REMAINING |
| `NyaungU_rural_3__f100.png` | 238×374 | V15_REMAINING |

## Data quality

- `CROP_APPROVED`: người dùng chỉ xác nhận chất lượng vùng crop.
- `GEOMETRY_VALID`: bbox được chuyển đúng tọa độ, không có PARTIAL.
- `SEMANTIC_REVIEW_REQUIRED`: class/ý nghĩa mũ hoặc vai trò người còn nghi vấn cụ thể.
- `INCOMPLETE_ANNOTATION`: chưa xác nhận đã gán đủ bbox vùng đầu và mọi đối tượng thuộc năm lớp.
- `TRAINING_READY`: chưa cấp cho bất kỳ ảnh nào.

Trạng thái dự án vẫn là `FROZEN / NO-GO FOR TRAINING`. Gói chỉ đạt `GO_FOR_CVAT_ANNOTATION_ONLY`.

## Remaining workload

| image_name | source_track | motorcycle | head | missing status | semantic status | priority |
|---|---|---:|---:|---|---|---|
| `Bago_urban_45__f052.jpg` | `Bago_urban_45 / _5ykaodtyx` | 3 | 5 | INCOMPLETE_ANNOTATION | SEMANTIC_REVIEW_REQUIRED | HIGH |
| `Bago_urban_45__f062.jpg` | `Bago_urban_45 / _5ykaodtyx` | 1 | 2 | INCOMPLETE_ANNOTATION | SEMANTIC_REVIEW_REQUIRED | HIGH |
| `Bago_urban_58__f040.jpg` | `Bago_urban_58 / _umof2ggyl` | 1 | 2 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | NORMAL |
| `Bago_urban_58__f050.jpg` | `Bago_urban_58 / _umof2ggyl` | 1 | 3 | INCOMPLETE_ANNOTATION | SEMANTIC_REVIEW_REQUIRED | HIGH |
| `Bago_urban_59__f050.jpg` | `Bago_urban_59 / _x65x71zik` | 1 | 2 | INCOMPLETE_ANNOTATION | SEMANTIC_REVIEW_REQUIRED | HIGH |
| `Bago_urban_59__f060.jpg` | `Bago_urban_59 / _x65x71zik` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_1_120__f016.jpg` | `Mandalay_1_120 / _4xglufs3m` | 2 | 3 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | NORMAL |
| `Mandalay_1_120__f026.jpg` | `Mandalay_1_120 / _4xglufs3m` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_1_17__f067.jpg` | `Mandalay_1_17 / _c645fzvwc` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_1_17__f077.jpg` | `Mandalay_1_17 / _c645fzvwc` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_1_216__f010.jpg` | `Mandalay_1_216 / _ytkfc2kny` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_1_216__f023.jpg` | `Mandalay_1_216 / _ytkfc2kny` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_2_181__f086.jpg` | `Mandalay_2_181 / _er3c2wyxw` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_2_181__f096.jpg` | `Mandalay_2_181 / _er3c2wyxw` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_2_47__f054.jpg` | `Mandalay_2_47 / _8tm4drmmr` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_2_47__f064.jpg` | `Mandalay_2_47 / _8tm4drmmr` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_2_68__f002.jpg` | `Mandalay_2_68 / _hm4p97gtr` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `Mandalay_2_68__f012.jpg` | `Mandalay_2_68 / _hm4p97gtr` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `NyaungU_rural_10__f061.jpg` | `NyaungU_rural_10 / _a70gml214` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `NyaungU_rural_10__f071.jpg` | `NyaungU_rural_10 / _a70gml214` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `NyaungU_rural_26__f068.jpg` | `NyaungU_rural_26 / _dbepqqa38` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `NyaungU_rural_26__f078.jpg` | `NyaungU_rural_26 / _dbepqqa38` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `NyaungU_rural_3__f090.jpg` | `NyaungU_rural_3 / _8jufvdk7d` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |
| `NyaungU_rural_3__f100.jpg` | `NyaungU_rural_3 / _8jufvdk7d` | 1 | 0 | INCOMPLETE_ANNOTATION | NO_SPECIFIC_RISK_FLAGGED | HIGH |

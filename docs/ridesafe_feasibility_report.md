# RideSafe-400 — báo cáo khả thi cho TV1

Phạm vi: audit read-only 100% XML hiện có; không tải video, không tích hợp dataset, không training. Trạng thái Roboflow v4 vẫn FROZEN/NO-GO.

## 1. Phạm vi và cách đếm

- XML: **100**; track: **346.200**.
- Tổng `<box>` trong track: **514.471**; `outside=0`: **415.087**; bbox hợp lệ: **415.078**.
- Unique track–frame bbox: **415.078**. Đây là số dùng cho thống kê đối tượng theo frame; keyframe nội suy được báo riêng, không coi là track mới.
- Tổng span frame gốc khai báo: **150.800**; tổng frame sau filter do CVAT khai báo: **30.240**; frame thực tế có bbox hợp lệ: **26.173**.
- Media hiện có: **0**. Vì không có video/ảnh, mọi kết luận vai trò chỉ dừng ở metadata candidate.

## 2. Thống kê class

| Label | Tổng track | Track có bbox | Track chỉ shape/không bbox | Bbox hợp lệ | Keyframe thủ công | Bbox nội suy | Unique frame có label |
|---|---:|---:|---:|---:|---:|---:|---:|
| `helmet` | 2.891 | 2.869 | 22 | 52.554 | 50.774 | 1.780 | 18.362 |
| `license_plate` | 60.067 | 60.062 | 5 | 63.078 | 63.045 | 33 | 21.536 |
| `motorcycle` | 146.541 | 6.856 | 139.685 | 131.020 | 124.929 | 6.091 | 26.156 |
| `no_helmet` | 2.762 | 2.731 | 31 | 48.751 | 46.457 | 2.294 | 19.290 |
| `rider` | 133.939 | 5.981 | 127.958 | 119.675 | 114.922 | 4.753 | 25.264 |

## 3. Frame-level statistics

- Frame có motorcycle: **26.156**.
- Frame có rider: **25.264**; nhiều rider: **21.203**.
- Frame có helmet: **18.362**; no_helmet: **19.290**; một trong hai: **23.864**.
- Rider annotation hợp lệ: **119.675**; helmet: **52.554**; no_helmet: **48.751**.

## 4. Association ID

Trạng thái: **VERIFIED_WITH_UNMATCHED_OR_AMBIGUOUS_EXCEPTIONS**.

- Rider track `association_id=-1`: **474**; khác -1: **5.507**.
- Có **127.958** rider track không có bbox hợp lệ (chủ yếu là polyline); các track này không bị diễn giải nhầm là thiếu association bbox.
- Rider track tham chiếu motor ID tồn tại: **5.458**; có frame overlap: **5.404**.
- Rider bbox có association khác -1: **117.620**; khớp motorcycle cùng frame: **112.504**.
- Rider bbox `association_id=-1`: **2.055** và không được tính là liên kết.
- Frame có ít nhất một liên kết rider–motor exact: **25.140**; linked group theo frame: **94.069**.

Kết luận cơ chế: chỉ association khác -1 và khớp `motor_track_id` trong cùng XML/cùng frame được coi là bằng chứng liên kết. Track ID của rider không được dùng thay association ID.

## 5. Khả năng tạo `rider_helmet`

Không có liên kết trực tiếp helmet→rider: số helmet bbox mang `association_id` là **0**, no_helmet bbox mang `association_id` là **0**.

Có **801 frame metadata candidate** thuộc **55 video key** với đúng một motorcycle, đúng một rider liên kết exact và ít nhất một helmet; tương ứng **117 nhóm track**. Trong đó **786** frame có toàn bộ bbox bắt buộc là keyframe thủ công.

Các frame này có tiềm năng tạo `rider_helmet` sau khi xem video/ảnh, nhưng XML một mình vẫn không chứng minh helmet thuộc rider đó.

Video key ưu tiên cho `rider_helmet` (top 20 theo số frame candidate):

| Video key | Candidate frames | Frame gốc đầu tiên |
|---|---:|---|
| `20221119143543_0060` | 75 | 935, 940, 945, 950, 955, 960, 965, 970, 975, 980, 985, 1010, 1015, 1020, 1025, 1030, 1035, 1040, 1045, 1155, … |
| `20221119170656_0060` | 73 | 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160, 165, 170, 175, 180, … |
| `20211125125221_0060` | 60 | 25, 45, 50, 55, 60, 175, 180, 185, 255, 260, 275, 280, 285, 290, 295, 460, 465, 470, 545, 550, … |
| `20211125113757_0060` | 45 | 140, 145, 150, 155, 175, 180, 185, 190, 195, 200, 215, 250, 255, 260, 265, 270, 275, 280, 285, 290, … |
| `20211125152124_0060` | 39 | 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 415, 420, … |
| `20211109131553_0060` | 37 | 0, 5, 10, 15, 20, 25, 500, 505, 510, 515, 520, 525, 530, 535, 540, 545, 550, 555, 955, 960, … |
| `20211109155657_0060` | 37 | 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, … |
| `20211109140637_0060` | 31 | 275, 280, 285, 290, 620, 625, 630, 635, 640, 645, 650, 655, 660, 665, 670, 675, 680, 685, 690, 695, … |
| `20211109135641_0060` | 24 | 400, 405, 410, 415, 420, 425, 430, 435, 440, 445, 450, 625, 630, 635, 640, 645, 650, 655, 660, 665, … |
| `20211125150331_0060` | 22 | 890, 895, 1110, 1115, 1120, 1125, 1130, 1135, 1140, 1145, 1150, 1155, 1160, 1165, 1170, 1175, 1180, 1185, 1190, 1200, … |
| `20211125153718_0060` | 22 | 720, 1155, 1160, 1165, 1170, 1175, 1180, 1185, 1190, 1195, 1200, 1205, 1210, 1215, 1220, 1235, 1250, 1255, 1265, 1350, … |
| `20211125142943_0060` | 21 | 0, 5, 10, 15, 20, 25, 30, 35, 40, 675, 680, 685, 690, 695, 870, 1215, 1220, 1295, 1350, 1355, … |
| `20211109124006_0060` | 19 | 100, 110, 485, 490, 495, 515, 555, 720, 725, 730, 735, 825, 830, 835, 840, 845, 960, 965, 970 |
| `20211109141435_0060` | 19 | 0, 5, 10, 15, 20, 25, 30, 35, 40, 925, 930, 935, 940, 945, 950, 955, 960, 965, 980 |
| `20211109155258_0060` | 18 | 210, 215, 220, 225, 230, 235, 240, 245, 720, 725, 950, 955, 960, 965, 970, 975, 980, 985 |
| `20211125113259_0060` | 18 | 830, 835, 840, 900, 905, 910, 915, 1385, 1400, 1405, 1410, 1465, 1470, 1475, 1480, 1485, 1490, 1495 |
| `20211125143342_0060` | 18 | 450, 455, 460, 465, 490, 495, 745, 750, 815, 820, 825, 830, 835, 840, 845, 850, 855, 970 |
| `20211109154302_0060` | 15 | 1065, 1070, 1075, 1080, 1085, 1090, 1095, 1100, 1105, 1110, 1115, 1120, 1135, 1150, 1155 |
| `20211125144538_0060` | 14 | 520, 525, 530, 795, 800, 805, 1140, 1145, 1150, 1155, 1160, 1165, 1170, 1270 |
| `20211109145121_0060` | 12 | 980, 985, 990, 1010, 1015, 1020, 1025, 1030, 1035, 1040, 1045, 1050 |

## 6. Candidate nhiều người trên một xe

Có **259 frame candidate** thuộc **34 video key**, tương ứng **55 nhóm track** và **67 chuỗi frame liên tục**, thỏa metadata: đúng một motorcycle, ít nhất hai rider cùng tham chiếu motor ID đó và ít nhất một helmet.
Trong đó **253** frame có toàn bộ bbox bắt buộc là keyframe thủ công; **6** frame chứa ít nhất một bbox nội suy/không rõ. Vì vậy 259 frame không được coi là 259 sự kiện độc lập.

Đây không phải nhãn `pillion_helmet`: XML không có liên kết helmet→rider và không có thuộc tính driver/pillion. Không được dùng vị trí bbox để tự gán vai trò.

### Video ưu tiên tải để xác minh thủ công

| Video key (stem XML) | Candidate frames | Frame gốc cần xem |
|---|---:|---|
| `20211125125221_0060` | 46 | 65, 70, 75, 80, 85, 90, 95, 100, 190, 195, 1090, 1095, 1100, 1105, 1110, 1115, 1120, 1125, 1130, 1135, 1140, 1145, 1150, 1155, 1160, 1165, 1180, 1205, 1210, 1215, … |
| `20211125113757_0060` | 31 | 320, 430, 435, 440, 445, 450, 455, 460, 465, 470, 475, 480, 485, 490, 495, 500, 505, 510, 515, 520, 525, 530, 535, 540, 590, 595, 600, 605, 625, 630, … |
| `20211125143342_0060` | 22 | 975, 980, 985, 990, 995, 1000, 1005, 1010, 1015, 1020, 1025, 1030, 1035, 1040, 1045, 1050, 1055, 1060, 1065, 1070, 1075, 1080 |
| `20211109151213_0060` | 14 | 320, 325, 330, 335, 340, 345, 350, 355, 410, 415, 420, 1475, 1480, 1485 |
| `20211109160055_0060` | 14 | 835, 850, 855, 860, 865, 870, 875, 880, 885, 890, 895, 900, 905, 940 |
| `20211109145519_0060` | 12 | 1230, 1235, 1240, 1245, 1250, 1255, 1260, 1265, 1270, 1275, 1280, 1285 |
| `20211125121045_0060` | 12 | 0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55 |
| `20211109124006_0060` | 11 | 760, 765, 770, 775, 780, 785, 790, 795, 865, 870, 910 |
| `20211109140637_0060` | 10 | 375, 380, 385, 390, 395, 1340, 1345, 1350, 1355, 1360 |
| `20211125114255_0060` | 10 | 805, 810, 815, 820, 825, 830, 835, 840, 905, 910 |
| `20211109144523_0060` | 5 | 430, 435, 440, 445, 450 |
| `20211125113259_0060` | 5 | 280, 285, 290, 295, 300 |
| `20211125150331_0060` | 5 | 925, 930, 935, 940, 975 |
| `20221010143306_0060` | 5 | 610, 615, 620, 625, 630 |
| `20211109141933_0060` | 4 | 1070, 1075, 1080, 1085 |
| `20211109152409_0060` | 4 | 800, 805, 810, 815 |
| `20211125080959_0060` | 4 | 630, 635, 640, 685 |
| `20211125140253_0060` | 4 | 10, 15, 20, 25 |
| `20211125153718_0060` | 4 | 10, 15, 1305, 1425 |
| `20220824142116_0060` | 4 | 1080, 1105, 1120, 1125 |
| `20211109135641_0060` | 3 | 690, 695, 700 |
| `20211109155258_0060` | 3 | 990, 995, 1000 |
| `20211125081556_0060` | 3 | 1135, 1315, 1320 |
| `20211125083150_0060` | 3 | 155, 250, 255 |
| `20211125132806_0060` | 3 | 980, 985, 990 |
| `20211125154117_0060` | 3 | 1460, 1465, 1470 |
| `20220824143710_0060` | 3 | 965, 970, 975 |
| `20220824144108_0060` | 3 | 650, 655, 660 |
| `20211125142943_0060` | 2 | 710, 715 |
| `20211125144538_0060` | 2 | 780, 785 |
| `20211125145036_0060` | 2 | 710, 775 |
| `20211109162347_0060` | 1 | 1465 |
| `20211125144836_0060` | 1 | 1480 |
| `20211125151128_0060` | 1 | 870 |

Danh sách đầy đủ và bbox metadata nằm trong `reports/ridesafe_pillion_candidates.csv`. Extension/tên file video chính xác chưa có trong gói XML; cần đối chiếu manifest nguồn trước khi tải.

## 7. Đánh giá khả năng sử dụng

- **Không đủ cơ sở xác định trực tiếp `pillion_helmet` từ XML đơn lẻ.** Association liên kết rider với motorcycle, nhưng helmet không liên kết với rider và vai trò rider/pillion không được mã hóa.
- RideSafe-400 **có tiềm năng làm nguồn bổ sung**, vì có track rider/motorcycle, helmet/no_helmet và candidate nhiều rider trên cùng motor. Cần video để xác minh vai trò và gán helmet cho đúng người.
- **Không đề xuất làm nguồn chính ở trạng thái hiện tại**: không có media để kiểm chứng, chưa có nhãn driver/pillion trực tiếp và bbox nội suy không phải các mẫu độc lập.
- Nếu tải video sau này, chỉ cần ưu tiên các video key trong bảng/candidate CSV, trích frame gốc được liệt kê, review thủ công và tạo manifest mới. Không mở lại audit Roboflow v4.

## 8. Trạng thái TV1

Audit này là nghiên cứu nguồn bổ sung. Không thay đổi `mapping_verified=false`, không normalization, không training/evaluation và không sửa TV2/TV3/TV4.

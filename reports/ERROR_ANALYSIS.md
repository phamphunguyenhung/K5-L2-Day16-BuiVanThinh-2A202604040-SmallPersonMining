---
status: ACTIVE_SSOT
ttl: permanent
owner: A06
created: 2026-11-30
expires: never
---

# Báo Cáo Phân Tích Lỗi & Độ Ổn Định Đa Lượt Chạy (Error Analysis & EXP-03 Multi-Run Stability)

Báo cáo này tổng hợp hai phần kiểm chứng độc lập cho **Team T048 — Day 16 Lab A**:
1. **EXP-03 Multi-Run Stability:** Đánh giá độ biến thiên của baseline ngẫu nhiên `M00_Random` qua **20 seed tất định (`0..19`)** trên cả tập **DEV (`N = 40`)** và **Thịnh V2 DEV (`N = 50`)**, trong khi vẫn giữ nguyên kết quả chính thức `seed = 16`.
2. **Case-by-Case Error Analysis (V1 Pool):** Phân tích chi tiết 4 ca điển hình từ [`pool_verification_details.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/pool_verification_details.json) và ảnh trực quan trong [`evidence/screenshots/`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/evidence/screenshots) cùng các giới hạn trung thực của hệ thống.

---

## 1. EXP-03: Độ Ổn Định Đa Lượt Chạy (20 Seeds `0..19` cho `M00_Random`)

Kiểm định được thực hiện bằng hàm đánh giá chuẩn của [`tournament.py`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/src/methods/tournament.py) và [`run_thinh_v2_dev.py`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/src/benchmarks/run_thinh_v2_dev.py) với `random.Random(s)` cho `s in range(20)`. Các file kết quả chính thức [`v2_dev_tournament.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/v2_dev_tournament.json) và [`v2_thinh_dev_tournament.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/v2_thinh_dev_tournament.json) sử dụng **`seed = 16`** được giữ nguyên hoàn toàn không thay đổi.

| Tập dữ liệu | Chỉ số | Mean (20 seeds) | Std (`ddof=0` / `ddof=1`) | Min | Max | Official `seed=16` (Không đổi) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DEV** (`N=40`, `6` ảnh dương tính, `18` small FN) | `Yield@10` | **0.1450** | 0.1023 / 0.1050 | 0.0000 | 0.4000 | `0.0000` |
| **DEV** (`N=40`, `6` ảnh dương tính, `18` small FN) | `Yield@30` | **0.1283** | 0.0354 / 0.0363 | 0.0667 | 0.2000 | `0.1333` |
| **DEV** (`N=40`, `6` ảnh dương tính, `18` small FN) | `AP Ranking` | **0.2096** | 0.1110 / 0.1139 | 0.1252 | 0.5487 | `0.1405` |
| **Thịnh V2 DEV** (`N=50`, `49` ảnh dương tính, `234` small FN) | `Yield@10` | **0.9750** | 0.0433 / 0.0444 | 0.9000 | 1.0000 | `1.0000` |
| **Thịnh V2 DEV** (`N=50`, `49` ảnh dương tính, `234` small FN) | `Yield@30` | **0.9783** | 0.0159 / 0.0163 | 0.9667 | 1.0000 | `1.0000` |
| **Thịnh V2 DEV** (`N=50`, `49` ảnh dương tính, `234` small FN) | `AP Ranking` | **0.9792** | 0.0196 / 0.0201 | 0.9286 | 1.0000 | `0.9965` |

### Nhận Xét Định Lượng Từ EXP-03
1. **Trên DEV (`N=40`, tỷ lệ nền `6/40 = 15.0%`):**
   - Phương sai của `M00_Random` rất lớn ở ngân sách nhỏ (`Yield@10`: Mean `0.1450`, Std `0.1023`, trải rộng từ `0.0000` đến `0.4000`; `AP Ranking`: Mean `0.2096`, Max lên tới `0.5487`).
   - `seed=16` rơi vào nhóm đuôi thấp ở `Yield@10` (`0.0000`) và `AP Ranking` (`0.1405`), nhưng phương pháp thắng cuộc trên DEV (`M02_LowConf_Small`: `Yield@10 = 0.5000`, `Yield@30 = 0.2000`, `AP Ranking = 0.8690`) vẫn vượt xa cả giá trị **Max 20 seeds** của Random (`0.4000` ở `Yield@10` và `0.5487` ở `AP Ranking`).
2. **Trên Thịnh V2 DEV (`N=50`, tỷ lệ nền `49/50 = 98.0%`):**
   - Do `49/50` ảnh đều chứa ít nhất 1 `small_fn > 0`, ngay cả chọn ngẫu nhiên `M00_Random` cũng đạt trung bình `Yield@10 = 0.9750` và `AP Ranking = 0.9792` (với `seed=16` đạt `1.0000 / 1.0000 / 0.9965`).
   - Điều này chứng minh chỉ số nhị phân ở mức ảnh (`Yield@K`) **bị bão hòa** trên tập mật độ cao như Thịnh V2 DEV và không thể dùng riêng lẻ để phân biệt chất lượng mining nếu không xét thêm mức độ thu hồi số lượng hộp FN (`FN Recovery Rate`) và độ chính xác theo hộp nhỏ.

---

## 2. Phân Tích Chi Tiết Từng Ca (V1 Pool Case-by-Case Breakdown)

Tổng quan V1 Pool từ [`verification_summary.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/verification_summary.json): Proposed chọn 30 ảnh đạt **13/30 (`43.33%`)** ảnh có `missed_small_person > 0` (tổng **54** người nhỏ bị YOLO bỏ sót), so với Baseline Random (`seed=16`) đạt **4/30 (`13.33%`, 22 người nhỏ)** — mức cải thiện **+30.0 điểm phần trăm**. Dưới đây là 4 ca đại diện trong [`artifacts/proposed_locked.csv`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/proposed_locked.csv) và [`artifacts/baseline_locked.csv`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/baseline_locked.csv).

### Case 1: Proposed True Positive — SAHI Bắt Trúng Cụm Người Nhỏ Bị Bỏ Sót (`image_id = 7511`)
- **Ảnh minh họa:** [`01_proposed_tp_sahi_caught.png`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/evidence/screenshots/01_proposed_tp_sahi_caught.png) (`000000007511.jpg`, kích thước `640×480`)
- **Xếp hạng & Trạng thái:**
  - **Proposed:** Rank **#1** (`sahi_score = 1.281187`, `disagreement_count = 4`, `yolo_person_count = 4`)
  - **Baseline (`seed=16`):** Rank **#13** (`in_baseline = true`, `in_proposed = true`, `verified = true`)
- **Số liệu kiểm chứng:**
  - `GT_PERSON = 13` | `YOLO_PERSON = 4` | `SAHI_PERSON = 8` | `MISSED_SMALL_PERSON = 10`
  - Chiều cao `10` hộp GT nhỏ bị YOLO bỏ sót: từ **`7.97 px` đến `21.23 px`** (`7.97, 8.89, 11.44, 12.01, 12.70, 12.71, 14.91, 15.18, 15.46, 21.23 px`), trong đó `9/10` hộp có `matched_iou = 0.0` và `1` hộp (`7.97 px`) có `matched_iou = 0.001503`.
- **Phân tích nguyên nhân & cơ chế:**
  - Bối cảnh bãi biển với người chơi diều lướt ván ở tiền cảnh (`h = 238.55 px, conf = 0.92`) và một nhóm đông người đứng dọc bờ biển ở rất xa.
  - YOLO full-frame chỉ phát hiện được 4 người kích thước lớn/trung bình ở tiền cảnh–trung cảnh; toàn bộ cụm người nhỏ ở phía xa (`x ≈ 511..623, y ≈ 272..297`) bị mất hoàn toàn qua bước downscale `640×640` của baseline.
  - SAHI cắt tile nhỏ đã phóng đại vùng bờ biển xa, phát hiện gấp đôi số người (`8` so với `4`, ví dụ người đứng xa `h = 25.83 px`), tạo `disagreement_count = 4` và đưa ảnh lên **hạng #1** trong danh sách ưu tiên kiểm tra.

### Case 2: YOLO Missed Small Person — Proposed Bắt Được, Baseline Bỏ Lỡ (`image_id = 282037`)
- **Ảnh minh họa:** [`02_yolo_missed_small_person.png`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/evidence/screenshots/02_yolo_missed_small_person.png) (`000000282037.jpg`, kích thước `640×449`)
- **Xếp hạng & Trạng thái:**
  - **Proposed:** Rank **#2** (`sahi_score = 0.842600`, `disagreement_count = 2`, `yolo_person_count = 5`)
  - **Baseline (`seed=16`):** **Không được chọn** (`in_baseline = false`, `in_proposed = true`, `verified = true`)
- **Số liệu kiểm chứng:**
  - `GT_PERSON = 13` | `YOLO_PERSON = 5` | `SAHI_PERSON = 8` | `MISSED_SMALL_PERSON = 8`
  - Chiều cao `8` hộp GT nhỏ bị YOLO bỏ sót: từ **`8.76 px` đến `29.27 px`** (`8.76, 9.57, 10.54, 12.11, 18.58, 25.50, 26.30, 29.27 px`), toàn bộ `8/8` hộp đều có `matched_iou = 0.0`.
- **Phân tích nguyên nhân & cơ chế:**
  - Bối cảnh sân vận động bóng chày: YOLO bắt tốt các cầu thủ chính ở tiền cảnh/trung cảnh (`h = 120.59 px, conf = 0.91` và `h = 257.3 px, conf = 0.82`), nhưng bỏ sót hoàn toàn 3 người đứng ở góc trái hàng rào outfield (`h = 25.50–29.27 px`) và 5 người nhỏ ở khu vực dugout/khán đài bên phải (`h = 8.76–18.58 px`).
  - SAHI nâng số phát hiện từ `5` lên `8` người (`disagreement_count = 2`), xếp ảnh ở **hạng #2**, cứu được một ca dương tính có tới 8 FN nhỏ mà lấy mẫu ngẫu nhiên đã bỏ qua.

### Case 3: Proposed False Positive / Limitation — Nhận Nhầm Động Vật & Biển Quảng Cáo (`image_id = 225670`)
- **Ảnh minh họa:** [`03_proposed_fp_limitation.png`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/evidence/screenshots/03_proposed_fp_limitation.png) (`000000225670.jpg`, kích thước `640×427`)
- **Xếp hạng & Trạng thái:**
  - **Proposed:** Rank **#6** (`sahi_score = 0.302100`, `disagreement_count = 1`, `yolo_person_count = 1`)
  - **Baseline (`seed=16`):** Rank **#21** (`in_baseline = true`, `in_proposed = true`, `verified = false`)
- **Số liệu kiểm chứng:**
  - `GT_PERSON = 0` | `YOLO_PERSON = 1` | `SAHI_PERSON = 1` | `MISSED_SMALL_PERSON = 0`
- **Phân tích nguyên nhân & cơ chế:**
  - Ảnh chụp chú chó đen nhảy bắt đĩa bay trước khán đài trống; hoàn toàn **không có nhãn người (`GT_PERSON = 0`)**.
  - Tuy nhiên, cả hai detector đều sinh **False Positive**:
    1. **YOLO baseline** nhận nhầm **chú chó đang nhảy giữa không trung** (`YOLO h = 88.94 px, conf = 0.84`) thành lớp `person`.
    2. **SAHI** cắt tile đã nhận nhầm **hình ảnh minh họa người trên băng-rôn quảng cáo nhỏ** gắn ở tường khán đài bên phải (`SAHI h = 25.4 px`, biển *"POR LOS QUE TOMAN..."*) thành `person`.
  - Vì hộp FP của SAHI có chiều cao nhỏ (`25.4 px < 32 px`) và không trùng với hộp của YOLO, cơ chế mining không giám sát đã ghi nhận `disagreement_count = 1` (`sahi_score = 0.302100`), đẩy một ảnh **0 GT person** lên tận **hạng #6**. Đây là minh chứng trực diện cho điểm yếu của tín hiệu bất đồng thuận khi SAHI sinh nhiễu trên hình vẽ/poster nhỏ.

### Case 4: Dense Crowd & Tie-Breaker vs Random (`image_id = 95862`)
- **Ảnh minh họa:** [`04_dense_crowd_or_tiebreaker.png`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/evidence/screenshots/04_dense_crowd_or_tiebreaker.png) (`000000095862.jpg`, kích thước `500×375`)
- **Xếp hạng & Trạng thái:**
  - **Proposed:** Rank **#15** (`sahi_score = 0.000000`, `disagreement_count = 0`, `yolo_person_count = 12`)
  - **Baseline (`seed=16`):** **Không được chọn** (`in_baseline = false`, `in_proposed = true`, `verified = true`)
- **Số liệu kiểm chứng:**
  - `GT_PERSON = 13` | `YOLO_PERSON = 12` | `SAHI_PERSON = 13` | `MISSED_SMALL_PERSON = 3`
  - `3` hộp GT nhỏ bị bỏ sót: `8.86 px` (`matched_iou = 0.0`), `16.97 px` (`matched_iou = 0.036464`), `31.71 px` (`matched_iou = 0.167917`).
- **Phân tích nguyên nhân & cơ chế:**
  - Cảnh sân bóng chày nhìn qua lưới bảo vệ với hàng khán giả đông đúc ở tiền cảnh và các cầu thủ trên sân.
  - Ở ảnh này, `sahi_score = 0.000000` và `disagreement_count = 0` (SAHI phát hiện `13` người so với `12` của YOLO, ví dụ thêm hộp `h = 20.4 px, conf = 0.32` gần hàng rào, nhưng không tạo điểm bất đồng thuận nhỏ dương).
  - Nhờ **tie-breaker `yolo_person_count = 12`** (mật độ người cao), ảnh vẫn được xếp **hạng #15** trong Proposed Top-30, trong khi `M00_Random (seed=16)` bỏ lỡ. Kết quả hậu kiểm chứng nhận ảnh thực sự chứa **3 `missed_small_persons`**, cho thấy vai trò bổ trợ quan trọng của tín hiệu mật độ người (`Person Density`) khi bất đồng thuận SAHI bằng 0.

---

## 3. Các Giới Hạn Trung Thực (Honest Limitations)

1. **Tỷ lệ False Positive ở mức ảnh vẫn còn cao (`17/30 = 56.67%` trên V1 Pool):**
   - Trong Top-30 của Proposed trên V1 Pool, có `17` ảnh `verified = false` (`missed_small_count = 0`). Nguyên nhân chính là SAHI ở kích thước tile nhỏ dễ phát hiện nhầm **poster/băng-rôn có hình người** (như `image_id=225670`), vật thể giống người, hoặc **người có kích thước biên (`h ≥ 32 px`)** không thuộc định nghĩa `small_person` (`h < 32 px`).
2. **Độ bất định cỡ mẫu lớn trên DEV (`N=40`) và hiện tượng bão hòa trên Thịnh V2 DEV (`N=50`):**
   - Trên DEV (`N=40`), chỉ có `6` ảnh dương tính (trong đó `374545` và `74646` chiếm `72.2%` tổng số small FN), làm cho phương sai giữa các seed ngẫu nhiên rất cao (EXP-03: `Yield@10` từ `0.00` đến `0.40`, `AP` từ `0.125` đến `0.549`) và khoảng tin cậy Bootstrap 95% rộng (chi tiết tại [`STATISTICAL_ROBUSTNESS.md`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/STATISTICAL_ROBUSTNESS.md)).
   - Ngược lại, trên Thịnh V2 DEV (`N=50`), `49/50` ảnh đều dương tính nên `Yield@K` bão hòa gần `0.98–1.00` ngay cả với `M00_Random` (EXP-03: Mean `Yield@10 = 0.9750`, Mean `AP = 0.9792`), đòi hỏi phải kết hợp thêm chỉ số thu hồi theo hộp (`FN Recovery Rate`) khi đánh giá.
3. **Suy giảm khả năng phát hiện ở nhóm `ultra_tiny` (`h < 8 px`) và đám đông quá dày sau vật cản:**
   - Khi người nhỏ chỉ cao `< 8–10 px` (như các chấm người xa trên bãi biển ở `image_id=7511` hoặc khán giả phía sau lưới ở `image_id=95862`), ngay cả SAHI cũng không thể khôi phục hết (`image_id=7511` vẫn còn `10` missed small GT dù SAHI đã tăng từ `4` lên `8`), do giới hạn độ phân giải gốc của ảnh COCO (`640×480` / `500×375`).
4. **Chi phí tính toán của Fixed SAHI nếu không dùng Cascade / Adaptive:**
   - Quét SAHI toàn bộ tập ảnh với tile nhỏ tốn nhiều forward pass hơn so với single-pass hoặc cascade có chọn lọc, nên trong triển khai thực tế cần kết hợp bộ lọc nhanh (như `M02_LowConf_Small` hoặc `M07_Cascade`) để cân bằng giữa `AP Ranking`, `FN Recovery` và độ trễ.

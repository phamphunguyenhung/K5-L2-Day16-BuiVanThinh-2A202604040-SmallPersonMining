---
status: ACTIVE_SSOT
ttl: 30d
owner: A07
created: 2026-11-30
expires: 2026-12-30
---

# Báo Cáo Kiểm Định Độ Vững Thống Kê (Statistical Robustness — Protocol V2, DEV N=40)

Báo cáo này đánh giá độ ổn định của quy trình matching, phân tầng tỷ lệ bỏ sót (FN Rate) theo chiều cao hộp GT, độ nhạy **Leave-One-Positive-Image-Out (LOO)** và khoảng tin cậy **Image-level Bootstrap (1000 lần lấy mẫu lại, `seed=16`)** trên tập **DEV (`N = 40` ảnh, `6` ảnh dương tính có người nhỏ bị bỏ sót)**.

> [!WARNING]
> **Cảnh Báo Phương Pháp Luận (Clustered Boxes & Small Sample `N=40`):**
> 1. **Không được coi các bounding box trong cùng 1 ảnh là độc lập (Clustered Data):** Trên tập DEV chỉ có **6 ảnh** chứa `small_fn > 0` (tổng 23 người nhỏ, 18 FN nhỏ), nhưng riêng 2 ảnh cụm dày (`374545` có 9 người nhỏ / 7 FN và `74646` có 8 người nhỏ / 6 FN) đã chiếm **73.9% số hộp nhỏ (17/23)** và **72.2% số FN nhỏ (13/18)**. Mọi suy diễn thống kê, bootstrap hay kiểm định phải lấy mẫu ở **cấp độ ảnh (image-level)**, tuyệt đối không lấy mẫu ở cấp độ box.
> 2. **Không diễn giải quá mức giá trị `p-value` trên `N = 40`:** Dù `spearmanr` cho `p-value` rất nhỏ (ví dụ `5.34e-11` cho `sahi_t480`), tập dữ liệu có tới **34/40 ảnh bằng 0** (tạo ra rất nhiều hạng đồng hạng / ties) và chỉ có **6 ảnh dương tính**. Khoảng tin cậy Bootstrap 95% rất rộng (ví dụ Yield@10 của `sahi_t480` trải từ `0.10` đến `0.80`), cho thấy độ bất định cỡ mẫu còn lớn và cần xác nhận lại trên `public_pool` ở bước đánh giá cuối.

---

## 1. So Sánh Matching Policy: `greedy_conf` vs `hungarian`

Đánh giá trên toàn bộ 40 ảnh DEV giữa `v2_dev_res_640.json` (`conf >= 0.30`) và `data/dev/annotations_dev.json` (`IoU >= 0.50`, khớp toàn bộ person `iscrowd == 0` trước khi lọc `h < 32 px`):

| Chỉ số | `greedy_conf` | `hungarian` | Chênh lệch (`hungarian - greedy`) |
| :--- | :---: | :---: | :---: |
| Total Valid GT | 89 | 89 | 0 |
| TP / FP / FN (All) | 54 / 16 / 35 | 54 / 16 / 35 | 0 / 0 / 0 |
| Overall Recall / FN Rate | 0.6067 / 0.3933 | 0.6067 / 0.3933 | 0.0000 |
| Small GT (`h < 32 px`) | 23 | 23 | 0 |
| Small TP / Small FN | 5 / 18 | 5 / 18 | 0 / 0 |
| Small Recall / Small FN Rate | 0.2174 / 0.7826 | 0.2174 / 0.7826 | 0.0000 |

**Kết luận:** Hai thuật toán matching cho kết quả **giống hệt nhau 100%** trên tập DEV. Sai số đo lường không phụ thuộc vào lựa chọn greedy theo confidence hay tối ưu ghép cặp Hungarian.

---

## 2. Phân Tầng FN Rate Theo 6 Khoảng Chiều Cao GT (Height Bins)

Biểu đồ trực quan: [`height_bin_fn_rate.png`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/evidence/charts/height_bin_fn_rate.png)

| Height Bin | Khoảng `h` (px) | Total GT | TP | FN | FN Rate (%) | Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ultra_tiny` | `[0, 8)` | 3 | 0 | 3 | **100.00%** | 0.00% |
| `tiny` | `[8, 16)` | 8 | 1 | 7 | **87.50%** | 12.50% |
| `small` | `[16, 24)` | 5 | 1 | 4 | **80.00%** | 20.00% |
| `upper_small` | `[24, 32)` | 7 | 3 | 4 | **57.14%** | 42.86% |
| `medium` | `[32, 64)` | 26 | 16 | 10 | **38.46%** | 61.54% |
| `large` | `[64, inf)` | 40 | 33 | 7 | **17.50%** | 82.50% |

Tỷ lệ bỏ sót giảm đơn điệu theo chiều cao hộp GT: từ **100.0%** ở nhóm `ultra_tiny` và **87.5%** ở nhóm `tiny` xuống còn **17.5%** ở nhóm `large`.

---

## 3. Độ Nhạy Leave-One-Positive-Image-Out (LOO) trên 6 Ảnh Dương Tính

Kiểm tra mức độ thay đổi của Spearman $\rho$ (có xử lý đồng hạng) và `Yield@10` khi lần lượt loại bỏ từng ảnh trong 6 ảnh dương tính (`44590`, `74646`, `252716`, `374545`, `385190`, `411754`), đặc biệt chú ý 2 ảnh cụm dày `374545` (9 small, 7 FN) và `74646` (8 small, 6 FN):

| Tín hiệu | Full $\rho$ | Full Yield@10 | LOO $\rho$ `[min, max]` | Biên độ $\rho$ | $\rho$ khi bỏ `374545` | $\rho$ khi bỏ `74646` | LOO Yield@10 `[min, max]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `sahi_t480` | **0.8260** | 0.40 | `[0.7804, 0.8989]` | 0.1185 | 0.7804 (-0.0455) | 0.7804 (-0.0455) | `[0.30, 0.40]` |
| `res_1280` | **0.8266** | 0.40 | `[0.7804, 0.8996]` | 0.1192 | 0.7804 (-0.0461) | 0.7804 (-0.0461) | `[0.30, 0.40]` |
| `lowconf_005` | **0.7839** | 0.50 | `[0.7376, 0.8665]` | 0.1290 | 0.7376 (-0.0464) | 0.7376 (-0.0464) | `[0.40, 0.50]` |
| `sahi_t256` | **0.6044** | 0.50 | `[0.5342, 0.6808]` | 0.1466 | 0.5342 (-0.0701) | 0.5444 (-0.0600) | `[0.40, 0.50]` |
| `sahi_t160` | **0.5575** | 0.40 | `[0.4911, 0.5452]` | 0.0540 | 0.4911 (-0.0664) | 0.5001 (-0.0575) | `[0.40, 0.40]` |
| `res_960` | **0.5815** | 0.30 | `[0.4619, 0.6468]` | **0.1849** | 0.4619 (-0.1197) | 0.4804 (-0.1012) | `[0.20, 0.30]` |
| `yolo_person_count` | **0.4833** | 0.40 | `[0.4338, 0.5008]` | 0.0670 | 0.4514 (-0.0319) | 0.4433 (-0.0399) | `[0.30, 0.40]` |

**Nhận xét LOO:**
- `sahi_t480` và `res_1280` giữ được xếp hạng cao và ổn định ($\rho \ge 0.7804$) ngay cả khi loại bỏ ảnh cụm dày nhất (`374545` hoặc `74646`).
- `res_960` nhạy cảm nhất với 2 ảnh cụm dày (biên độ $\rho = 0.1849$, tụt xuống `0.4619` khi bỏ `374545`).

---

## 4. Image-Level Bootstrap (1000 Resamples, `seed = 16`)

Khoảng tin cậy 95% (percentile 2.5% – 97.5%) khi lấy mẫu lại có hoàn lại ở **cấp độ ảnh** (`N = 40`):

| Tín hiệu | Spearman $\rho$ (Point) | Bootstrap $\rho$ Mean | 95% CI ($\rho$) | Yield@10 (Point) | Bootstrap Yield@10 Mean | 95% CI (Yield@10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sahi_t480` | 0.8260 | 0.8126 | `[0.5199, 1.0000]` | 0.40 | 0.4015 | `[0.10, 0.80]` |
| `res_1280` | 0.8266 | 0.8133 | `[0.5199, 1.0000]` | 0.40 | 0.4015 | `[0.10, 0.80]` |
| `lowconf_005` | 0.7839 | 0.7722 | `[0.4207, 0.9966]` | 0.50 | 0.5025 | `[0.10, 0.90]` |
| `sahi_t256` | 0.6044 | 0.5958 | `[0.2524, 0.8525]` | 0.50 | 0.4688 | `[0.10, 0.80]` |
| `sahi_t160` | 0.5575 | 0.5502 | `[0.2974, 0.7777]` | 0.40 | 0.3933 | `[0.10, 0.70]` |
| `res_960` | 0.5815 | 0.5633 | `[-0.0367, 0.9060]` | 0.30 | 0.2986 | `[0.00, 0.60]` |
| `yolo_person_count` | 0.4833 | 0.4766 | `[0.2574, 0.6786]` | 0.40 | 0.4146 | `[0.10, 0.70]` |

**Kết luận chính:**
- `sahi_t480` và `res_1280` là hai tín hiệu mạnh nhất với 95% CI của Spearman $\rho$ nằm hoàn toàn trên `0.5199`, trong khi `res_960` có 95% CI cắt qua `0` (`[-0.0367, 0.9060]`), chứng tỏ `res_960` không đủ độ vững trên DEV.
- Vì `Yield@10` có 95% CI rộng (`[0.10, 0.80]`–`[0.10, 0.90]`) do chỉ có 6/40 ảnh dương tính, không nên dùng khác biệt nhỏ của `Yield@10` trên DEV làm tiêu chí duy nhất để loại trừ các tín hiệu tốt.

---

## 5. Tệp Tạo Sinh & Xác Minh

- Script phân tích: [`robustness.py`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/src/benchmarks/robustness.py)
- Kết quả JSON: [`v2_dev_robustness.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/v2_dev_robustness.json)
- Biểu đồ Light Mode: [`height_bin_fn_rate.png`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/evidence/charts/height_bin_fn_rate.png)

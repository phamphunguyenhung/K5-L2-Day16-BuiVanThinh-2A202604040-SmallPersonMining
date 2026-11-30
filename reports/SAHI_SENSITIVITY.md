---
status: ACTIVE_SSOT
ttl: 30d
owner: A05-A06
created: 2026-11-30
expires: 2026-12-30
---

# Phân tích Độ nhạy SAHI & So sánh Độ phân giải (DEV - 40 ảnh)

Báo cáo này tổng hợp kết quả benchmark và phân tích độ nhạy của **11 cấu hình Fixed SAHI** (`artifacts/v2_dev_sahi_*.json`) cùng **3 cấu hình Full-Image theo độ phân giải** (`640`, `960`, `1280`) trên tập **DEV** (`data/dev/annotations_dev.json`, 40 ảnh, 23 small person `< 32 px`, baseline `res_640` đạt `small_tp=5`, `small_fn=18`, `small_recall=0.2174`, 6 ảnh có FN).

> [!NOTE]
> Toàn bộ đánh giá tuân thủ nghiêm ngặt quy tắc chống rò rỉ dữ liệu: chỉ sử dụng `data/dev/annotations_dev.json` và `artifacts/v2_dev_*.json`, tuyệt đối không chạm `public_pool/` hay `private_gt/`.

---

## 1. So sánh Độ phân giải Full-Image (640 / 960 / 1280)

| Cấu hình | `imgsz` | `conf` | `Yield@5` | `Yield@10` | `AP Ranking` | `Spearman rho` | `FN Rec Rate` | `Rec Prec` | `Rec F1` | `p50 (ms)` | `total (s)` | VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2_dev_res_640` (M01 S05) | 640 | 0.30 | 0.400 | 0.400 | 0.4528 | 0.4833 | 0.000 (0/18) | 0.000 | 0.000 | 24.04 | 1.411 | 122.90 |
| `v2_dev_lowconf_005` (M02 Small) | 640 | 0.05..0.30 | **1.000** | **0.500** | **0.8690** | 0.7848 | 0.333 (6/18) | 0.200 | 0.250 | 25.49 | **1.043** | 122.90 |
| `v2_dev_res_960` (M03) | 960 | 0.30 | 0.600 | 0.300 | 0.4987 | 0.5815 | 0.167 (3/18) | 0.429 | 0.240 | 41.16 | 1.900 | 130.53 |
| `v2_dev_res_1280` (M03) | 1280 | 0.30 | 0.800 | 0.400 | 0.7309 | **0.8266** | **0.389** (7/18) | **0.700** | **0.500** | 65.10 | 2.715 | 197.32 |

**Nhận xét chính:**
- Tăng độ phân giải từ `640` lên `1280` giúp `AP Ranking` tăng mạnh từ `0.4528` lên `0.7309`, `Spearman rho` đạt `0.8266`, và phục hồi `7/18` small-person FN với độ chính xác phục hồi rất cao (`Recovery Precision = 0.700`, `Recovery F1 = 0.500`), chỉ tốn `2.715s` cho 40 ảnh.
- Tuy nhiên, `v2_dev_lowconf_005` (chỉ 1 forward pass ở `640`, `1.043s`) đạt `Yield@5 = 1.000` và `AP Ranking = 0.8690` vượt trội về xếp hạng ưu tiên ảnh có FN, dù `Recovery Precision` thấp hơn (`0.200`) do ngưỡng `0.05..0.30` sinh nhiều FP (`24` FP).

---

## 2. Phân tích Độ nhạy 11 Cấu hình Fixed SAHI (M04)

| Cấu hình SAHI | Tile | Overlap | Aux Conf | `Yield@5` | `Yield@10` | `AP Ranking` | `Spearman rho` | `Rec FN` (`Rate`) | `Rec Prec` | `Rec F1` | `p50 (ms)` | `total (s)` | Tiles | Compute Red % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `t160_o15_c25` | 160 | 0.15 | 0.25 | 0.400 | 0.500 | 0.6574 | 0.6149 | 7 (0.389) | 0.280 | 0.326 | 383.12 | 16.493 | 651 | +7.0% |
| `t160_o20_c15` | 160 | 0.20 | 0.15 | 0.400 | 0.400 | 0.5591 | 0.5363 | **10 (0.556)** | 0.233 | 0.328 | 489.52 | 18.076 | 714 | -2.0% |
| `t160_o20_c25` (Ref) | 160 | 0.20 | 0.25 | 0.400 | 0.400 | 0.5591 | 0.5575 | 7 (0.389) | 0.241 | 0.298 | 485.38 | 17.728 | 714 | 0.0% |
| `t160_o20_c30` | 160 | 0.20 | 0.30 | 0.200 | 0.400 | 0.4832 | 0.5245 | 5 (0.278) | 0.227 | 0.250 | 494.15 | 18.080 | 714 | -2.0% |
| `t160_o30_c25` | 160 | 0.30 | 0.25 | 0.400 | 0.500 | 0.5327 | 0.6180 | 6 (0.333) | 0.214 | 0.261 | 587.33 | 22.182 | 875 | -25.1% |
| `t224_o15_c25` | 224 | 0.15 | 0.25 | **0.800** | 0.500 | 0.7107 | 0.7497 | 8 (0.444) | 0.333 | 0.381 | 295.77 | 11.062 | 410 | +37.6% |
| `t224_o20_c25` | 224 | 0.20 | 0.25 | **0.800** | 0.500 | 0.6909 | 0.6987 | 9 (0.500) | 0.375 | **0.429** | 294.89 | 10.755 | 421 | +39.3% |
| `t224_o30_c25` | 224 | 0.30 | 0.25 | **0.800** | 0.500 | 0.6909 | 0.7413 | 7 (0.389) | 0.318 | 0.350 | 297.73 | 11.044 | 431 | +37.7% |
| `t256_o20_c25` | 256 | 0.20 | 0.25 | 0.600 | 0.500 | 0.6148 | 0.6044 | 6 (0.333) | 0.261 | 0.293 | 158.24 | 7.149 | 277 | +59.7% |
| `t320_o20_c25` | 320 | 0.20 | 0.25 | **0.800** | 0.400 | 0.6975 | 0.7284 | 5 (0.278) | 0.455 | 0.345 | 148.61 | 5.799 | 215 | +67.3% |
| `t480_o20_c25` | 480 | 0.20 | 0.25 | **0.800** | 0.400 | **0.7309** | **0.8260** | 5 (0.278) | **0.556** | 0.370 | **50.43** | **2.181** | **85** | **+87.7%** |

---

## 3. Kết luận Độ nhạy Tham số SAHI

1. **Kích thước Tile (`160` vs `224` vs `256` vs `320` vs `480`):**
   - Tile quá nhỏ (`160`) sinh tới `714–875` tiles (`17.7–22.2s`), làm tăng nhiều false positive ở biên tile và giảm chất lượng xếp hạng (`AP = 0.483–0.657`).
   - **Tile `224` (`o20_c25`)** đạt điểm cân bằng tốt nhất cho **phục hồi FN (`Recovery F1 = 0.429`, `9/18` FN)** và tiết kiệm `39.3%` compute so với `t160_o20_c25`.
   - **Tile `480` (`o20_c25`)** cho `AP Ranking` cao nhất trong nhóm SAHI (`0.7309`) và `Spearman rho = 0.8260` với chi phí chỉ `2.181s` (giảm `87.7%` compute), nhưng chỉ phục hồi `5/18` FN (`0.278`).
2. **Overlap (`0.15` vs `0.20` vs `0.30`):**
   - Tăng overlap từ `0.20` lên `0.30` làm tăng số tile (`+22.5%` ở tile `160`) nhưng không cải thiện `Yield@10` hay `AP` ở tile `224`, thậm chí làm giảm nhẹ ở tile `160`. Mức `overlap = 0.20` là tối ưu.
3. **Ngưỡng `aux_conf` (`0.15` vs `0.25` vs `0.30` tại `t160_o20`):**
   - `aux_conf = 0.15` phục hồi nhiều FN nhất (`10/18 = 0.556`) nhưng tạo `33` FP (`Rec Prec = 0.233`).
   - `aux_conf = 0.30` mất nhiều FN (`5/18 = 0.278`). Mức `aux_conf = 0.25` giữ cân bằng tốt nhất.

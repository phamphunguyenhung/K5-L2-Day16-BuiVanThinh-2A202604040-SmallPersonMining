---
status: ACTIVE_SSOT
ttl: 30d
owner: A05-A06
created: 2026-11-30
expires: 2026-12-30
---

# Báo cáo Giải đấu Phương pháp trên DEV (Method Tournament M00–M07 & S01–S07)

Nguồn dữ liệu duy nhất: `data/dev/annotations_dev.json` (40 ảnh, 6 ảnh có small-person FN, tổng 23 small person, baseline `res_640` có 5 TP / 18 FN) và `artifacts/v2_dev_*.json`. Kết quả đầy đủ lưu tại `reports/v2_dev_tournament.json`.

---

## 1. Đánh giá Tín hiệu Mining Scores (S01–S07)

Tín hiệu `S01`–`S03` tính trên `v2_dev_sahi_t160_o20_c25` unmatched small-person boxes so với `res_640`; `S04` từ `v2_dev_lowconf_005`; `S05` từ `v2_dev_res_640`; `S06` từ `res_960`/`res_1280` unmatched small persons; `S07` là rank fusion chuẩn hóa `[0, 1]`.

| Tín hiệu | Mô tả | `Yield@5` | `Yield@10` | `Yield@20` | `Yield@30` | `AP Ranking` | `Spearman rho` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S01` | Số lượng unmatched aux small-person boxes | 0.600 | **0.500** | 0.300 | 0.200 | 0.6489 | 0.5981 |
| `S02` | Tổng confidence của unmatched aux small-person | 0.400 | 0.400 | 0.300 | 0.200 | 0.5591 | 0.5575 |
| `S03` | Max confidence của unmatched aux small-person | 0.200 | **0.500** | 0.300 | 0.200 | 0.4261 | 0.5453 |
| `S04` | Số box low-conf person (`0.05 <= conf < 0.30`) | 0.400 | **0.500** | 0.300 | 0.200 | 0.5327 | 0.5993 |
| `S05` | Số person detector chính (`imgsz=640, conf>=0.30`) | 0.400 | 0.400 | 0.300 | 0.200 | 0.4528 | 0.4833 |
| `S06` | Multi-resolution disagreement (`res_960`/`res_1280`) | **0.800** | 0.400 | 0.200 | 0.200 | 0.6559 | **0.7138** |
| `S07_s02_s05` | Rank fusion `0.5*Rank(S02) + 0.5*Rank(S05)` | 0.600 | **0.500** | 0.300 | 0.200 | 0.4917 | 0.5225 |
| `S07_s02_s06` | Rank fusion `0.5*Rank(S02) + 0.5*Rank(S06)` | **0.800** | 0.400 | 0.300 | 0.200 | **0.7508** | 0.6357 |

---

## 2. Bảng Giải đấu Phương pháp M00–M07 trên DEV

| Phương pháp | Nhóm | `Y@5` | `Y@10` | `Y@20` | `Y@30` | `AP` | `rho` | `Rec Rate` | `Rec Prec` | `Rec F1` | `p50 (ms)` | `total (s)` | `FN/hr` (@K30) | `Red %` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M00_Random` (seed=16) | Baseline | 0.000 | 0.000 | 0.150 | 0.133 | 0.1405 | -0.1066 | 0.000 | 0.000 | 0.000 | 0.00 | 0.000 | 10.7 | 100.0% |
| *`M00_Random` (20-seed mean)* | *Ref* | — | *0.145* | — | — | *0.2096* | — | — | — | — | — | — | — | — |
| `M01_PersonDensity` | Single-Pass | 0.400 | 0.400 | 0.300 | 0.200 | 0.4528 | 0.4833 | 0.000 | 0.000 | 0.000 | 24.04 | 1.411 | 16.0 | 92.0% |
| `M02_LowConf_Small` | Single-Pass | **1.000** | 0.500 | 0.250 | 0.200 | **0.8690** | 0.7848 | 0.333 | 0.200 | 0.250 | 25.49 | **1.043** | 16.0 | **94.1%** |
| `M02_LowConf_S04` | Single-Pass | 0.400 | 0.500 | 0.300 | 0.200 | 0.5327 | 0.5993 | 0.333 | 0.200 | 0.250 | 25.49 | 1.043 | 16.0 | 94.1% |
| `M03_MultiRes_960` | Multi-Res | 0.600 | 0.300 | 0.150 | 0.200 | 0.4987 | 0.5815 | 0.167 | 0.429 | 0.240 | 41.16 | 1.900 | 16.0 | 89.3% |
| `M03_MultiRes_1280` | Multi-Res | 0.800 | 0.400 | 0.200 | 0.200 | 0.7309 | **0.8266** | 0.389 | **0.700** | **0.500** | 65.10 | 2.715 | 16.0 | 84.7% |
| `M04_SAHI_t224_o20_c25` | Fixed-SAHI | 0.800 | 0.500 | 0.250 | 0.200 | 0.6909 | 0.6987 | **0.500** | 0.375 | 0.429 | 294.89 | 10.755 | 16.0 | 39.3% |
| `M04_SAHI_t480_o20_c25` | Fixed-SAHI | 0.800 | 0.400 | 0.200 | 0.200 | 0.7309 | 0.8260 | 0.278 | 0.556 | 0.370 | 50.43 | 2.181 | 16.0 | 87.7% |
| `M05_Adaptive_SAHI` | Adaptive | 0.600 | **0.600** | 0.300 | 0.200 | 0.6746 | 0.7469 | 0.444 | 0.320 | 0.372 | 299.72 | 11.849 | 16.0 | 33.2% |
| `M06_Hybrid_Fusion` | Hybrid | 0.800 | **0.600** | 0.300 | 0.200 | 0.6681 | 0.5912 | 0.444 | 0.320 | 0.372 | 327.23 | 13.255 | 16.0 | 25.2% |
| `M06_Hybrid_3Signal` | Hybrid | 0.600 | **0.600** | 0.300 | 0.200 | 0.8264 | 0.6062 | 0.444 | 0.320 | 0.372 | 367.84 | 15.150 | 16.0 | 14.5% |
| `M07_Cascade_B25` | Cascade | 0.800 | 0.500 | 0.300 | 0.200 | 0.6583 | 0.5741 | 0.444 | 0.364 | 0.400 | **25.70** | 3.889 | 16.0 | 78.1% |
| `M07_Cascade_B50` | Cascade | 0.600 | **0.600** | 0.300 | 0.200 | 0.6746 | 0.5878 | 0.444 | 0.333 | 0.381 | 104.94 | 6.957 | 16.0 | 60.8% |
| `M07_Cascade_B75` | Cascade | 0.600 | **0.600** | 0.300 | 0.200 | 0.6746 | 0.5786 | 0.444 | 0.333 | 0.381 | 320.46 | 9.941 | 16.0 | 43.9% |
| `M07_Cascade_B100` | Cascade | 0.600 | **0.600** | 0.300 | 0.200 | 0.6746 | 0.6028 | 0.444 | 0.320 | 0.372 | 323.92 | 12.886 | 16.0 | 27.3% |

*(Phân bố tile của `M05_Adaptive_SAHI`: `160`: 11 ảnh, `224`: 25 ảnh, `256`: 2 ảnh, `320`: 2 ảnh).*

---

## 3. Phân tích M07 Cost-Aware Cascade (Ngân sách 25% / 50% / 75% / 100%)

- **Stage 1 (`lowconf_005` + `S05`):** Dùng 1 forward pass duy nhất ở `640` (`conf=0.05`) để vừa lấy các box `conf >= 0.30` (`S05`), vừa lấy các box `0.05..0.30` chưa khớp (`M02_LowConf_Small`), tính điểm rủi ro `0.5*Rank(LowConf_Small) + 0.5*Rank(S05)`.
- **Pre-locked Exploration Quota:** Khóa cứng `20%` ngân sách Stage 2 cho các ảnh có `0` prediction ở `res_640` (tránh blind-spot khi ảnh có người nhỏ nhưng `res_640` không phát hiện box nào).
- **Kết quả theo ngân sách Stage 2:**
  - `B25` (10 ảnh Stage 2, gồm 2 ảnh exploration): giảm `78.1%` compute (`3.889s`, `p50 = 25.70 ms`), phục hồi `8/18` FN (`Rec F1 = 0.400`), `Yield@5 = 0.800`, `Yield@10 = 0.500`.
  - **`B50` (20 ảnh Stage 2, gồm 4 ảnh exploration):** đạt **`Yield@10 = 0.600`** (tìm thấy toàn bộ 6/6 ảnh FN trong Top-10!), phục hồi `8/18` FN (`Rec F1 = 0.381`), giảm `60.8%` compute (`6.957s`, `p50 = 104.94 ms`).
  - `B75` và `B100`: giữ nguyên `Yield@10 = 0.600` và `AP = 0.6746` như `B50`, nhưng tốn thêm `43%–85%` thời gian compute không cần thiết.

Biểu đồ trực quan: [yield_vs_budget.png](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/evidence/charts/yield_vs_budget.png).

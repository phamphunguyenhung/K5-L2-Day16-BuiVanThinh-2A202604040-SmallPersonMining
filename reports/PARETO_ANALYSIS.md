---
status: ACTIVE_SSOT
ttl: 30d
owner: A05-A06
created: 2026-11-30
expires: 2026-12-30
---

# Phân tích Biên Pareto & Đề xuất Đóng băng Phương pháp V2 (DEV)

Báo cáo phân tích biên hiệu quả tính toán – chất lượng (Pareto Frontier) trên tập DEV (40 ảnh) từ `reports/v2_dev_tournament.json`. Biểu đồ minh họa: [mining_pareto.png](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/evidence/charts/mining_pareto.png).

---

## 1. Biên Pareto trên DEV (Minimize Compute, Maximize Quality)

| Tiêu chí Pareto | Các phương pháp nằm trên Biên Pareto (Non-dominated) |
| :--- | :--- |
| **`total_s` vs `Yield@10`** | `M00_Random` (`0.00s`, `0.00`) → `M02_LowConf_Small` (`1.043s`, `0.50`) → `M07_Cascade_B50` (`6.957s`, `0.60`) |
| **`p50_ms` vs `Yield@10`** | `M00_Random` (`0.00ms`, `0.00`) → `M01_PersonDensity` (`24.04ms`, `0.40`) → `M02_LowConf_Small` (`25.49ms`, `0.50`) → `M07_Cascade_B50` (`104.94ms`, `0.60`) |
| **`total_s` vs `AP Ranking`** | `M00_Random` (`0.00s`, `0.1405`) → **`M02_LowConf_Small`** (`1.043s`, **`0.8690`**) |
| **`p50_ms` vs `AP Ranking`** | `M00_Random` (`0.00ms`, `0.1405`) → `M01_PersonDensity` (`24.04ms`, `0.4528`) → **`M02_LowConf_Small`** (`25.49ms`, **`0.8690`**) |

**Điểm nổi bật:**
- **Toàn bộ 11 cấu hình Fixed SAHI (`M04`), `M05_Adaptive_SAHI`, và `M06_Hybrid_*` đều bị thống trị (dominated)** trên cả hai trục `Yield@10` và `AP Ranking` bởi `M02_LowConf_Small` và `M07_Cascade_B50`!
- Lý do: `M02_LowConf_Small` chỉ cần **1 forward pass** (`1.043s` tổng, giảm `94.1%` compute so với Fixed SAHI `t160_o20_c25`), nhưng đạt **`AP Ranking = 0.8690`** và **`Yield@5 = 1.000`** (5/5 ảnh đầu đều có small-person FN).
- Nếu cần tối đa hóa `Yield@10` (`0.600` = thu hồi 6/6 ảnh FN trong Top-10) và phục hồi box (`FN Recovery Rate = 0.444`, `8/18` FN), **`M07_Cascade_B50`** đạt đúng chất lượng của `M05_Adaptive_SAHI` và `M06_Hybrid` nhưng nhanh hơn `1.7x–2.5x` (`6.957s`, giảm `60.8%` compute so với Fixed SAHI chuẩn).

---

## 2. Đề xuất Phương pháp Đóng băng cho Protocol V2 (Public Pool Freeze)

Tùy theo mục tiêu triển khai chính thức trên `public_pool`, đề xuất cấu hình đơn giản, không overfit (không tune trọng số phức tạp):

1. **Ứng viên Số 1 (Ưu tiên Tốc độ & Xếp hạng Mining — Pure Ranking): `M02_LowConf_Small`**
   - **Cơ chế:** Chạy 1 pass duy nhất ở `imgsz=640, conf=0.05`; lấy các box small-person (`0 < h < 32 px`) trong dải `0.05 <= conf < 0.30` chưa khớp với `conf >= 0.30` (`IoU < 0.50`), xếp hạng theo tổng confidence (`S02`).
   - **Ưu điểm:** Đơn giản tuyệt đối, `0` hyperparameter mới, `AP = 0.8690`, `Yield@5 = 1.000`, `p50 = 25.49 ms`, giảm **94.1%** compute.
2. **Ứng viên Số 2 (Ưu tiên Thu hồi FN tối đa + Tiết kiệm Compute — Two-Stage Cascade): `M07_Cascade_B50`**
   - **Cơ chế:** Stage 1 dùng `lowconf_005` + `S05` chọn top `50%` ảnh (gồm `20%` quota exploration cho ảnh 0-pred), Stage 2 chạy Adaptive SAHI (`tile ∈ {160..480}`, `o=0.20, c=0.25`).
   - **Ưu điểm:** Đạt `Yield@10 = 0.600` (100% ảnh FN vào Top-10) và `FN Recovery Rate = 0.444` ngang ngửa chạy Adaptive SAHI toàn bộ pool, nhưng tiết kiệm **60.8%** compute (`6.957s` vs `17.728s`).

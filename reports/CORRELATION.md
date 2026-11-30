---
status: ACTIVE_SSOT
ttl: 30d
owner: A06
created: 2026-11-30
expires: 2026-12-30
---

# Báo cáo Phân tích Tương quan & Đánh giá SAHI trên tập DEV (N = 40)

> **Quy tắc chống rò rỉ (Anti-Leakage):** Phân tích này **chỉ** sử dụng `data/dev/annotations_dev.json`, `artifacts/dev_yolo_preds.json`, `artifacts/dev_sahi_320.json` và `artifacts/dev_sahi_480.json`. Không đọc bất kỳ dữ liệu nào từ `private_gt/` hoặc `public_pool/`.

---

## 1. Tổng quan chỉ số trên tập DEV (N = 40 ảnh)

Cấu hình khớp hộp (matching):
- Ground Truth (GT): chỉ lấy `category_id == 1` (`person`) và `iscrowd == 0`.
- Full-image YOLO predictions: lọc `confidence >= 0.30`.
- Khớp 1-1 tham lam (greedy 1-to-1 matching) theo thứ tự `confidence` giảm dần với ngưỡng `IoU >= 0.50` trên **toàn bộ** GT `person` và YOLO `person`.
- Đối tượng nhỏ (`small person`): `0 < bbox_height < 32` px.

| Chỉ số tổng hợp trên DEV | Giá trị |
| :--- | ---: |
| Tổng số ảnh DEV | **40** |
| Số ảnh có GT `person` | **20** |
| Số ảnh có GT `small person` (`0 < h < 32` px) | **6** |
| Số ảnh có ít nhất 1 `missed_small_persons` (`FN >= 1`) | **6** |
| Tổng số GT `person` | **89** |
| Tổng số GT `small person` | **23** |
| Tổng số dự đoán YOLO `person` (`conf >= 0.30`) | **70** |
| Tổng số `missed_small_persons` (FN nhỏ) | **18** |
| Tỷ lệ bỏ sót người nhỏ tổng thể (`18 / 23`) | **78.26%** (`0.782609`) |

---

## 2. Kết quả Tương quan Hạng Spearman (`scipy.stats.spearmanr`, `nan_policy='omit'`)

| Cặp biến kiểm định | `n` hợp lệ | Spearman $\rho$ | $p$-value | Nhận xét |
| :--- | :---: | :---: | :---: | :--- |
| `gt_total_persons` vs `missed_small_persons` | 40 | **+0.5813** | `8.37e-05` | Tương quan dương mức trung bình–khá: ảnh đông người hơn thường có nhiều FN nhỏ hơn. |
| `median_person_height_px` vs `missed_small_persons` | 20 | **-0.7563** | `1.14e-04` | Tương quan âm mạnh: chiều cao trung vị GT càng nhỏ, số FN nhỏ càng tăng. |
| `median_person_height_px` vs `small_miss_rate` *(chỉ ảnh có `gt_small_persons > 0`)* | 6 | **+0.3947** | `0.4387` | Không có ý nghĩa thống kê ($p = 0.4387$, $n = 6$ quá nhỏ). |
| `yolo_detected_persons` vs `missed_small_persons` | 40 | **+0.4833** | `1.58e-03` | Tương quan dương mức trung bình: ảnh có nhiều người YOLO phát hiện được cũng hay chứa thêm người nhỏ bị sót. |
| `sahi_320_score` vs `missed_small_persons` | 40 | **+0.7284** | `9.92e-08` | Tương quan dương mạnh với điểm mining SAHI-320. |
| `sahi_480_score` vs `missed_small_persons` | 40 | **+0.8260** | `5.34e-11` | Tương quan dương rất mạnh với điểm mining SAHI-480. |

*Hình ảnh minh họa:* [dev_scatter_plots.png](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/figures/dev_scatter_plots.png) và [dev_correlation_matrix.png](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/figures/dev_correlation_matrix.png).

---

## 3. So sánh SAHI-320 vs SAHI-480 ở mức ảnh (Image-level Mining)

Bài toán phân loại mức ảnh: phát hiện ảnh có `missed_small_persons >= 1` (6 ảnh dương tính trên DEV) bằng điều kiện `disagreement_count >= 1`.

| Chỉ số | SAHI-320 | SAHI-480 |
| :--- | :---: | :---: |
| Số ảnh được gắn cờ (`flagged_images`) | 5 | 4 |
| TP / FP / FN / TN | 4 / 1 / 2 / 33 | 4 / 0 / 2 / 34 |
| **Precision** | 0.8000 (4/5) | **1.0000 (4/4)** |
| **Recall** | 0.6667 (4/6) | 0.6667 (4/6) |
| **F1-score** | 0.7273 | **0.8000** |
| **FN Box Yield** (`captured_fn_boxes / 18`) | 88.89% (16/18) | 88.89% (16/18) |
| Mean score trên ảnh dương tính (`FN >= 1`) | 0.7386 | 0.5655 |
| Mean score trên ảnh âm tính (`FN == 0`) | 0.0176 | 0.0000 |

### Chi tiết 7 ảnh đáng chú ý trên DEV (`gt_small_persons > 0` hoặc được SAHI gắn cờ)

| `image_id` | `gt_total` | `gt_small` | `median_h (px)` | `yolo_det` | `missed_small` | `small_miss_rate` | `sahi_320_score` (cand) | `sahi_480_score` (cand) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `44590` | 12 | 1 | 53.98 | 8 | 1 | 1.000 | 0.6112 (1) | 0.3109 (1) |
| `74646` | 10 | 8 | 12.80 | 4 | 6 | 0.750 | 0.6683 (1) | 1.5763 (4) |
| `110042` | 5 | 0 | 66.43 | 5 | 0 | NaN | 0.5997 (1) *(FP)* | 0.0000 (0) |
| `252716` | 3 | 2 | 17.38 | 1 | 2 | 1.000 | 0.5119 (1) | 0.2614 (1) |
| `374545` | 13 | 9 | 26.10 | 3 | 7 | 0.778 | 2.6400 (7) | 1.2444 (3) |
| `385190` | 3 | 1 | 48.86 | 2 | 1 | 1.000 | 0.0000 (0) *(FN)* | 0.0000 (0) *(FN)* |
| `411754` | 5 | 2 | 41.44 | 5 | 1 | 0.500 | 0.0000 (0) *(FN)* | 0.0000 (0) *(FN)* |

Nhận xét:
- Cả SAHI-320 và SAHI-480 đều bắt được **4/6 ảnh dương tính** và thu hồi được **16/18 hộp FN nhỏ (88.89%)**; 2 ảnh bị sót (`385190` và `411754`) mỗi ảnh chỉ có 1 FN nhỏ.
- **SAHI-480** đạt **Precision = 1.00** (0 báo động giả), **F1 = 0.80**, và tương quan Spearman với `missed_small_persons` cao hơn (**0.8260** so với **0.7284** của SAHI-320), đồng thời ít tile hơn (ví dụ 4 tiles thay vì 9 tiles ở ảnh ~640px). SAHI-320 có 1 báo động giả ở ảnh `110042` (`gt_small = 0`).

---

## 4. Lưu ý & Giới hạn diễn giải (Explicit Caveats)

1. **Cỡ mẫu nhỏ ($N = 40$, chỉ 6 ảnh có `gt_small_persons > 0`):** Kết quả trên DEV chỉ mang tính **khám phá (exploratory)**, không nên suy diễn quá mức hoặc tinh chỉnh ngưỡng quá khít (overfit) vào 6 ảnh dương tính này.
2. **Tương quan không đồng nghĩa nhân quả (Correlation $\neq$ Causation):** Các hệ số Spearman $\rho$ phản ánh xu hướng đồng biến/nghịch biến trên tập DEV, không chứng minh quan hệ nhân quả trực tiếp.
3. **Không thể dùng biến GT trên tập POOL:** `gt_total_persons` và `median_person_height_px` là các biến trích từ Ground Truth — **tuyệt đối không có trên `public_pool/`**. Khi triển khai mining trên `public_pool/`, chỉ được phép dùng các tín hiệu không cần nhãn (như `sahi_480_score` / `sahi_320_score` hoặc `yolo_detected_persons`).

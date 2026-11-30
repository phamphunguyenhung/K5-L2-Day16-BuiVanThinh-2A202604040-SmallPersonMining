---
status: ACTIVE_SSOT
ttl: 14d
owner: phamphunguyenhung
created: 2026-11-30
expires: 2026-12-14
---

# KẾT QUẢ THỰC NGHIỆM — DAY 16 LAB A (TEAM T048)

Báo cáo này tổng hợp kết quả kiểm định cuối cùng trên tập **POOL (N = 160 ảnh)** sau khi đã khóa cứng giao thức thực nghiệm (`docs/PROTOCOL.md`) và hai danh sách lựa chọn (`artifacts/baseline_locked.csv`, `artifacts/proposed_locked.csv`) tại commit Git `783aabb` trước khi mở `private_gt/annotations_pool.json`.

---

## 1. Bảng So sánh Tổng hợp (Baseline vs Proposed, K = 30)

| Chỉ số đánh giá | Baseline (Random, `seed=16`) | Proposed (SAHI-480 + Tie-breaker) | Chênh lệch (Proposed − Baseline) |
| :--- | :---: | :---: | :---: |
| **Số ảnh được chọn (`selected`)** | 30 | 30 | 0 |
| **Số ảnh có lỗi bỏ sót người nhỏ (`verified_true`)** | 4 | 13 | **+9 ảnh** |
| **Số ảnh không có lỗi bỏ sót (`verified_false`)** | 26 | 17 | −9 ảnh |
| **Tỷ lệ phát hiện lỗi (`yield`)** | **13.33%** (`4/30`) | **43.33%** (`13/30`) | **+30.00 pp** (gấp 3.25×) |
| **Tổng số người nhỏ bị bỏ sót (`total_missed_small_persons`)** | 22 | 54 | **+32 người nhỏ** (gấp 2.45×) |

- **Tổng số ảnh duy nhất trong hợp hai danh sách (Union):** `53` ảnh (`30 + 30 − 7` ảnh trùng lặp).
- **Quy tắc xác minh:** Khớp tham lam 1-1 (`IoU >= 0.50`, sắp xếp theo `confidence` giảm dần) giữa toàn bộ ground-truth `person` hợp lệ (`category_id == 1`, `iscrowd == 0`) và toàn bộ dự đoán `yolo26n-seg.pt` (`conf >= 0.30`). Một ảnh được gán `verified = true` khi có ít nhất 1 `gt_person` thỏa `0 < height < 32` px không được khớp 1-1.

---

## 2. Phân tích Cơ chế Đóng góp của Proposed

Phương pháp **Proposed** kết hợp hai tầng tín hiệu đã được hiệu chỉnh trước trên DEV (`reports/dev_correlation.json`):

1. **Tầng 1 — Khai thác bất đồng SAHI-480 (`sahi_score > 0`, Rank 1–11):**
   - Trong 11 ảnh có `sahi_score > 0`, có **7/11 ảnh (`63.64%`)** được xác minh có người nhỏ bị bỏ sót, đóng góp **36 / 54** (`66.67%`) tổng số đối tượng người nhỏ bị bỏ sót của Proposed.
2. **Tầng 2 — Phá vỡ đồng hạng bằng `yolo_person_count` giảm dần (`sahi_score == 0`, Rank 12–30):**
   - Trong 19 ảnh còn lại khi `sahi_score == 0`, có **6/19 ảnh (`31.58%`)** được xác minh có người nhỏ bị bỏ sót, đóng góp thêm **18** người nhỏ bị bỏ sót (vẫn cao hơn mức nền ngẫu nhiên `13.33%` của Baseline).

---

## 3. Tệp Bằng chứng & Truy xuất

- **Kịch bản kiểm định:** `src/verify.py`
- **Bảng bằng chứng từng mẫu (`selected=60` dòng):** `evidence/selected.csv` (`method,rank,sample_id,verified,reference`)
- **Chi tiết từng ảnh trong tập hợp (`53` ảnh):** `artifacts/pool_verification_details.json`
- **Tóm tắt số liệu máy đọc được:** `reports/verification_summary.json`
- **Báo cáo kiểm toán chống rò rỉ dữ liệu:** `reports/DATA_LEAKAGE_AUDIT.md`

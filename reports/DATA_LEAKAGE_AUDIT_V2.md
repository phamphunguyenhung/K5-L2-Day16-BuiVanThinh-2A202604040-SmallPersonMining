---
status: ACTIVE_SSOT
ttl: permanent
owner: A09
created: 2026-11-30
expires: never
---

# KIỂM TOÁN CHỐNG RÒ RỈ DỮ LIỆU V2 (`DATA_LEAKAGE_AUDIT_V2`) — TEAM T048

> **Tóm tắt trạng thái:** Nhánh `main` (**Protocol V1**, commit `2caafa7`) đã hoàn tất mở nhãn `private_gt/annotations_pool.json` sau khi khóa SHA-256 và lưu trữ kết quả tại `reports/EXPERIMENT_HISTORY.md`. Nhánh `research/protocol-v2` (**Protocol V2**) tuân thủ nghiêm ngặt chế độ **DEV-only** (`data/dev/`, 40 ảnh) và **cấm tuyệt đối tái sử dụng V1 POOL** để chọn thuật toán hay tinh chỉnh tham số.

---

## 1. Bảng So sánh Cách ly Dữ liệu: Protocol V1 (`main`) vs Protocol V2 (`research/protocol-v2`)

| Tiêu chí kiểm toán | Protocol V1 (`main`) | Protocol V2 (`research/protocol-v2`) |
| :--- | :--- | :--- |
| **Mốc Git tham chiếu** | Khóa danh sách: `783aabb` · Hoàn tất V1: `2caafa7` | Phát triển trên nhánh `research/protocol-v2` (tách từ `2caafa7`) |
| **Tập DEV (40 ảnh)** | Dùng để đo tương quan Spearman và chọn `SAHI-480` | **Vùng thử nghiệm DUY NHẤT** cho toàn bộ benchmark GPU, matching, recovery & ablation |
| **Tập V1 POOL (160 ảnh, `private_gt/annotations_pool.json`)** | Đã khóa SHA-256 trước khi mở, chấm điểm tại `src/verify.py` (`4/30` vs `13/30`) | **ĐÃ ĐÓNG BĂNG LỊCH SỬ — CẤM TÁI SỬ DỤNG** để tuyển chọn phương pháp hay tinh chỉnh tham số |
| **Hàng rào mã nguồn chống truy cập nhầm** | `src/select.py` chỉ đọc `public_pool/metadata.json` | `src/benchmarks/dev_gpu_benchmarks.py` tích hợp `assert_dev_only()` (ném `PermissionError` nếu chạm `public_pool` hoặc `private_gt`) |
| **Kiểm soát chéo phiên bản (V1 → V2)** | Kiểm tra trùng nội bộ DEV vs POOL (`0` trùng) | `src/protocol/dataset_contract.py` chạy `cross_version_overlap` đối chiếu 4 lớp (`image_id`, `file_name`, `sha256`, `pHash`) với `data/selected_200_meta.json` |
| **Trạng thái POOL mới của V2** | Đã hoàn thành V1 | **PENDING (`BLOCKED`)** — Đang chờ **Bùi Văn Thịnh** hoàn thiện bộ dữ liệu độc lập mới và vượt qua **9/9 cổng Data Quality Gate** |

---

## 2. Xác nhận Lưu trữ Minh bạch Lịch sử V1

- Toàn bộ quy trình khóa SHA-256 của V1 (commit `783aabb`, file `artifacts/selection_hashes.json`), kết quả đối chứng trên 160 ảnh V1 POOL (`Baseline 13.33%` vs `Proposed 43.33%`), và bằng chứng audit V1 đã được lưu trữ đầy đủ tại:
  - [reports/DATA_LEAKAGE_AUDIT.md](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/DATA_LEAKAGE_AUDIT.md)
  - [reports/EXPERIMENT_HISTORY.md](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/EXPERIMENT_HISTORY.md)
- Nhóm thừa nhận trung thực rằng `private_gt/annotations_pool.json` của V1 **đã được mở** ở cuối V1, do đó bất kỳ thử nghiệm V2 nào trên 160 ảnh V1 POOL đều **không được công nhận** là kiểm định độc lập (Non-Reusable Test Set Rule).

---

## 3. Bằng chứng Cách ly Thực thi trên `research/protocol-v2`

1. **Bảo vệ cứng trong code benchmark (`src/benchmarks/dev_gpu_benchmarks.py`):**
   - Hàm `assert_dev_only(images_dir)` kiểm tra đường dẫn tuyệt đối trước khi nạp ảnh: nếu chứa `"public_pool"` hoặc `"private_gt"`, hoặc không kết thúc bằng `"data/dev/images"`, chương trình lập tức dừng với `PermissionError("ANTI-LEAKAGE VIOLATION")`.
   - Tất cả 15 tệp kết quả benchmark GPU trong `artifacts/v2_dev_*.json` và `artifacts/v2_dev_benchmark_timings.json` đều ghi rõ `"images_dir": "data\\dev\\images"`, `"num_images": 40`.
2. **Bảo vệ cổng dữ liệu đầu vào (`src/protocol/dataset_contract.py` & `reports/DATASET_ACCEPTANCE_V2.md`):**
   - Kiểm tra `public_pool_zero_gt_leakage` xác nhận thư mục `public_pool/` có **0 tệp chứa từ khóa nhãn** và **0 khóa JSON nhạy cảm** (`annotations`, `gt_boxes`, `ground_truth`, `small_person_count`, `iscrowd`, `gt_count`, `fn_count`).
   - Kiểm tra `cross_version_overlap` đối chiếu bộ V1 hiện tại với `data/selected_200_meta.json` đã chủ động chặn toàn bộ `200` ảnh V1 (`overlap_count=400` khóa định danh), chứng minh bộ dữ liệu mới của Thịnh bắt buộc phải độc lập 100% mới qua được cổng kiểm duyệt.
3. **Kiểm định đơn vị tự động (`25/25` tests PASS):**
   - Chạy `tests/test_dataset_contract_v2.py`, `tests/test_matching_v2.py`, `tests/test_metrics_v2.py` xác nhận toàn bộ các kịch bản kiểm tra trùng lặp, rò rỉ khóa JSON trong `public_pool`, khớp nhãn `match_all_persons_before_height_filter`, và tính toán metric đều hoạt động chính xác mà không chạm tới `private_gt/`.

---

## 4. Điều kiện Mở khóa Chạy V2 POOL (Khi Có Dữ liệu Mới của Thịnh)

V2 POOL chỉ được phép mở nhãn kiểm định **1 lần duy nhất** sau khi hoàn tất đủ 4 chốt chặn:
1. **Chốt 1 (Quality Gate):** Bộ dữ liệu mới của Thịnh vượt qua **9/9 checks** của `run_data_quality_gate(...)` (`0` trùng với V1, `0` trùng DEV–POOL, `coverage >= 0.20`, `concentration <= 0.35`, `public_pool` sạch GT).
2. **Chốt 2 (DEV Tournament Freeze):** Toàn bộ ứng viên `M00..M07` được so sánh xong trên DEV, chọn **duy nhất 1 cấu hình thắng cuộc** cùng danh sách đề xuất ghi vào `configs/protocol_v2.yaml` và commit đóng băng.
3. **Chốt 3 (SHA-256 Lock):** Lưu mã băm SHA-256 của danh sách Top-`K` trên POOL mới (cả `M00` Baseline và phương pháp V2 đề xuất) vào `artifacts/` trước khi chạm nhãn kiểm định mới.
4. **Chốt 4 (Single-Pass Audit):** Chạy script kiểm định tự động xác nhận khớp SHA-256 rồi mới đọc nhãn POOL mới để xuất báo cáo V2 cuối cùng.

---
status: ACTIVE_SSOT
ttl: permanent
owner: A10
created: 2026-11-30
expires: never
---

# BÁO CÁO KIỂM ĐỊNH KHOA HỌC ĐỘC LẬP — PROTOCOL V2 (A10 INDEPENDENT QC)

- **Nhóm:** T048 — Day 16 Lab A (`research/protocol-v2`)
- **Người kiểm định:** A10 (Independent Scientific QC Reviewer)
- **Ngày kiểm định:** 2026-11-30
- **Phạm vi:** Toàn bộ test suite, tính toàn vẹn V1, đầy đủ artifact/biểu đồ Protocol V2, chống rò rỉ dữ liệu (`private_gt`), tính nhất quán đơn vị metric trên DEV, và danh mục bàn giao còn lại.

---

## 1. Kết luận tổng quan (QC Verdict)

> **PASS (Đạt chuẩn khoa học trên DEV & Pipeline — Chờ bàn giao dữ liệu V2 độc lập + CVAT human review để mở khóa đánh giá POOL).**

Mọi kiểm thử tự động, kiểm tra chống rò rỉ dữ liệu, đối soát đơn vị metric và kiểm tra nguyên trạng V1 đều **PASS 100%**. Không phát hiện bất kỳ sai lệch số liệu hay rò rỉ `private_gt/annotations_pool.json` nào trong các script benchmark DEV.

---

## 2. Chi tiết các hạng mục kiểm định

### 2.1. Toàn bộ bộ kiểm thử tự động (`unittest`)
- **Lệnh thực thi:**
  `D:\07-Competitions-Hackathons\vinai20k\.venv_gpu\Scripts\python.exe -m unittest discover -s tests -v`
- **Kết quả:** **Ran 38 tests in 2.407s — OK (38/38 PASS, 0 failed, 0 skipped)**
  - `test_cvat_export`: 8 tests PASS
  - `test_dataset_contract_v2`: 7 tests PASS
  - `test_matching_v2`: 12 tests PASS
  - `test_methods_v2`: 5 tests PASS
  - `test_metrics_v2`: 6 tests PASS

### 2.2. Tính nguyên trạng của Protocol V1
Kiểm tra trực tiếp bằng `git diff --stat HEAD -- submission.json data_manifest.csv evidence/selected.csv` và đọc file:
- `submission.json`: Nguyên vẹn, không bị chỉnh sửa (`schema`: `"day16-codex-v1"`, `group_id`: `"T048"`, `track`: `"A"`, `status`: `"partial"`, `pool`: `"coco-2017-val-pool-160"`, `k`: `30`). **PASS**
- `data_manifest.csv`: Nguyên vẹn, **201 dòng** (200 dòng dữ liệu + 1 dòng header). **PASS**
- `evidence/selected.csv`: Nguyên vẹn, **61 dòng** (60 dòng dữ liệu + 1 dòng header). **PASS**

### 2.3. Kiểm tra đầy đủ Artifact & Biểu đồ Protocol V2
Tất cả 17 file tài liệu/cấu hình/biểu đồ chính và 10 ảnh minh họa `matching_cases` đều tồn tại và khác rỗng (`> 0` bytes):

| Nhóm | Tệp | Kích thước (bytes) | Trạng thái |
| :--- | :--- | ---: | :--- |
| Config | `configs/protocol_v2.yaml` | 1,712 | PASS |
| Docs | `docs/PROTOCOL_V2.md` | 13,234 | PASS |
| Docs | `docs/RESEARCH_STORY.md` | 11,438 | PASS |
| Docs | `docs/METRIC_DICTIONARY.md` | 7,205 | PASS |
| Docs | `docs/TECHNICAL_RESEARCH_V2.md` | 26,137 | PASS |
| Docs | `docs/EXPERIMENT_DESIGN.md` | 9,291 | PASS |
| Docs | `docs/BEGINNER_EXPLANATION.md` | 10,886 | PASS |
| Reports | `reports/EXPERIMENT_HISTORY.md` | 11,505 | PASS |
| Reports | `reports/DATA_LEAKAGE_AUDIT_V2.md` | 6,160 | PASS |
| Reports | `reports/DEV_METHOD_TOURNAMENT.md` | 6,083 | PASS |
| Reports | `reports/SAHI_SENSITIVITY.md` | 5,618 | PASS |
| Reports | `reports/PARETO_ANALYSIS.md` | 3,478 | PASS |
| Reports | `reports/STATISTICAL_ROBUSTNESS.md` | 7,671 | PASS |
| Reports | `reports/DATASET_ACCEPTANCE_V2.md` | 9,378 | PASS |
| Charts | `evidence/charts/mining_pareto.png` | 184,020 | PASS |
| Charts | `evidence/charts/yield_vs_budget.png` | 154,374 | PASS |
| Charts | `evidence/charts/height_bin_fn_rate.png` | 102,321 | PASS |

Thư mục `evidence/charts/matching_cases/` có đủ **10/10 PNG** (`case_01_two_close_persons.png` đến `case_10_invalid_bbox.png`, kích thước từ 31,071 đến 41,101 bytes). **PASS**

### 2.4. Kiểm toán chống rò rỉ dữ liệu (`private_gt/annotations_pool.json`)
Kiểm tra mã nguồn của 4 module cốt lõi:
- `src/methods/tournament.py` (dòng 71, 73): Chỉ chứa guard từ chối đường dẫn có `"public_pool"` hoặc `"private_gt"`.
- `src/benchmarks/dev_gpu_benchmarks.py` (dòng 52): Chỉ chứa guard từ chối đường dẫn có `"public_pool"` hoặc `"private_gt"`.
- `src/benchmarks/robustness.py` (dòng 9, 53, 55): Chỉ chứa docstring và guard từ chối `"public_pool"` / `"private_gt"`.
- `src/protocol/dataset_contract.py` (dòng 50): Chỉ tham chiếu `"private_gt"` trong danh sách kiểm tra hợp đồng dữ liệu.

Không có bất kỳ script DEV benchmarking nào đọc `private_gt/annotations_pool.json`. Ngoài ra `test_anti_leakage_guard` trong `tests/test_methods_v2.py` xác nhận cơ chế chặn hoạt động đúng. **PASS**

### 2.5. Kiểm tra tính nhất quán đơn vị Metric (Image-level vs Object-level)
Đối soát giữa `reports/v2_dev_tournament.json` và `reports/v2_dev_robustness.json`:
- **Phạm vi DEV:** `num_images = 40`, số ảnh có ít nhất 1 small-person FN (`fn_images`) = **6** (`base_rate = 0.15`), tổng số small-person GT (`small_person_total`) = **23**, TP = **5**, FN (`small_person_fn`) = **18**.
- **Đơn vị Image-level (`Yield@K`):** Trên cả 24 phương pháp trong `v2_dev_tournament.json`, `yield_at_5` nằm trong `[0.0, 1.0]` và `yield_at_30` nằm trong `[0.0, 0.2]` (tối đa `6/30 = 0.2`), phản ánh đúng tỷ lệ ảnh dương tính ở mức ảnh. Trong `v2_dev_robustness.json`, `image_level_bootstrap` (`n_resamples = 1000`, `seed = 16`) cũng tính `yield_at_10` và `spearman_rho` ở cấp độ ảnh (`leave_one_positive_image_out` gồm 7 mục tương ứng).
- **Đơn vị Object-level (`fn_recovery_rate`):** Trên toàn bộ 24 phương pháp trong `v2_dev_tournament.json`, `fn_recovery_rate == recovered_fn_small / 18.0` chính xác tuyệt đối (sai số `< 1e-9`). Ví dụ: `M02_LowConf_Small` có `recovered_fn_small = 6` -> `6/18 = 0.3333333333333333`; `M04_SAHI_t160_o20_c15` có `recovered_fn_small = 10` -> `10/18 = 0.5555555555555556`.
- **So sánh matching policy (`greedy_conf` vs `hungarian`):** Cả hai cho `total_valid_gt = 89`, `tp = 54`, `fp = 16`, `fn = 35`, `small_total = 23`, `small_tp = 5`, `small_fn = 18`, `images_with_small_fn = 6`, nhất quán hoàn toàn với `baseline_res_640` trong `v2_dev_tournament.json`. **PASS**

---

## 3. Hạng mục bàn giao còn lại (Pending Handoff Items)

1. **Bộ dữ liệu V2 độc lập từ Thịnh:** Chờ nhận bộ ảnh V2 mới hoàn toàn độc lập (không trùng với 200 ảnh V1) và chạy cổng kiểm định `src/protocol/dataset_contract.py` để xác nhận đạt chuẩn trước khi đánh giá.
2. **Đánh giá thủ công trên CVAT từ Bảo (Human Review):** Chờ Bảo hoàn tất review các ca lỗi / small-person FN trên CVAT theo bundle đã xuất để đối chiếu chất lượng gán nhãn thực tế trước khi khóa kết quả cuối cùng.

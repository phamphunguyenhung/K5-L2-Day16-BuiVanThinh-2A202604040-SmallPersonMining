---
status: ACTIVE_SSOT
ttl: permanent
owner: A09
created: 2026-11-30
expires: never
---

# BÁO CÁO NGHIỆM THU & CỔNG CHẤT LƯỢNG DỮ LIỆU V2 (`DATASET_ACCEPTANCE_V2`) — TEAM T048

> **Mục đích:** Ghi nhận kết quả chạy thực nghiệm **Data Quality Gate** (`src/protocol/dataset_contract.py`) trên bộ dữ liệu hiện tại (`data_manifest.csv` + `data/dev/annotations_dev.json` + `public_pool/metadata.json`, **tuyệt đối không đọc `private_gt/`**), đồng thời làm **chuẩn nghiệm thu bắt buộc** cho bộ dữ liệu độc lập mới do **Bùi Văn Thịnh** chuẩn bị trước khi chạy đánh giá V2 POOL.

---

## 1. Phạm vi Kiểm tra & Quy tắc Chống Rò rỉ

- **Công cụ thực thi:** `src.protocol.dataset_contract.run_data_quality_gate` (Python: `D:\07-Competitions-Hackathons\vinai20k\.venv_gpu\Scripts\python.exe`).
- **Đầu vào đã đọc (tuân thủ Anti-Leakage V2):**
  1. `data_manifest.csv` (`200` dòng: `40 dev` + `160 pool`).
  2. `data/dev/annotations_dev.json` (`40` ảnh DEV, `257` annotation).
  3. `public_pool/metadata.json` (`160` ảnh POOL chỉ gồm `image_id`, `file_name`, `width`, `height`, `sha256`, `phash`).
  4. `data/selected_200_meta.json` (dữ liệu định danh V1 dùng để chặn trùng lặp phiên bản V1 → V2).
- **Tệp bị cách ly hoàn toàn:** `private_gt/annotations_pool.json` **không được mở, đọc hay tham chiếu** trong toàn bộ quá trình kiểm tra.
- **Lưu ý ánh xạ lược đồ (`data_manifest.csv` → `DatasetRecord`):**
  - Bảng `data_manifest.csv` theo mẫu đề A của BTC dùng các tên cột `source_item_id`, `role`, `checksum` (`sha256:...`), còn hàm `load_manifest()` trong `dataset_contract.py` kỳ vọng `image_id`, `file_name`, `split`, `sha256`.
  - Khi kiểm tra manifest mới của Thịnh, có thể xuất trực tiếp các cột chuẩn hoặc ánh xạ `source_item_id → image_id`, `role → split`, `checksum → sha256`, kèm `file_name` và `file_path` trước khi gọi `run_data_quality_gate(...)`.

---

## 2. Kết quả Chạy Data Quality Gate trên Bộ Dữ liệu V1 Hiện tại

Để kiểm chứng cả **tính toàn vẹn tệp/bản quyền** lẫn **hiệu lực chặn tái sử dụng V1 của cổng V2**, nhóm chạy 2 cấu hình:
- **Lần chạy A (Cổng V2 đầy đủ — `QualityGateConfig` mặc định với `v1_meta_path = data/selected_200_meta.json`):** Kiểm tra như thể dữ liệu hiện tại được nộp làm ứng viên V2.
- **Lần chạy B (Kiểm tra nội tại — `v1_meta_path = None`):** Kiểm tra chất lượng nội bộ của chính 200 ảnh hiện tại khi bỏ qua đối chiếu V1.

### Bảng Kết quả 9 Hạng mục Cổng Chất lượng (`checks_run = 9`)

| # | Hạng mục kiểm tra (`CheckResult.name`) | Ngưỡng chuẩn Protocol V2 (`configs/protocol_v2.yaml`) | Kết quả thực đo trên bộ V1 | Lần A (Strict V2) | Lần B (`v1_meta=None`) | Giải thích |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **1** | `image_count` | `total=200` (`dev=40`, `pool=160`) | `total=200` (`dev=40`, `pool=160`) | **PASS** | **PASS** | Đủ 200 ảnh đúng tỷ lệ split. |
| **2** | `missing_files` | `0` tệp thiếu trên đĩa | `0` missing (`data/dev/images` + `public_pool/images`) | **PASS** | **PASS** | 200/200 ảnh tồn tại vật lý. |
| **3** | `pil_integrity_and_dimensions` | `0` ảnh hỏng, `0` sai kích thước | `corrupt=0`, `dimension_mismatch=0` | **PASS** | **PASS** | Đọc PIL `verify()` + `load()` và khớp 100% `(width, height)`. |
| **4** | `rights_status` | Không chứa `restricted/unknown/rejected/violation/copyright_claimed` | `0` lỗi (`200/200` là `allowed`) | **PASS** | **PASS** | Đầy đủ bản quyền học thuật/chia sẻ. |
| **5** | `duplicate_rate` | `dup_rate <= 0.0` (SHA-256 & `pHash` Hamming `<= 4`) | `0.0000` (`exact=0`, `near=0`) | **PASS** | **PASS** | Không có ảnh trùng lặp nội bộ. |
| **6** | `cross_split_overlap` | `0` trùng lặp giữa DEV và POOL | `cross_split_overlaps=0` | **PASS** | **PASS** | Tách DEV và POOL sạch hoàn toàn. |
| **7** | `cross_version_overlap` | `0` trùng lặp với `data/selected_200_meta.json` (V1) | `overlap_count=400` (`200` `image_id` + `200` `file_name`/`sha256`/`phash`, Hamming `0`) | **FAIL** | *(Skipped)* | **Đúng kỳ vọng:** Cổng V2 đã tự động bắt và chặn 100% dữ liệu V1 tái sử dụng. |
| **8** | `dev_small_person_coverage_and_concentration` | `coverage >= 0.20` và `concentration <= 0.35` | `coverage=0.150` (`6/40` ảnh), `concentration=0.391` (`9/23` box ở 1 ảnh) | **FAIL** | **FAIL** | **Phát hiện quan trọng:** Tập DEV V1 quá thưa ảnh dương tính (`15% < 20%`) và bị lệch tập trung vào 1 ảnh (`39.1% > 35%`). |
| **9** | `public_pool_zero_gt_leakage` | `0` file/key chứa GT trong `public_pool/` | `suspicious_files=[]`, `leaked_json_keys={}` | **PASS** | **PASS** | Thư mục `public_pool/` sạch 100%, không lộ nhãn. |

> **Kết luận trên bộ hiện tại:** Lần A đạt **7/9 PASS, 2/9 FAIL** (chặn đúng 2 điểm yếu cần khắc phục từ V1 sang V2: **chống dùng lại V1** và **nâng chất lượng phân bố tập DEV**). Toàn bộ 25 unit tests nền tảng của V2 (`tests/test_dataset_contract_v2.py`, `tests/test_matching_v2.py`, `tests/test_metrics_v2.py`) đều đạt **25/25 PASS**.

---

## 3. Phân tích Ý nghĩa của Hạng mục #8 (Tại sao V2 siết Coverage & Concentration?)

Từ số liệu thực đo trên `data/dev/annotations_dev.json`:
- Tổng số ảnh DEV: **`40`** ảnh, nhưng chỉ có **`6` ảnh** chứa ít nhất 1 `small_person` (`0 < h < 32` px) → `coverage = 6 / 40 = 0.150` (**thấp hơn ngưỡng `0.20` của V2**).
- Tổng số hộp `small_person` trên DEV: **`23`** hộp, nhưng riêng một ảnh đã chiếm tới **`9` hộp** → `concentration_ratio = 9 / 23 = 0.3913` (**vượt ngưỡng tối đa `0.35` của V2**).
- **Hệ quả:** Nếu tinh chỉnh tham số trên một tập DEV ít ảnh dương tính và phụ thuộc nặng vào 1 cảnh đông người, kết quả dễ bị dao động mạnh (high variance). Do đó, bộ dữ liệu V2 mới của **Bùi Văn Thịnh** bắt buộc phải đảm bảo có ít nhất **`>= 20%` ảnh DEV chứa người nhỏ** (ví dụ `>= 8/40` ảnh nếu DEV có 40 ảnh) và **không có 1 ảnh đơn lẻ nào gánh quá `35%` tổng số hộp người nhỏ**.

---

## 4. Quy trình Nghiệm thu Bộ Dữ liệu Mới của Thịnh (Trước khi Chạy V2 POOL)

Khi **Bùi Văn Thịnh** thu thập và đóng gói xong bộ dữ liệu V2 độc lập (ví dụ `data_v2/`), dữ liệu **chỉ được phép đưa vào giải đấu V2 POOL** sau khi vượt qua **9/9 cổng PASS** theo quy trình sau:

1. **Chuẩn bị gói dữ liệu V2:**
   - Tách rõ `data_v2/dev/images/` + `data_v2/dev/annotations_dev.json` (cho phép mở nhãn để kiểm tra chất lượng) và `data_v2/public_pool/images/` + `data_v2/public_pool/metadata.json` (tuyệt đối không chứa bất kỳ khóa GT nào: `annotations`, `gt_boxes`, `ground_truth`, `small_person_count`, `iscrowd`, `gt_count`, `fn_count`).
   - Lưu nhãn POOL riêng vào vùng cách ly (`private_gt_v2/`, thêm vào `.gitignore`), **không mở trong suốt quá trình chuẩn bị và chạy xếp hạng**.
   - Điền đầy đủ `data_manifest_v2.csv` (kiểm tra `rights_status = allowed` cho 100% mẫu, `group_id` cảnh quay nếu có).
2. **Chạy lệnh kiểm định tự động Data Quality Gate:**

```powershell
D:\07-Competitions-Hackathons\vinai20k\.venv_gpu\Scripts\python.exe -c "
from pathlib import Path
from src.protocol.dataset_contract import QualityGateConfig, run_data_quality_gate

cfg = QualityGateConfig(
    expected_total_images=200,      # Cập nhật nếu quy mô mới khác 200 (vd: 300)
    expected_dev_count=40,          # Cập nhật theo số ảnh DEV thực tế
    expected_pool_count=160,        # Cập nhật theo số ảnh POOL thực tế
    v1_meta_path=Path('data/selected_200_meta.json'),
    public_pool_dir=Path('data_v2/public_pool'),
    phash_hamming_threshold=4,
    max_duplicate_rate=0.0,
    max_cross_split_overlap=0,
    max_cross_version_overlap=0,
    min_dev_small_person_coverage=0.20,
    max_dev_concentration_ratio=0.35,
)
res = run_data_quality_gate(
    manifest='data_manifest_v2.csv',
    image_root='data_v2',
    dev_annotations='data_v2/dev/annotations_dev.json',
    config=cfg,
)
assert res.passed, res.errors
print('V2 DATA QUALITY GATE PASSED:', res.summary)
"
```

3. **Điều kiện Nghiệm thu Cứng (Hard Acceptance Criteria):**
   - `res.passed == True` (**9/9 checks PASS**, `0` errors).
   - `cross_version_overlap == 0` (không dính bất kỳ ảnh nào thuộc 200 ảnh V1 về cả `image_id`, `file_name`, `sha256`, lẫn `pHash` Hamming `<= 4`).
   - `public_pool_zero_gt_leakage == True` (`0` tệp tên nghi ngờ `annotation`/`gt`, `0` khóa JSON nhạy cảm).
   - Commit kết quả kiểm định vào báo cáo mới và **khóa danh sách Top-`K` bằng SHA-256 trước khi mở `private_gt_v2/` một lần duy nhất**.

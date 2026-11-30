---
status: ACTIVE_SSOT
ttl: permanent
owner: A05
created: 2026-11-30
expires: never
---

# BÁO CÁO KIỂM ĐỊNH ĐỘC LẬP NHẬP LIỆU & TÁI CẤU TRÚC CVAT (A05) — TEAM T048 · DAY 16 LAB A

**Vai trò kiểm định:** A05 (Independent Scientific QC)  
**Ngày kiểm định:** `2026-11-30`  
**Trạng thái:** **PASS (Toàn vẹn dữ liệu kỹ thuật & Khớp API 6/6 Task cục bộ)** / **`PENDING` (Chờ Bảo hoàn tất rà soát thủ công `292/292` ca FN)**

---

## 1. Tóm tắt Điều hành (Executive Summary)

Kiểm định độc lập xác nhận toàn bộ quá trình sao lưu–khôi phục Task 72, tách lớp và khử trùng lặp SAHI theo ngưỡng `IoA >= 0.50`, hạch toán phân loại Ground Truth loại trừ lẫn nhau, cũng như đồng bộ 6 Task (`72..77`) lên CVAT cục bộ đều **đạt chuẩn toàn vẹn dữ liệu** và **không làm sai lệch** các benchmark đã khóa của V1 (`4/30 vs 13/30`) và Thịnh V2 (`28/30 vs 30/30`).

Tuy nhiên, trạng thái nghiệm thu con người (`human_review_status`) của thành viên **Bảo** trong [`bao_fn_review_checklist.csv`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/bao_fn_review_checklist.csv) hiện vẫn ở mức **`PENDING` trên toàn bộ `292/292` dòng**, và cụm CVAT tại `http://localhost:8080` chỉ là **môi trường trình diễn cục bộ (local demonstration environment)**.

---

## 2. Xác minh Sao lưu & Khôi phục Task 72 (`1,998` shapes nguyên vẹn)

Đối chiếu [`backup_manifest.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_backup/task72/backup_manifest.json) với [`cvat_task_index.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_task_index.json) và các tệp sao lưu trên đĩa:

| Thành phần kiểm tra | Giá trị ghi nhận | Trạng thái |
| :--- | :---: | :---: |
| **Task ID / Tên Task** | `72` / `T048-00-MASTER-EVIDENCE` (Job `108`, `53` frames) | **VERIFIED** |
| **Snapshot trước khôi phục (`task72_pre_restore_annotations.json`)** | `1,753` shapes (sau khi `clean_task72.py` xóa `245` box chồng lấn) | **VERIFIED** |
| **Bản gốc sao lưu (`task72_original_master.xml`)** | **`1,998` shapes** (`1,753 + 245 = 1,998`) | **VERIFIED** |
| **Số shape trên CVAT sau restore (`shape_count / expected`)** | **`1,998 / 1,998`** (`verified: true`) | **INTACT** |

**Kiểm tra mã băm SHA-256 toàn bộ 4 tệp sao lưu trong `artifacts/cvat_backup/task72/` (khớp 4/4 với đĩa):**
- [`task72_pre_restore_annotations.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_backup/task72/task72_pre_restore_annotations.json): `7f6b922e9dfb971849a3cf1239abccd9b07e0d5bdcaaf6b57b70b591810a1517`
- [`task72_metadata.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_backup/task72/task72_metadata.json): `ab74c3b88da4e7c80331722cc3cb403ac5b9ec7f3311fc8b399b32ab7dede843`
- [`task72_frame_mapping.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_backup/task72/task72_frame_mapping.json): `15e932137864f452e942bed61df132a8277e9772131f79e488001afb3f2ec891`
- [`task72_original_master.xml`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_backup/task72/task72_original_master.xml): `3e2244d60968f5e6e98cdaec8246679b38c56aedfc600872f4f1f1cbd186a841`

---

## 3. Hạch toán Khử mảnh vỡ SAHI theo `IoA >= 0.50` (`964 -> 489`)

Theo [`accounting_summary.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_refactored/accounting_summary.json), quá trình lọc dự đoán SAHI được áp dụng với bộ ngưỡng cố định: `conf_threshold = 0.30`, `iou_threshold = 0.50`, `ioa_threshold = 0.50`, `small_person_max_height_px = 32.0` trên `union_frames = 53` (`30` baseline + `30` proposed; `share_allowed_yes = 38`, `share_allowed_review = 15`).

| Bước hạch toán SAHI (`IoA >= 0.50`) | Số lượng box | Công thức / Ghi chú |
| :--- | :---: | :--- |
| **SAHI thô (`raw_sahi_boxes_ge_030`)** | **`964`** | Toàn bộ dự đoán SAHI có `conf >= 0.30` |
| Trừ: **Trùng nội bộ SAHI (`intra_sahi_suppressed`)** | `-187` | Mảnh vỡ/box con chồng lấn nội bộ SAHI (`IoA >= 0.50`) |
| Trừ: **Chồng lấn với YOLO (`yolo_overlap_suppressed`)** | `-288` | Box SAHI chồng lấn lên `263` box YOLO baseline |
| **SAHI sạch còn lại (`cleaned_sahi_boxes`)** | **`489`** | **`964 - 187 - 288 = 489`** (khớp chính xác Task 74) |
| **YOLO baseline (`yolo_boxes`)** | **`263`** | Khớp chính xác Task 73 |
| **Auxiliary FP (`auxiliary_false_positive_total`)** | **`293`** | Gồm `242` `crowd_ambiguous` + `51` `unmatched_fp` (`242 + 51 = 293`) |

---

## 4. Bất biến Phân loại Ground Truth Loại trừ lẫn nhau (`292 == 119 + 173`)

Kiểm tra toàn vẹn hạch toán Ground Truth trong [`accounting_summary.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_refactored/accounting_summary.json) và đối chiếu từng dòng với [`bao_fn_review_checklist.csv`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/bao_fn_review_checklist.csv):

- **Tổng GT toàn tập 53 ảnh:**
  - `total_gt_person_noncrowd`: **`618`**
  - `total_gt_person_crowd`: **`33`**
  - `total_small_gt_person` (`h < 32 px`): **`348`**
  - `detected_person` (YOLO baseline phát hiện): **`203`**
- **Bất biến phân hoạch tập False Negative người nhỏ (`invariant_holds: true`):**
  - `total_small_fn` = **`292`**
  - `recovered_small_fn` (`sahi_recovered = yes`, `automated_result = RECOVERED`) = **`119`**
  - `unrecovered_small_fn` (`sahi_recovered = no`, `automated_result = UNRECOVERED`) = **`173`**
  - **Kiểm tra bảo toàn:** `119 + 173 = 292` (tập phân hoạch **loại trừ lẫn nhau và đầy đủ**, không có ca nào bị đếm trùng hoặc bỏ sót giữa hai nhóm; khớp `100%` với `292` dòng dữ liệu trong checklist và `292` box của Task 75).

---

## 5. Xác minh API Toàn bộ 6 Task CVAT (`72..77` — Môi trường Localhost)

Theo [`cvat_task_index.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_task_index.json) thuộc Project `8` (`T048 — PedMine — Small Person Mining`, `http://localhost:8080/projects/8`), cả 6 Task đã được đối chiếu qua API và khớp tuyệt đối số lượng shape so với các tệp XML nguồn:

| Task ID | Tên Task | Job ID | Frames | Shape API / Expected | Tệp XML đối chiếu | Trạng thái |
| :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| **72** | `T048-00-MASTER-EVIDENCE` | `108` | `53` | **`1,998 / 1,998`** | `null` (khôi phục từ [`task72_original_master.xml`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_backup/task72/task72_original_master.xml)) | **VERIFIED** |
| **73** | `T048-01-YOLO-BASELINE` | `109` | `53` | **`263 / 263`** | [`task_b_yolo_baseline.xml`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_refactored/task_b_yolo_baseline.xml) (`263` boxes) | **VERIFIED** |
| **74** | `T048-02-SAHI-DETECTION` | `110` | `53` | **`489 / 489`** | [`task_c_sahi_detection.xml`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_refactored/task_c_sahi_detection.xml) (`489` boxes) | **VERIFIED** |
| **75** | `T048-03-FALSE-NEGATIVE-REVIEW` | `111` | `53` | **`292 / 292`** | [`task_d_fn_review.xml`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_refactored/task_d_fn_review.xml) (`292` boxes) | **VERIFIED** |
| **76** | `T048-04-FINAL-QC-DEMO` | `112` | `53` | **`788 / 788`** | [`task_e_final_qc_demo.xml`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_refactored/task_e_final_qc_demo.xml) (`788` boxes) | **VERIFIED** |
| **77** | `T048-05-DEMO-SHORTLIST` | `113` | `10` | **`181 / 181`** | [`task_f_demo_shortlist.xml`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/cvat_refactored/task_f_demo_shortlist.xml) (`181` boxes) | **VERIFIED** |

> [!NOTE]
> Toàn bộ 6 Task (`72..77`) trên cụm `http://localhost:8080` chỉ là **môi trường trình diễn cục bộ (local demonstration environment)** dùng để kiểm chứng kiến trúc tách lớp và phục vụ demo trực quan; không thay thế cho việc đồng bộ lên máy chủ CVAT trực tuyến (`https://cvat.edufun.ai`).

---

## 6. Bảo toàn các Benchmark đã khóa (V1 và Thịnh V2)

Việc sao lưu–khôi phục Task 72 và tái cấu trúc các tệp XML CVAT **không làm thay đổi bất kỳ tệp danh sách khóa hay chỉ số benchmark nào** của cả hai tập đánh giá:

1. **Benchmark V1 POOL (`K=30`, `53` ảnh union, `7` ảnh trùng, đối chiếu [`verification_summary.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/verification_summary.json)):**
   - **Baseline (`4/30`, `13.33%`):** `22` người nhỏ bị bỏ sót (`artifacts/baseline_locked.csv`, SHA-256 `4f784a217c70a78d0428f65717b99955845e440d16f0426c6d92fa18746b948c`).
   - **Proposed (`13/30`, `43.33%`):** `54` người nhỏ bị bỏ sót, chênh lệch **`+30.00 pp`** (`artifacts/proposed_locked.csv`, SHA-256 `43f10b9663608863a3e186ea9a17c76ab7e8e5fcdf669c937d5ea4a5d65e5a16`).
2. **Benchmark Thịnh V2 POOL (`150` ảnh, `K=30`, `53` ảnh union, `7` ảnh trùng, đối chiếu [`v2_thinh_results.json`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/v2_thinh_results.json)):**
   - **Baseline (`28/30`, `93.33%`):** `157` người nhỏ bị bỏ sót, `83` ca được SAHI cứu (`52.87%` FN recovery rate; `artifacts/v2_thinh_baseline_locked.csv`, SHA-256 `e3a86137a700869d0b2df6eb1098b76c3d17638524bf8020a7c06efa9335dad2`).
   - **Proposed (`30/30`, `100.00%`):** `183` người nhỏ bị bỏ sót, `109` ca được SAHI cứu (`59.56%` FN recovery rate, **`+6.67 pp`** Yield@30; `artifacts/v2_thinh_proposed_locked.csv`, SHA-256 `52c8f1bcf687af6a2bef1c208f8727ec1f4e0fa2abc5ad6024d1c42bb647a104`).

---

## 7. Trạng thái Rà soát Thủ công của Bảo (`PENDING` — `292/292` dòng)

Kiểm tra trực tiếp [`bao_fn_review_checklist.csv`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/bao_fn_review_checklist.csv) (`293` dòng gồm `1` dòng tiêu đề + `292` dòng dữ liệu):

- **Tổng số ca cần rà soát:** **`292`** (`119` ca `automated_result = RECOVERED` và `173` ca `automated_result = UNRECOVERED`).
- **Người phụ trách (`reviewer`):** `Bao` (`292/292` dòng).
- **Trạng thái hiện tại (`human_review_status`):** **`PENDING` trên toàn bộ `292/292` dòng** (cột `comment` hiện đang trống ở tất cả các dòng).
- **Kết luận QC:** Các bước tự động hóa, khử mảnh vỡ SAHI, bảo toàn benchmark và đồng bộ API 6 Task cục bộ đã hoàn tất và được xác nhận hợp lệ; tuy nhiên, **quy trình kiểm duyệt con người (Human-in-the-Loop QC) chưa đóng** cho tới khi Bảo trực tiếp kiểm tra Task 75 (`T048-03-FALSE-NEGATIVE-REVIEW`) và cập nhật kết quả rà soát vào checklist.

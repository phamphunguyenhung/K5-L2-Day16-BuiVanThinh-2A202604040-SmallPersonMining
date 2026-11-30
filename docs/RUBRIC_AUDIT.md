---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# BÁO CÁO KIỂM TOÁN RUBRIC, BẢN QUYỀN & CHỐNG RÒ RỈ DỮ LIỆU (`RUBRIC_AUDIT`) — TEAM T048 · DAY 16 LAB A

> **Phạm vi kiểm toán:** Phase 0 (Repository Inventory) & Phase 1 (Data Leakage, Licensing & Git History Secrets Gate) trên nhánh `research/protocol-v2` (bao gồm hồ sơ **Protocol V1**, hạ tầng **Protocol V2 PedMine**, và bộ **Thịnh V2 `DeA_data_coco200_dongnguoi`**).  
> **Nguyên tắc kiểm toán:** Trung thực tuyệt đối theo bằng chứng thực tế trong repo; **KHÔNG** đánh dấu hoàn thành các bước thủ công của con người (CVAT human review của Bảo, MSSV Bảo) khi vẫn đang ở trạng thái chờ.

---

## 1. Bảng Kiểm toán Tổng hợp Rubric (RUB-01 → RUB-06 & Mandatory Gate)

| Rubric ID | Requirement | Evidence | Status | Missing | Owner | Proposed Fix |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **Mandatory Gate** | **Licensing + Data Leakage Isolation + Git History Secrets/Private-GT Check** (0 secret/token/`.env`/`private_gt` trong lịch sử Git; tách biệt `DEV`/`POOL`/`private_gt`; khóa SHA-256 trước khi mở GT; kiểm tra quyền dùng & chia sẻ dữ liệu) | - `git log --all --name-only` (115 tệp) & regex scan `git log -p --all`: **0** `.env`, token, credential, key, `private_gt/`<br>- `.gitignore`: chặn `.env`, `.env.local`, `private_gt/`, `data/`, `public_pool/images/`, `*.pt`<br>- `reports/DATA_LEAKAGE_AUDIT.md` (commit `783aabb`, `4/4` SHA-256 V1)<br>- `reports/DATA_LEAKAGE_AUDIT_V2.md` (`assert_dev_only()`)<br>- `artifacts/v2_thinh_selection_hashes.json` (commit `b494bb7`)<br>- `data_manifest.csv` (200/200 `allowed`, `share_allowed=yes`)<br>- `artifacts/thinh_v2_manifest.csv` (200/200 `allowed`, 69 ND `share_allowed=review` đã bị loại khỏi 4 ảnh `evidence/screenshots_v2_thinh/`) | **PARTIAL** | 1. V1 `data_manifest.csv` chỉ ghi chung `license_ref="COCO Terms of Use / Flickr Image Licenses"` thay vì URL/CC cụ thể từng ảnh.<br>2. Thịnh V2 **FAIL** `cross_version_overlap` (`24` ảnh trùng với V1 `data/selected_200_meta.json` tại `reports/DATASET_ACCEPTANCE_THINH_V2.md`).<br>3. Các tệp kết quả Thịnh V2 sau verify (`reports/THINH_V2_EXPERIMENT_RESULTS.md`, `reports/v2_thinh_results.json`, `artifacts/v2_thinh_cvat_export.xml`, v.v.) đang ở trạng thái untracked trong git working tree. | Bùi Văn Thịnh & Phạm Phú Nguyễn Hưng | 1. Bổ sung ánh xạ `license_ref` chi tiết theo từng ảnh Flickr cho V1 nếu cần nộp V1 độc lập.<br>2. Với V2: thay thế 24 ảnh trùng V1 bằng ảnh COCO độc lập hoặc ghi nhận rõ phần còn lại `126` ảnh POOL chưa từng thấy trong V1 (`post-hoc subset` không dùng để công bố độc lập hoàn toàn).<br>3. `git add` & commit sạch các báo cáo/script Thịnh V2 (giữ nguyên `.gitignore` cho `public_pool/images/`, `private_gt/`). |
| **RUB-01 (20 pts)** | **Xác định vấn đề, định nghĩa `target_failure` rõ ràng & chiều sâu nghiên cứu tài liệu** (Model đích, `imgsz`, `conf`, `IoU`, `height < 32 px`, tổng quan nghiên cứu có phân biệt peer-reviewed vs preprint) | - `submission.json` (`target_failure`, `evaluation_unit=image`)<br>- `configs/experiment.yaml`, `configs/protocol_v2.yaml`<br>- `docs/RESEARCH.md` (R01–R04: COCO, Lin 2014, SAHI 2022, obss/sahi)<br>- `docs/TECHNICAL_RESEARCH_V2.md` (6 nguồn: tách rõ 4 peer-reviewed vs 2 arXiv preprint + cảnh báo domain transfer)<br>- `docs/PROTOCOL.md`, `docs/PROTOCOL_V2.md`, `docs/METRIC_DICTIONARY.md` | **PASS** | Không có thiếu sót trọng yếu; định nghĩa nhất quán xuyên suốt V1 và V2. | Phạm Phú Nguyễn Hưng | Duy trì trạng thái chuẩn SSOT; cập nhật liên kết chéo từ `README.md` tới `docs/RUBRIC_AUDIT.md` nếu cần. |
| **RUB-02 (20 pts)** | **Kỹ thuật dữ liệu, Manifest, Split, Deduplication & Data Quality Gate** (đủ 200 ảnh, kiểm tra `SHA-256` + `pHash`, `group_id`, kiểm soát phân bố DEV & quyền ND) | - `data_manifest.csv` (200 dòng: `40 dev`, `160 pool`, `rights_status=allowed`)<br>- `data/dedup_report.json` (`0` trùng lặp DEV–POOL)<br>- `artifacts/thinh_v2_manifest.csv` (200 dòng: `50 dev`, `150 pool`, chi tiết CC từng ảnh, 69 ảnh ND `share_allowed=review`)<br>- `src/protocol/dataset_contract.py` & `tests/test_dataset_contract_v2.py` (`7/7` PASS)<br>- `reports/DATASET_ACCEPTANCE_V2.md`, `reports/DATASET_ACCEPTANCE_THINH_V2.md` | **PARTIAL** | 1. V1 DEV không đạt cổng chất lượng V2 (`coverage=0.150 < 0.20`, `concentration=0.391 > 0.35`).<br>2. V1 `group_id=unknown` (hạn chế vốn có của COCO `val2017`), `license_ref` chưa chi tiết từng ảnh.<br>3. Thịnh V2 **FAIL** `cross_version_overlap=24` và có **GT-based curation bias** (`>=5` người `<40 px`/ảnh $\rightarrow$ `base_rate=0.9733` trên POOL, làm hẹp trần `Lift@30`). | Bùi Văn Thịnh | 1. Loại bỏ/thay thế 24 ảnh trùng V1 khỏi bộ Thịnh V2 để đạt `cross_version_overlap=0`.<br>2. Giữ nguyên phần công bố minh bạch (`Explicit Disclosure`) về GT-curation bias trong báo cáo chính và `README.md`.<br>3. Chạy `run_data_quality_gate` đủ 9/9 checks (bao gồm `public_pool_zero_gt_leakage`) sau khi làm sạch 24 ảnh trùng. |
| **RUB-03 (25 pts)** | **Giao thức thực nghiệm, khóa chống rò rỉ & đối chứng công bằng Baseline vs Proposed** (`K=30`, cùng POOL, khớp 1-1 `IoU>=0.50`, báo cáo tỷ lệ & chênh lệch pp, unit tests) | - `evidence/selected.csv` (60 dòng V1: Baseline `4/30 = 13.33%` vs Proposed `13/30 = 43.33%`, `+30.00 pp`, `3.25×`)<br>- `reports/EXPERIMENT_RESULTS.md`, `reports/EXPERIMENT_HISTORY.md`<br>- `reports/DEV_METHOD_TOURNAMENT.md` & `reports/THINH_V2_DEV_TOURNAMENT.md`<br>- `artifacts/v2_thinh_selection_hashes.json` (commit `b494bb7`)<br>- `reports/THINH_V2_EXPERIMENT_RESULTS.md` (Thịnh V2 POOL: Baseline `28/30 = 93.33%` vs Proposed `30/30 = 100.00%`, `+6.67 pp`, `FN Recovery 59.56%` vs `52.87%`)<br>- `unittest` (`38/38` PASS in `2.625s`) | **PARTIAL** | 1. `submission.json` vẫn ở `status: "partial"` và trỏ tới V1 (`pool: coco-2017-val-pool-160`).<br>2. **Sai lệch phương pháp chốt Thịnh V2:** `reports/THINH_V2_DEV_TOURNAMENT.md` đề xuất đóng băng `M04_SAHI_t320_o20_c25` (`AP=0.999`, `163.3 ms`), nhưng commit `b494bb7` và `artifacts/v2_thinh_frozen_protocol.json` lại khóa **`M04_SAHI_t224`** (`314.37 ms`) mà chưa có biên bản giải trình lý do đổi cấu hình.<br>3. Kết quả Thịnh V2 chịu ảnh hưởng của `cross_version_overlap=24` và `base_rate=0.9733`. | Phạm Phú Nguyễn Hưng | 1. Ghi rõ biên bản quyết định (`Decision Log`) giải thích lý do chọn `M04_SAHI_t224` thay cho `M04_SAHI_t320_o20_c25` trước khi khóa `b494bb7` (ví dụ ưu tiên `FN Recovery 40.6%` vs `32.5%` trên DEV).<br>2. Chỉ chuyển `submission.json` sang `completed` sau khi Bảo hoàn tất CVAT human review. |
| **RUB-04 (25 pts)** | **Phân tích lỗi, bằng chứng trực quan (>=3 ảnh được phép chia sẻ) & kiểm định thủ công trên CVAT** (xuất XML 1.1, upload task CVAT, human review mù & phân tích ca FP/FN) | - `evidence/screenshots/` (4 PNG V1 hợp lệ, gồm ca FP `image_id=225670`)<br>- `evidence/screenshots_v2_thinh/` (4 PNG V2 lọc chặt `share_allowed=yes`: `432898`, `421060`, `365521`, `509014`)<br>- `evidence/charts/` (3 biểu đồ + 10 `matching_cases/*.png`)<br>- `artifacts/cvat_t048_export.xml` (53 ảnh V1) & `artifacts/v2_thinh_cvat_export.xml` (53 ảnh V2)<br>- `artifacts/cvat_upload_status.json` (`HTTP 401` token hết hạn)<br>- `artifacts/cvat_review_frames.csv` (`53/53 = PENDING_BAO_REVIEW`) | **PENDING_HUMAN_REVIEW** | 1. Upload tự động lên `https://cvat.edufun.ai` thất bại (`HTTP 401`: token trong `.env.local` hết hạn).<br>2. **Toàn bộ `53/53` frame V1 trong `artifacts/cvat_review_frames.csv` vẫn đang là `PENDING_BAO_REVIEW`** (chưa có kết quả duyệt tay của Bảo).<br>3. Gói `artifacts/v2_thinh_cvat_export.xml` (53 ảnh Thịnh V2) chưa có log upload/review CVAT tương ứng. | Bảo | 1. Bảo đăng nhập `https://cvat.edufun.ai` làm mới `CVAT_TOKEN` trong tệp cục bộ `.env.local` (không commit).<br>2. Upload `artifacts/cvat_t048_export.xml` (và `artifacts/v2_thinh_cvat_export.xml` nếu chấm V2), hoàn tất kiểm tra thủ công 53 frame.<br>3. Cập nhật cột `human_review_status` trong `artifacts/cvat_review_frames.csv` và ghi nhận ca xác minh thực tế vào `reports/QC_REPORT.md`. |
| **RUB-05 (10 pts)** | **Tính tái lập, chất lượng mã nguồn, minh bạch đóng góp thành viên & sẵn sàng Demo** (`README.md`, `requirements.txt`, `TEAM.md`, unit tests, kịch bản demo) | - `requirements.txt`, `README.md` (đủ 6 mục chuẩn BTC + phần V2)<br>- `docs/HOW_IT_WORKS.md` (12 Q&A + kịch bản Demo 3 phút)<br>- `docs/BEGINNER_EXPLANATION.md`<br>- `TEAM.md` (3 thành viên)<br>- `reports/QC_REPORT.md` & `reports/INDEPENDENT_QC_V2.md`<br>- `tests/` (`38/38` unit tests PASS trong `2.625s`) | **PARTIAL** | 1. `TEAM.md` vẫn ghi Bảo ở trạng thái `*Cần xác minh MSSV*` (thiếu họ tên đầy đủ & MSSV).<br>2. Nhiều tệp Thịnh V2 (`src/benchmarks/run_thinh_v2_*.py`, `reports/THINH_V2_*.md`, `artifacts/thinh_v2_manifest.csv`, v.v.) vẫn là untracked files.<br>3. `README.md` chưa cập nhật kết quả Thịnh V2 POOL và trạng thái kiểm toán `RUBRIC_AUDIT.md`. | Bảo & Phạm Phú Nguyễn Hưng | 1. Bảo cung cấp họ tên đầy đủ và MSSV chính thức để cập nhật `TEAM.md`.<br>2. Commit toàn bộ script/báo cáo Thịnh V2 sạch sẽ và bổ sung tóm tắt kết quả Thịnh V2 + cảnh báo overlap/bias vào `README.md`. |
| **RUB-06 (+15 bonus pts)** | **Mở rộng Protocol V2 (`PedMine` — M38 Framework):** Phân tầng 6 bin chiều cao, đối chiếu `greedy_conf` vs `hungarian`, đo GPU thực tế (`p50/p95`, VRAM), Pareto & Robustness (Bootstrap/LOO) & tập dữ liệu V2 độc lập | - `configs/protocol_v2.yaml`, `src/protocol/matching.py` (`HEIGHT_BINS`, 10 boundary cases)<br>- `src/metrics/evaluator.py` (M38 metrics)<br>- `src/methods/tournament.py` (`M00..M07`)<br>- `src/benchmarks/dev_gpu_benchmarks.py` (Quadro P1000)<br>- `src/benchmarks/robustness.py`, `reports/STATISTICAL_ROBUSTNESS.md`, `reports/PARETO_ANALYSIS.md`, `reports/SAHI_SENSITIVITY.md`<br>- `reports/THINH_V2_DEV_TOURNAMENT.md` & `reports/THINH_V2_EXPERIMENT_RESULTS.md` | **PARTIAL** | 1. Bộ dữ liệu mở rộng Thịnh V2 chưa đạt độc lập 100% do còn `24` ảnh trùng V1 (`cross_version_overlap=24` FAIL).<br>2. Độ lệch `M04_SAHI_t320` (đề xuất DEV) vs `M04_SAHI_t224` (khóa POOL) chưa được giải trình tường minh.<br>3. Chưa có CVAT human review cho 53 ảnh Thịnh V2. | Phạm Phú Nguyễn Hưng & Bùi Văn Thịnh | 1. Loại bỏ 24 ảnh trùng V1 hoặc chạy phân tích độ nhạy tách riêng `126` ảnh POOL không trùng V1.<br>2. Bổ sung giải trình chọn `M04_SAHI_t224` và kiểm duyệt CVAT hoàn chỉnh để tối đa hóa điểm thưởng RUB-06. |

---

## 2. Chi tiết Kiểm toán Phase 0 — Hiện trạng Kho mã nguồn & Lịch sử Git

### 2.1. Lịch sử Git (`git log --oneline -n 10`)
Tại thời điểm kiểm toán (`2026-11-30`), nhánh hiện tại là `research/protocol-v2` với **5 commit** trong toàn bộ lịch sử:

1. `b494bb7` — `Lock Thinh V2 Baseline and Proposed top-30 before opening labels_pool_LOCKED`
2. `fd87a60` — `Implement Protocol V2 (PedMine) M38 evaluation framework, DEV tournament, Pareto & robustness QC`
3. `2caafa7` — `Complete Protocol V1 submission, verification, CVAT bundle, and QC report`
4. `783aabb` — `Freeze protocol and lock Baseline/Proposed top-30 before opening POOL GT`
5. `3d1f901` — `Initialize T048 Day16 Lab A`

### 2.2. Kiểm toán Bảo mật Lịch sử Git (Secrets / `.env` / `private_gt/`)
- **Kiểm tra tên tệp trên toàn bộ lịch sử (`git log --all --name-only`):** `115` đường dẫn tệp duy nhất; **0** tệp khớp `.env`, `.env.local`, `private_gt/`, `secret`, `token`, `cred`, `.pem`, `.key`.
- **Kiểm tra nội dung diff trên toàn bộ lịch sử (`git log -p --all`):** Đã quét regex cho JWT (`eyJ...`), CVAT/API tokens (`Token ...`, `Bearer ...`, `CVAT_TOKEN=...`), và key (`sk-...`) $\rightarrow$ **0 kết quả khớp**.
- **Kiểm tra `.gitignore` & mã nguồn tải token:**
  - `.gitignore` chặn rõ `.env`, `.env.local`, `*.pem`, `*.key`, `data/`, `private_gt/`, `public_pool/images/`, `artifacts/qc_renders/`, `*.pt`, `*.onnx`, `*.zip`.
  - `src/build_cvat_bundle.py` chỉ đọc động `CVAT_TOKEN` lúc chạy từ đường dẫn cục bộ ngoài repo (`D:\06-Learning\AIA-VINGROUP\a48\.env.local`) hoặc biến môi trường, không lưu token vào git.
- **Lưu ý working tree (`git status -sb`):** Hiện có các tệp/thư mục Thịnh V2 chưa được commit (`artifacts/thinh_v2_dev/`, `artifacts/thinh_v2_manifest.csv`, `artifacts/v2_thinh_*`, `public_pool/`, `reports/DATASET_ACCEPTANCE_THINH_V2.md`, `reports/THINH_V2_DEV_TOURNAMENT.md`, `reports/THINH_V2_EXPERIMENT_RESULTS.md`, `reports/v2_thinh_results.json`, `src/benchmarks/run_thinh_v2_*.py`, `src/benchmarks/verify_thinh_v2.py`). *(Lưu ý: `public_pool/images/` đã được `.gitignore` chặn).*

### 2.3. Kiểm thử Tự động
- Thực thi `D:\07-Competitions-Hackathons\vinai20k\.venv_gpu\Scripts\python.exe -m unittest discover -s tests -v`:
  - **Kết quả:** `Ran 38 tests in 2.625s — OK` (`38/38 PASS`, 0 lỗi, 0 bỏ qua).

---

## 3. Chi tiết Kiểm toán Phase 1 — Bản quyền (Licensing) & Chống Rò rỉ Dữ liệu (Data Leakage)

### 3.1. Đối soát Manifest V1 (`data_manifest.csv`)
- **Quy mô:** `200` dòng dữ liệu (`201` dòng gồm tiêu đề), tách `dev = 40`, `pool = 160`.
- **Trạng thái quyền:** `rights_status = allowed` (`200/200`), `share_allowed = yes` (`200/200`), `approved_use = lab` (`200/200`), `rights_checked_by = Bui Van Thinh` (`200/200`).
- **Điểm cần lưu ý:**
  - Cột `license_ref` ghi đồng loạt `"COCO Terms of Use / Flickr Image Licenses"` (chưa tách mã giấy phép CC chi tiết từng ảnh Flickr như bản V2).
  - Cột `group_id` toàn bộ là `unknown` (do COCO `val2017` thiếu mã cảnh quay/chuỗi video).

### 3.2. Đối soát Manifest V2 (`artifacts/thinh_v2_manifest.csv`) & 69 ảnh `share_allowed=review` (ND)
- **Quy mô:** `200` dòng dữ liệu (`201` dòng gồm tiêu đề), tách `dev = 50`, `pool = 150`.
- **Trạng thái quyền:** `rights_status = allowed` (`200/200`), `approved_use = lab-noncommercial` (`200/200`), `rights_checked_by = Bui Van Thinh` (`200/200`).
- **Kiểm soát giấy phép NoDerivs (ND):**
  - Tổng số ảnh mang giấy phép `by-nd/2.0` hoặc `by-nc-nd/2.0` được đánh dấu **`share_allowed = review`**: **`69 / 200` ảnh (`34.5%`)**, gồm **`23 / 50`** trong `dev` và **`46 / 150`** trong `pool`.
  - **`131 / 200` ảnh** còn lại có `share_allowed = yes`.
  - Đã đối chiếu chéo 4 ảnh xuất ra tại `evidence/screenshots_v2_thinh/` (`432898`, `421060`, `365521`, `509014`): **4/4 ảnh đều có `share_allowed = yes` và `rights_status = allowed`** (`by-nc-sa/2.0`, `by-sa/2.0`, `by-nc/2.0`). Không có ảnh ND nào bị vẽ box để chia sẻ công khai.

### 3.3. Kiểm toán Chống Rò rỉ Dữ liệu (V1 → V2 → Thịnh V2)
1. **Protocol V1 (`reports/DATA_LEAKAGE_AUDIT.md`, `configs/experiment.yaml`):**
   - Khóa `docs/PROTOCOL.md`, `artifacts/baseline_locked.csv`, `artifacts/proposed_locked.csv`, `public_pool/metadata.json` tại commit **`783aabb`** kèm `artifacts/selection_hashes.json` trước khi mở `private_gt/annotations_pool.json`.
   - `0` ảnh trùng lặp DEV–POOL (`data/dedup_report.json`).
   - Do V1 POOL đã mở ở commit `2caafa7`, V1 POOL bị đóng băng lịch sử và **cấm tái sử dụng** cho phát triển/chọn thuật toán V2.
2. **Protocol V2 nội bộ (`configs/protocol_v2.yaml`, `reports/DATA_LEAKAGE_AUDIT_V2.md`):**
   - Toàn bộ benchmark & tournament V2 (`src/benchmarks/dev_gpu_benchmarks.py`, `src/methods/tournament.py`, `src/benchmarks/robustness.py`) chỉ chạy trên `data/dev/` với guard `assert_dev_only()` chặn `public_pool` và `private_gt`.
3. **Thịnh V2 (`reports/DATASET_ACCEPTANCE_THINH_V2.md`, `artifacts/v2_thinh_selection_hashes.json`, `reports/THINH_V2_EXPERIMENT_RESULTS.md`):**
   - Trước khi đọc `labels_pool_LOCKED/instances_pool.json`, commit **`b494bb7`** đã khóa `artifacts/v2_thinh_baseline_locked.csv`, `artifacts/v2_thinh_proposed_locked.csv`, `artifacts/v2_thinh_pool_preds.json`, và `artifacts/v2_thinh_frozen_protocol.json`.
   - **Blocker/Khoảng trống phát hiện:**
     - **Overlap giữa V1 và Thịnh V2 (`FAIL`):** `DATASET_ACCEPTANCE_THINH_V2.md` ghi nhận **`cross_version_overlap = 24`** ảnh trùng với `data/selected_200_meta.json` của V1 (`ID`, `file_name`, `SHA-256`, `pHash Hamming = 0`).
     - **Curation Bias được công bố minh bạch:** Tập Thịnh V2 lọc theo GT (`>= 5` hộp `person` không crowd có `height < 40 px`/ảnh), đẩy `base_rate` lên `0.980` (`49/50`) trên DEV và `0.9733` (`146/150`) trên POOL, làm hẹp trần `Lift@30` tối đa xuống `1.03×`.
     - **Bất đồng tài liệu cấu hình chốt:** `reports/THINH_V2_DEV_TOURNAMENT.md` khuyến nghị đóng băng `M04_SAHI_t320_o20_c25`, nhưng `artifacts/v2_thinh_frozen_protocol.json` lại khóa `M04_SAHI_t224` mà chưa có mục giải trình lý do chuyển đổi.

---

## 4. Tổng hợp Các Blocker & Khoảng trống Cần Xử lý Trước Khi Chốt Nộp

1. **[BLOCKER CHÍNH — RUB-04] Bảo chưa hoàn tất CVAT Human Review:**
   - `artifacts/cvat_upload_status.json` báo lỗi `HTTP 401` (token hết hạn).
   - `artifacts/cvat_review_frames.csv` có **`53/53` dòng giữ nguyên `PENDING_BAO_REVIEW`**.
   - `submission.json` bắt buộc giữ nguyên `status = "partial"` cho đến khi bước này hoàn tất.
2. **[BLOCKER DỮ LIỆU V2 — Mandatory Gate / RUB-02 / RUB-06] Thịnh V2 trùng `24` ảnh với V1 (`cross_version_overlap = 24` FAIL):**
   - Theo `configs/protocol_v2.yaml` (`max_cross_version_overlap: 0`), bộ Thịnh V2 hiện chưa vượt qua cổng độc lập 100% so với V1.
3. **[GAP TÀI LIỆU — RUB-03 / RUB-05] Thiếu MSSV Bảo, sai lệch ghi chú `t320` vs `t224`, và tệp untracked:**
   - `TEAM.md`: Bảo vẫn ghi `*Cần xác minh MSSV*`.
   - `THINH_V2_DEV_TOURNAMENT.md` (`M04_SAHI_t320_o20_c25`) vs `v2_thinh_frozen_protocol.json` (`M04_SAHI_t224`) chưa có giải trình quyết định.
   - Các tệp sau verify Thịnh V2 (`reports/THINH_V2_EXPERIMENT_RESULTS.md`, `src/benchmarks/run_thinh_v2_*.py`, v.v.) cần được `git add` & commit sạch và tóm tắt vào `README.md`.

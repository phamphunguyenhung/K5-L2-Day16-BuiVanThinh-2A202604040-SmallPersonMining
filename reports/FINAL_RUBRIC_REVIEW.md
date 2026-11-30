---
status: ACTIVE_SSOT
ttl: permanent
owner: A10
created: 2026-11-30
expires: never
---

# BÁO CÁO NGHIỆM THU RUBRIC CUỐI CÙNG — VÒNG 2 (A10 INDEPENDENT FINAL REVIEW)

- **Nhóm:** T048 — Day 16 Lab A (`research/protocol-v2`)
- **Người kiểm định:** A10 (Independent Final Reviewer — Round 2)
- **Ngày kiểm định:** 2026-11-30
- **Nguyên tắc nghiệm thu:** Trung thực tuyệt đối theo bằng chứng thực tế trong kho mã nguồn và kết quả chạy lệnh trực tiếp; **KHÔNG** tự chấm tròn điểm tối đa `115/115` khi các bước thủ công của con người (`PENDING_BAO_REVIEW` và xác minh MSSV Bảo) chưa hoàn tất.

---

## 1. Kết luận Kiểm định Vòng 2 (Final QC Verdict)

> **CONDITIONAL PASS (Technical & Documentation Ready — Blocked on Human CVAT Review & MSSV Verification).**

- **Kỹ thuật, mã nguồn, tài liệu & kiểm thử tự động:** **PASS (`38/38` unit tests PASS trong `2.435s`, `36/36` liên kết nội bộ trong `README.md` hợp lệ, `0` secret/private-GT trong toàn bộ `115` đường dẫn lịch sử Git, `23/23` tệp/artifact bắt buộc tồn tại và khác rỗng).**
- **Hạn chế chặn chốt nộp cuối (`Human Blockers`):**
  1. Bảo chưa hoàn tất upload thủ công lên CVAT và duyệt tay `53/53` frame (`artifacts/cvat_review_frames.csv` vẫn là `53/53 = PENDING_BAO_REVIEW`), do đó `submission.json` bắt buộc giữ nguyên `"status": "partial"`.
  2. Thông tin họ tên đầy đủ và MSSV của Bảo trong `TEAM.md` vẫn đang ở trạng thái `*Cần xác minh MSSV*`.
  3. Do 2 blocker con người nêu trên (cùng lưu ý minh bạch `cross_version_overlap = 24` của Thịnh V2), **không tự phong `115/115`** ở thời điểm nghiệm thu này.

---

## 2. Bảng Đối Soát Rubric Chi Tiết (Round 2)

| Rubric | Maximum | Evidence | Status | Missing | Risk | Fix |
| :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| **Mandatory Gate** *(Licensing + Data Leakage + Git Secrets)* | Gate (Bắt buộc) | - `git log --all --name-only` (`115` tệp) & `git log -p --all`: `0` tệp nhạy cảm (`.env`, `private_gt`, `.pem`, `.key`), `0` secret regex hits.<br>- `reports/DATA_LEAKAGE_AUDIT.md`, `reports/DATA_LEAKAGE_AUDIT_V2.md`, `artifacts/v2_thinh_selection_hashes.json` (khóa ở `783aabb`, `b494bb7`).<br>- `data_manifest.csv` (`200/200 allowed`), `evidence/screenshots_v2_thinh/` (`4/4 share_allowed=yes`). | **PASS (V1 & V2 Pipeline) / PARTIAL (Thịnh V2 Overlap)** | Thịnh V2 có `24` ảnh trùng V1 (`cross_version_overlap = 24`); một số tệp Vòng 1/Vòng 2 vừa tạo/sửa đang ở working tree chưa commit (`git status -s`). | Giám khảo có thể trừ điểm tính độc lập hoàn toàn của bộ Thịnh V2 nếu không đọc phần công bố minh bạch. | Giữ nguyên phần công bố minh bạch `cross_version_overlap = 24` & GT-curation bias; `git add` & commit sạch toàn bộ tệp đã nghiệm thu trước khi nộp. |
| **RUB-01** *(Xác định vấn đề & Chiều sâu nghiên cứu)* | 20 pts | - `submission.json`, `docs/PROTOCOL.md`, `docs/PROTOCOL_V2.md`, `docs/METRIC_DICTIONARY.md`.<br>- `docs/RESEARCH.md` (R01–R04) & `docs/TECHNICAL_RESEARCH_V2.md` (tách rõ peer-reviewed vs arXiv preprint).<br>- `docs/RESEARCH_STORY.md`, `docs/BEGINNER_EXPLANATION.md`. | **PASS** | Không có thiếu sót trọng yếu. | Thấp. | Duy trì trạng thái `ACTIVE_SSOT`. |
| **RUB-02** *(Dữ liệu, Manifest, Split, Dedup & Quality Gate)* | 20 pts | - `data_manifest.csv` (`200` ảnh: `40 dev / 160 pool`, `rights_status=allowed`, `0` trùng lặp DEV–POOL).<br>- `src/protocol/dataset_contract.py` & `tests/test_dataset_contract_v2.py` (`7/7` PASS).<br>- `reports/DATASET_ACCEPTANCE_V2.md`, `reports/DATASET_ACCEPTANCE_THINH_V2.md`. | **PARTIAL** | 1. V1 `group_id=unknown` và `license_ref` ghi chung.<br>2. Thịnh V2 có `cross_version_overlap = 24` và GT-curation bias (`base_rate = 0.9733` trên POOL). | Trung bình: làm hẹp trần `Lift@30` trên Thịnh V2 (`1.03×`). | Nếu có thời gian, thay thế 24 ảnh trùng V1 trong Thịnh V2; nếu không, giữ nguyên công bố minh bạch và dùng `FN Recovery Rate` làm chỉ số bổ trợ. |
| **RUB-03** *(Giao thức thực nghiệm, Khóa chống rò rỉ & Đối chứng)* | 25 pts | - `evidence/selected.csv` (V1: Baseline `4/30 = 13.33%` vs Proposed `13/30 = 43.33%`, `+30.00 pp`).<br>- `reports/EXPERIMENT_RESULTS.md`, `reports/THINH_V2_EXPERIMENT_RESULTS.md`.<br>- `reports/THINH_V2_DEV_TOURNAMENT.md` (đã bổ sung Mục 5 giải trình `M04_SAHI_t224` vs `M04_SAHI_t320`).<br>- `reports/ERROR_ANALYSIS.md` (EXP-03 20-seed stability `0..19`).<br>- `unittest`: `38/38` PASS. | **PASS (Technical) / PARTIAL (Submission Status)** | `submission.json` vẫn giữ `"status": "partial"` do chờ human review của Bảo. | Thấp về mặt thực nghiệm; đã khóa đủ hash và giải trình quyết định `t224`. | Chỉ đổi `submission.json` sang `"completed"` sau khi Bảo hoàn tất CVAT human review. |
| **RUB-04** *(Phân tích lỗi, Trực quan hóa & Kiểm định CVAT)* | 25 pts | - `reports/ERROR_ANALYSIS.md` (phân tích chi tiết 4 ca V1 Pool gồm FP `image_id=225670` và 20-seed stability).<br>- `evidence/screenshots/` (4 PNG V1), `evidence/screenshots_v2_thinh/` (4 PNG V2 `share_allowed=yes`), `evidence/charts/` (3 biểu đồ + 10 `matching_cases/*.png`).<br>- `artifacts/v2_thinh_cvat_upload_bundle.zip` (`8,834,375` bytes). | **PENDING_HUMAN_REVIEW** | **Blocker chính:** Bảo chưa upload thủ công `artifacts/v2_thinh_cvat_export.xml` / bundle lên `https://cvat.edufun.ai` và chưa duyệt tay (`artifacts/cvat_review_frames.csv`: `53/53 = PENDING_BAO_REVIEW`). | **Cao** (mất điểm phần kiểm định thủ công nếu nộp khi vẫn là `PENDING_BAO_REVIEW`). | Bảo làm mới `CVAT_TOKEN` cục bộ (`.env.local`), import `artifacts/v2_thinh_cvat_upload_bundle.zip` lên CVAT, duyệt đủ 53 frame và cập nhật `artifacts/cvat_review_frames.csv`. |
| **RUB-05** *(Tái lập, Chất lượng mã nguồn, Thành viên & Demo)* | 10 pts | - `README.md` (`36/36` local links verified, `0` broken links).<br>- `docs/PRESENTATION.md`, `docs/DEMO_SCRIPT.md`, `docs/DEFENSE_QA.md`.<br>- `reports/INDEPENDENT_QC_V2.md`, `TEAM.md`, `tests/` (`38/38` PASS). | **PARTIAL** | `TEAM.md` vẫn ghi Bảo là `*Cần xác minh MSSV*` (thiếu họ tên đầy đủ & MSSV). | Trung bình (lỗi hành chính khi chấm điểm thành viên). | Bảo xác nhận họ tên đầy đủ & MSSV chính thức để cập nhật `TEAM.md` và commit sạch working tree. |
| **RUB-06** *(Bonus — Mở rộng Protocol V2 `PedMine` M38)* | +15 bonus pts | - `configs/protocol_v2.yaml`, `docs/PROTOCOL_V2.md`, `src/protocol/matching.py`, `src/metrics/evaluator.py`, `src/methods/tournament.py`.<br>- `reports/THINH_V2_DEV_TOURNAMENT.md`, `reports/THINH_V2_EXPERIMENT_RESULTS.md`, `reports/STATISTICAL_ROBUSTNESS.md`, `reports/PARETO_ANALYSIS.md`. | **PARTIAL** | Thịnh V2 còn `24` ảnh trùng V1 và chưa hoàn tất CVAT human review cho gói V2. | Thấp (đây là điểm thưởng mở rộng). | Hoàn tất CVAT review cho gói `v2_thinh_cvat_upload_bundle.zip` để tối đa hóa điểm thưởng. |

---

## 3. Nhật ký Kiểm chứng Vòng 1 → Khắc phục → Vòng 2

### 3.1. Vòng 1 (`docs/RUBRIC_AUDIT.md`)
- Phát hiện 3 nhóm khoảng trống chính:
  1. Thiếu biên bản giải trình lý do khóa `M04_SAHI_t224` thay cho `M04_SAHI_t320_o20_c25` trong `THINH_V2_DEV_TOURNAMENT.md`.
  2. Thiếu báo cáo phân tích lỗi tổng hợp (`ERROR_ANALYSIS.md`) kèm kiểm tra độ ổn định đa seed (`EXP-03`), bộ tài liệu thuyết trình/demo/Q&A (`PRESENTATION.md`, `DEMO_SCRIPT.md`, `DEFENSE_QA.md`), cập nhật `README.md`, và gói nén upload CVAT thủ công.
  3. Blocker con người từ Bảo (`53/53 = PENDING_BAO_REVIEW`, thiếu MSSV trong `TEAM.md`) và cảnh báo `cross_version_overlap = 24` trên Thịnh V2.

### 3.2. Các hạng mục đã khắc phục trước Vòng 2
1. **Biên bản quyết định `M04_SAHI_t224`:** Đã bổ sung Mục 5 vào [`reports/THINH_V2_DEV_TOURNAMENT.md`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/THINH_V2_DEV_TOURNAMENT.md#L70-L72) giải thích lý do chọn `M04_SAHI_t224` (tăng `FN Recovery Rate` trên DEV từ `32.5%` lên `40.6%` trong ngân sách GPU `<= 45s` cho 150 ảnh POOL: `44.259s` thực tế, `p50 = 314.37 ms`, `99.77 MB` peak VRAM).
2. **Phân tích lỗi & Độ ổn định 20-seed:** Đã hoàn thiện [`reports/ERROR_ANALYSIS.md`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/reports/ERROR_ANALYSIS.md) với thực nghiệm `EXP-03` (`20` seeds `0..19` trên DEV & Thịnh V2 DEV, giữ nguyên `seed=16` chính thức) và phân tích chi tiết 4 ca POOL (`7511`, `282037`, `225670`, v.v.).
3. **Tài liệu Thuyết trình, Demo & Q&A:** Đã hoàn thiện [`docs/PRESENTATION.md`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/docs/PRESENTATION.md), [`docs/DEMO_SCRIPT.md`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/docs/DEMO_SCRIPT.md), và [`docs/DEFENSE_QA.md`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/docs/DEFENSE_QA.md).
4. **Cổng điều hướng `README.md`:** Đã cập nhật [`README.md`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/README.md); kiểm tra tự động xác nhận **`36/36` liên kết nội bộ hợp lệ (`0` liên kết gãy)**.
5. **Gói upload CVAT thủ công:** Đã đóng gói [`artifacts/v2_thinh_cvat_upload_bundle.zip`](file:///D:/06-Learning/AIA-VINGROUP/learning/day16/labs/K5-L2-Day16-Mau-Nop-Bai-A-E-v02/A/artifacts/v2_thinh_cvat_upload_bundle.zip) (`8,834,375` bytes).

### 3.3. Xác minh Độc lập Vòng 2 (A10 — `2026-11-30`)
1. **Unit Tests (`unittest`):**
   - Lệnh: `D:\07-Competitions-Hackathons\vinai20k\.venv_gpu\Scripts\python.exe -m unittest discover -s tests -v`
   - Kết quả: **`Ran 38 tests in 2.435s` — `OK` (`38/38 PASS`, `0` lỗi, `0` bỏ qua).**
2. **Kiểm tra 23 tệp & artifact bắt buộc:** **23/23 tồn tại và khác rỗng (`> 0` bytes).**
3. **Kiểm tra bảo mật lịch sử Git:**
   - Quét toàn bộ `git log --all --name-only` (`115` đường dẫn duy nhất) và `git log -p --all`: **`0` tệp nhạy cảm, `0` secret regex hits.**

---

## 4. Hành động Bắt buộc Còn lại Trước Khi Nộp Cuối

1. **[Bảo — BẮT BUỘC]** Đăng nhập `https://cvat.edufun.ai`, upload thủ công `artifacts/v2_thinh_cvat_upload_bundle.zip` (hoặc `artifacts/cvat_t048_export.xml`), hoàn tất duyệt tay `53` frame và cập nhật `artifacts/cvat_review_frames.csv` từ `PENDING_BAO_REVIEW` sang trạng thái đã duyệt.
2. **[Bảo — BẮT BUỘC]** Cung cấp họ tên đầy đủ và MSSV chính thức để thay `*Cần xác minh MSSV*` trong `TEAM.md`.
3. **[Hưng / Nhóm]** Sau khi hoàn tất 2 mục trên, cập nhật `submission.json` (`"status": "completed"`) và `git add` + `git commit` sạch toàn bộ các tệp Vòng 2.

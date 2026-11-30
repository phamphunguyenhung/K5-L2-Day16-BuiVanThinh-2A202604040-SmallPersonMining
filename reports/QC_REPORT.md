---
status: ACTIVE_SSOT
ttl: 14d
owner: A09-A10
created: 2026-11-30
expires: 2026-12-14
---

# BÁO CÁO KIỂM ĐỊNH CHẤT LƯỢNG ĐỘC LẬP (QC REPORT) — TEAM T048 · DAY 16 LAB A

**Thời điểm kiểm định:** `2026-11-30`  
**Trạng thái tổng thể:** **PASS (Automated Pipeline & Deliverables)** / **`partial` (Chờ 1 blocker CVAT & rà soát thủ công của Bảo)**

---

## 1. Kết quả Kiểm tra Tự động & Toàn vẹn Tệp

| Hạng mục QC | Kết quả | Chi tiết xác minh thực nghiệm |
| :--- | :---: | :--- |
| **Unit Tests (`tests/test_cvat_export.py`)** | **PASS (8/8)** | `python -m unittest discover -s tests -v` — 8 tests ran in `0.083s`, `OK`. |
| **`submission.json` (`day16-codex-v1`)** | **PASS** | Đúng schema `day16-codex-v1`, `group_id="T048"`, `track="A"`, `status="partial"`, `k=30`, `baseline.seed=16`, `proposed.seed=null`, đủ 100% trường `protocol`. |
| **`data_manifest.csv`** | **PASS** | **200 dòng dữ liệu + 1 dòng tiêu đề** (`201` dòng UTF-8); `pool=160`, `dev=40`; `rights_status=allowed` (200/200), `share_allowed=yes` (200/200). |
| **`evidence/selected.csv`** | **PASS** | **60 dòng dữ liệu + 1 dòng tiêu đề** (`61` dòng UTF-8); `baseline=4/30` (`13.33%`), `proposed=13/30` (`43.33%`), chênh lệch `+30.00 pp`. |
| **`artifacts/selection_hashes.json`** | **PASS (4/4)** | Khớp SHA-256 thực tế 4/4 tệp khóa (`baseline_locked.csv`, `proposed_locked.csv`, `public_pool/metadata.json`, `docs/PROTOCOL.md`). |
| **`evidence/screenshots/`** | **PASS (4/4)** | Đủ 4 tệp PNG hợp lệ (`01_proposed_tp_sahi_caught.png`: 499,368 B; `02_yolo_missed_small_person.png`: 499,723 B; `03_proposed_fp_limitation.png`: 350,473 B; `04_dense_crowd_or_tiebreaker.png`: 281,455 B). |
| **`.gitignore` & Git Tracking** | **PASS** | `artifacts/qc_renders/` đã được ignore; `evidence/screenshots/` được giữ tracked; `private_gt/`, `data/`, `public_pool/images/` được cô lập an toàn. |
| **Tài liệu nộp bài** | **PASS** | `README.md` hoàn thiện đủ 6 mục chuẩn BTC (UTF-8); `docs/HOW_IT_WORKS.md` trả lời đủ 12 câu hỏi + kịch bản Demo 3 phút cho Thịnh, Hưng, Bảo. |

---

## 2. Blocker Duy nhất Còn lại (Human / Live CVAT Gate)

- **Vấn đề:** Khi chạy upload tự động lên `https://cvat.edufun.ai` (`artifacts/cvat_upload_status.json`), máy chủ trả về **`HTTP 401`** (`CVAT authentication failed (token invalid or expired)`).
- **Ảnh hưởng:** Gói `artifacts/cvat_t048_export.xml` (53 ảnh union) đã xuất hợp lệ, nhưng 53 frame trong `artifacts/cvat_review_frames.csv` vẫn đang ở trạng thái **`PENDING_BAO_REVIEW`**. Do đó `submission.json` giữ nguyên `status="partial"` theo đúng nguyên tắc trung thực.
- **Hướng khắc phục:** Thành viên **Bảo** đăng nhập lại `https://cvat.edufun.ai` để làm mới token, upload `artifacts/cvat_t048_export.xml`, hoàn tất rà soát thủ công 53 ảnh và đối chiếu bổ sung MSSV vào `TEAM.md` trước khi chuyển `submission.json` sang `completed`.

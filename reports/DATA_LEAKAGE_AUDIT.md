---
status: ACTIVE_SSOT
ttl: 14d
owner: phamphunguyenhung
created: 2026-11-30
expires: 2026-12-14
---

# KIỂM TOÁN CHỐNG RÒ RỈ DỮ LIỆU (DATA LEAKAGE AUDIT) — DAY 16 LAB A (TEAM T048)

Tài liệu này xác nhận tính toàn vẹn quy trình và chứng minh **không có rò rỉ dữ liệu** từ nhãn kiểm định bí mật `private_gt/annotations_pool.json` vào quá trình phát triển phương pháp, chọn tham số và khóa danh sách chọn mẫu.

---

## 1. Dấu vết Đóng băng Giao thức Trước khi Mở Private GT

- **Git Commit khóa giao thức & danh sách:** `783aabb` (`Freeze protocol and lock Baseline/Proposed top-30 before opening POOL GT`)
- **Thời điểm ghi nhận mã băm (`selection_hashes.json`):** `2026-11-30T09:16:53Z`
- **Trạng thái kiểm tra hash tại thời điểm chạy `src/verify.py`:** **PASS (khớp 100%, không có dấu hiệu chỉnh sửa sau khi khóa).**

### Bảng Mã Băm SHA-256 Đã Xác Minh

| Tệp được khóa | Vai trò | SHA-256 (Đã xác minh khớp) |
| :--- | :--- | :--- |
| `artifacts/baseline_locked.csv` | Top-30 Baseline (`seed=16`) | `4f784a217c70a78d0428f65717b99955845e440d16f0426c6d92fa18746b948c` |
| `artifacts/proposed_locked.csv` | Top-30 Proposed (SAHI-480 + Tie-breaker) | `43f10b9663608863a3e186ea9a17c76ab7e8e5fcdf669c937d5ea4a5d65e5a16` |
| `public_pool/metadata.json` | Metadata công khai không nhãn của POOL (160 ảnh) | `d892af4b0f80d076028ceca983652426d2d8c976030ca2351ec186bf71eed29c` |
| `docs/PROTOCOL.md` | Giao thức thực nghiệm đóng băng | `f1a2e3f8344078cd2f3adeb05d8641339a2ed4596857e089d5ee5b5d21eecc79` |

---

## 2. Cách ly Dữ liệu & Kiểm tra Chồng chéo (Split Isolation)

1. **Phân tách DEV / POOL (`seed=16`):**
   - `DEV`: `40` ảnh dùng để hiệu chỉnh SAHI (`tile_size=480` vs `320`) và đo tương quan Spearman (`reports/dev_correlation.json`).
   - `POOL`: `160` ảnh chỉ cung cấp ảnh gốc và metadata không nhãn (`public_pool/metadata.json`) cho các bước `detect.py`, `mine.py`, và `select.py`.
2. **Kiểm tra trùng lặp ảnh (Image Deduplication):**
   - Đã kiểm tra bằng SHA-256 nhị phân và perceptual hash (`phash`): **0 ảnh trùng lặp** giữa DEV và POOL.
3. **Cách ly mã nguồn (`src/correlation.py` & `src/select.py`):**
   - Các bước chọn mẫu và tinh chỉnh tham số tuyệt đối không đọc `private_gt/annotations_pool.json`.
   - Chỉ duy nhất bước chấm điểm cuối cùng `src/verify.py` (chạy **sau** commit `783aabb`) mới mở `private_gt/annotations_pool.json`, đồng thời tự động kiểm tra lại SHA-256 của `baseline_locked.csv` và `proposed_locked.csv` và báo lỗi dừng ngay nếu có sai lệch.

---

## 3. Rủi ro Còn lại & Minh bạch (Residual Risks)

Theo `docs/PROTOCOL.md`, quy trình vẫn ghi nhận trung thực các giới hạn vốn có của bộ dữ liệu thử nghiệm:
- **Tiền huấn luyện trên COCO:** Trọng số `yolo26n-seg.pt` được tiền huấn luyện trên COCO (không huấn luyện thêm trong lab).
- **Thiếu `group_id` cảnh quay:** COCO `val2017` không có nhãn chuỗi video/cảnh quay nên không thể tách theo `group_id`.
- **Cỡ mẫu kiểm định:** `K = 30` trên `160` ảnh POOL (`53` ảnh duy nhất trong union).

---

## 4. Kết luận Kiểm toán

- **Tình trạng rò rỉ nhãn POOL:** **Không phát hiện (0 vi phạm).**
- **Tính toàn vẹn danh sách khóa:** **Đã xác minh SHA-256 hợp lệ 4/4 tệp.**
- **Tính trung thực số liệu:** Toàn bộ kết quả trong `evidence/selected.csv`, `artifacts/pool_verification_details.json`, `reports/verification_summary.json` và `reports/EXPERIMENT_RESULTS.md` được xuất trực tiếp từ `src/verify.py`.

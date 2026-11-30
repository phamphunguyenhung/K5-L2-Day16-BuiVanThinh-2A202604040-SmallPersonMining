---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# KỊCH BẢN DEMO & THUYẾT TRÌNH 5 PHÚT (300 GIÂY) — TEAM T048

> **Cấu trúc thời gian:** Thịnh (`60s`) → Hưng (`120s`) → Bảo (`90s`) → Kết luận (`30s`). Toàn bộ số liệu trích đúng từ các báo cáo đã xác minh của nhóm T048.

---

## PHẦN 1 — BÙI VĂN THỊNH (0:00 – 1:00 · 60 giây)
**Trọng tâm:** *Bộ dữ liệu, chất lượng/bản quyền, đặc trưng người nhỏ & tương quan Spearman trên DEV.*

- **Màn hình mở sẵn:** `data_manifest.csv`, `reports/CORRELATION.md`, `reports/DATASET_ACCEPTANCE_THINH_V2.md`, `evidence/charts/height_bin_fn_rate.png`.
- **Lời thoại gợi ý:**
  - *(0:00–0:20)* "Chào thầy/cô và hội đồng, em là **Bùi Văn Thịnh**, trưởng nhóm **T048**. Nhóm giải bài toán **Day 16 Lab A**: tìm thêm ảnh chứa người kích thước nhỏ (`0 < height < 32 px`, `iscrowd=0`) bị mô hình `yolo26n-seg.pt` (`imgsz=640, conf>=0.30`) bỏ sót từ kho ảnh chưa nhãn."
  - *(0:20–0:40)* "Ở **V1**, nhóm trích ngẫu nhiên `seed=16` gồm **200 ảnh COCO 2017 `val2017`**, kiểm tra bản quyền từng ảnh Flickr đạt **`200/200 allowed`**, tách **40 DEV / 160 POOL** và kiểm tra SHA-256 + `pHash` cho thấy **0 ảnh trùng lặp**. Sang **V2**, em chuẩn bị thêm bộ **200 ảnh COCO đông người (`50 DEV / 150 POOL`)**, nhưng cổng kiểm định tự động phát hiện **`24` ảnh trùng với V1** và **`69/200` ảnh (`34.5%`) mang nhãn bản quyền `review` (NoDerivs)** nên nhóm báo cáo trung thực và khóa kiểm định V2 POOL cho tới khi sạch `0` trùng lặp."
  - *(0:40–1:00)* "Trên **40 ảnh V1 DEV**, có `23` người nhỏ thì baseline bỏ sót tới **`18/23` (`78.26%`)** — riêng nhóm `[0,8)` px bị sót **`100%` (`3/3`)**, `[8,16)` px sót **`87.5%` (`7/8`)**. Phân tích Spearman cho thấy `median_person_height_px` tương quan âm **`rho = -0.7563`** (`p = 1.14e-04`), còn tín hiệu `sahi_480_score` đạt **`rho = +0.8260`** (`p = 5.34e-11`, `F1 = 0.80`, Precision `1.00`) và `yolo_person_count` đạt **`rho = +0.4833`**, làm cơ sở chốt giao thức cho anh Hưng triển khai."

---

## PHẦN 2 — PHẠM PHÚ NGUYỄN HƯNG (1:00 – 3:00 · 120 giây)
**Trọng tâm:** *Bài toán, giao thức chống rò rỉ, kết quả Baseline vs Proposed V1 POOL, thước đo M38 & biên Pareto V2.*

- **Màn hình mở sẵn:** Terminal chạy `src/verify.py`, `reports/DATA_LEAKAGE_AUDIT.md`, `reports/EXPERIMENT_RESULTS.md`, `evidence/charts/mining_pareto.png`.
- **Lệnh demo trực tiếp tại chỗ (~10 giây):**
  ```powershell
  D:\07-Competitions-Hackathons\vinai20k\.venv_gpu\Scripts\python.exe src\verify.py
  ```
- **Lời thoại gợi ý:**
  - *(1:00–1:30)* "Em là **Phạm Phú Nguyễn Hưng**. Trong AI pre-labeling, lỗi FP hiện khung sai chỉ mất 2 giây xóa, còn lỗi **FN bỏ sót người `< 32 px`** để lại vùng trống khiến người duyệt rất dễ lọt lỗi. Để kiểm định công bằng và **chống Data Leakage tuyệt đối**, `private_gt/annotations_pool.json` được đưa vào `.gitignore`; hai danh sách Top-`30` (`baseline_locked.csv` với `seed=16` và `proposed_locked.csv`) cùng `docs/PROTOCOL.md` được khóa cứng bằng mã băm **SHA-256** tại commit **`783aabb`** trước khi mở nhãn."
  - *(1:30–2:10)* *(Chạy lệnh `src/verify.py`)* "Kết quả trên **V1 POOL (`N=160, K=30`)** với khớp 1-1 `IoU >= 0.50`: **Baseline** chỉ tìm được **`4/30` ảnh (`13.33%`)** và `22` người nhỏ bị sót; trong khi **Proposed (`SAHI-480 + tie-breaker yolo_person_count`)** tìm được **`13/30` ảnh (`43.33%`)** và **`54` người nhỏ bị sót** — vượt **`+30.00 điểm phần trăm`** (**gấp `3.25×` tỷ lệ ảnh lỗi** và **`2.45×` số người nhỏ**). Trong đó Tầng 1 (`sahi_score > 0`, Rank 1–11) trúng **`7/11` (`63.64%`)** với `36` người nhỏ, Tầng 2 (`yolo_person_count`, Rank 12–30) thu hồi thêm **`6/19` (`31.58%`)** với `18` người nhỏ."
  - *(2:10–3:00)* "Sang **Protocol V2**, nhóm cấm tái sử dụng V1 POOL (khóa code bằng `assert_dev_only()`), áp dụng bộ thước đo đa chiều **M38** (Mining Quality + Compute Cost + Annotation Efficiency) và chạy giải đấu **`M00–M07`** trên Quadro P1000. Trên V1 DEV (`N=40`), toàn bộ **11 cấu hình Fixed SAHI, Adaptive SAHI và Hybrid đều bị thống trị** trên biên Pareto bởi **`M02_LowConf_Small`** (`1` pass `640`, `p50 = 25.49 ms`, `AP Ranking = 0.8690`, **giảm `94.1%` compute**) và **`M07_Cascade_B50`** (`Yield@10 = 0.600`, bắt đủ `6/6` ảnh FN, **giảm `60.8%` compute** nhờ giữ `20%` Exploration Quota cho ảnh `0-pred`). Còn trên bộ đông người Thịnh V2 DEV (`N=50`, `234` FN, `base_rate = 0.980`), **`M04_SAHI_t320_o20_c25`** đứng đầu biên Pareto với `AP = 0.999`, `FN Recovery = 32.5%` (`76/234`), `p50 = 163.3 ms`, giảm `67.0%` compute so với `t160`."

---

## PHẦN 3 — BẢO (3:00 – 4:30 · 90 giây)
**Trọng tâm:** *Task CVAT, 4 ảnh minh chứng & overlay, phân tích lỗi FN/FP và trạng thái rà soát.*

- **Màn hình mở sẵn:** `artifacts/cvat_t048_export.xml`, 4 ảnh trong `evidence/screenshots/`, `artifacts/cvat_upload_status.json`, `artifacts/cvat_review_frames.csv`.
- **Lời thoại gợi ý:**
  - *(3:00–3:25)* "Em là **Bảo**, phụ trách xuất **CVAT** và kiểm chứng trực quan. Từ tập hợp **`53` ảnh duy nhất** (`30 + 30 - 7` ảnh trùng), nhóm đã xuất tệp **`artifacts/cvat_t048_export.xml`** chuẩn **CVAT 1.1** cho task `T048-DAY16-A-SMALL-PERSON-FN`, pass **`8/8` unit test**, với **4 nhãn màu phân biệt**: `GT_PERSON` (xanh lá), `YOLO_PERSON` (xanh dương), `SAHI_PERSON` (vàng cam), và `MISSED_SMALL_PERSON` (đỏ kèm khung zoom inset)."
  - *(3:25–4:05)* "Em xin trình bày **4 ảnh minh chứng** đại diện:
    1. **`01_proposed_tp_sahi_caught.png` (`image_id=7511`):** `sahi_score = 1.2812`, `verified = true` — SAHI-480 bắt được chùm **`10` người nhỏ** mà YOLO `640` bỏ sót.
    2. **`02_yolo_missed_small_person.png` (`image_id=282037`):** `sahi_score = 0.8426`, `verified = true` — zoom inset cho thấy rõ **`8` người nhỏ** `< 32 px` không có box xanh dương của YOLO.
    3. **`04_dense_crowd_or_tiebreaker.png` (`image_id=95862`):** `sahi_score = 0.0` nhưng `yolo_person_count = 12` — Tầng 2 tie-breaker kéo ảnh này vào Top-30 và bắt trúng **`3` người nhỏ bị sót**.
    4. **`03_proposed_fp_limitation.png` (`image_id=225670`):** Ca sai điển hình ở **Rank 6 Proposed** (`sahi_score = 0.3021`, `verified = false`, `gt_persons = 0`). Nguyên nhân là khi hạ ngưỡng phụ của SAHI xuống **`aux_conf = 0.25`** (thấp hơn `0.30`), lát cắt phóng to đã nhận nhầm chi tiết nền thành `1` người."
  - *(4:05–4:30)* "Về trạng thái hiện tại, lệnh đẩy tự động lên `cvat.edufun.ai` gặp mã **`HTTP 401`** do token `.env.local` hết hạn, nên **53 frame** trong `cvat_review_frames.csv` đang chờ duyệt (`PENDING_BAO_REVIEW`) và nhóm giữ trung thực `submission.json` ở trạng thái **`partial`**."

---

## PHẦN 4 — KẾT LUẬN & HƯỚNG PHÁT TRIỂN (4:30 – 5:00 · 30 giây)
**Người trình bày:** *Bùi Văn Thịnh hoặc Phạm Phú Nguyễn Hưng*

- **Lời thoại gợi ý:**
  - *(4:30–5:00)* "Tóm lại, **PedMine** giúp tăng hiệu suất tìm ảnh chứa lỗi FN người nhỏ trên kiểm định mù từ **`13.33%` lên `43.33%` (`+30.00 pp`, `3.25×`)**, đồng thời định lượng rõ biên Pareto tốc độ – chất lượng trong V2 (`M02_LowConf_Small` giảm `94.1%` compute, `M07_Cascade_B50` giảm `60.8%` compute). Nhóm cũng nhìn nhận thẳng **3 giới hạn**: cỡ mẫu V1 DEV còn nhỏ (`N=40`, CI rộng), COCO `val2017` là PoC chưa đại diện cho camera xe tự lái và chưa chạy vòng retrain đo `AP_small`. **Bước tiếp theo ngay sau buổi demo:** (1) Bảo làm mới token CVAT để hoàn tất duyệt mù 53 frame và cập nhật `status = completed`, (2) Thịnh loại `24` ảnh trùng V1 để bộ V2 đạt `9/9` cổng Quality Gate trước khi mở kiểm định V2 POOL một lần duy nhất."

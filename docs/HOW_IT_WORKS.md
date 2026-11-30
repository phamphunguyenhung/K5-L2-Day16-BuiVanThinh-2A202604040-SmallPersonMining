---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# GIẢI THÍCH CƠ CHẾ HOẠT ĐỘNG & KỊCH BẢN DEMO — DAY 16 LAB A (NHÓM T048)

> Tài liệu này giải thích toàn bộ hệ thống tìm kiếm ảnh chứa **người nhỏ bị bỏ sót** (`Small Person False Negative Mining`) bằng ngôn ngữ dễ hiểu cho người mới bắt đầu, trả lời trọn vẹn **12 câu hỏi cốt lõi** và cung cấp **Kịch bản Demo & Bảo vệ 3 phút** cho cả 3 thành viên.

---

## Phần 1: 12 Câu hỏi Cốt lõi (Từ Vấn đề đến Nghiệm thu)

### Câu 1: Nhóm T048 đang giải quyết bài toán gì?
Trong thực tế (xe tự hành, camera đường phố), mô hình phát hiện vật thể thường nhận diện rất tốt người đứng gần, nhưng lại hay **bỏ sót người nhỏ đứng xa** (False Negative — FN). Nếu muốn kiểm tra lỗi của mô hình trên hàng nghìn ảnh chưa có nhãn, ta không thể ngồi xem tay toàn bộ. Nhóm T048 xây dựng một **bộ lọc thông minh (Proposed)** để chọn ra đúng **30 ảnh (`K=30`)** từ kho **160 ảnh (`POOL`)** có khả năng chứa người nhỏ bị bỏ sót cao nhất, rồi so sánh với cách **chọn ngẫu nhiên 30 ảnh (`Baseline`)**.

### Câu 2: "Người nhỏ" và "bị bỏ sót" được định nghĩa chính xác như thế nào?
Theo giao thức đóng băng (`docs/PROTOCOL.md`):
- **Người hợp lệ:** Nhãn `person` trong COCO (`category_id == 1`) và **không phải đám đông gộp** (`iscrowd == 0`).
- **Người nhỏ (`small person`):** Có chiều cao khung bao trên ảnh gốc thỏa **`0 < height < 32` pixel**.
- **Bị bỏ sót (`missed small person`):** Mô hình mục tiêu `yolo26n-seg.pt` chạy ở độ phân giải `imgsz=640`, ngưỡng tin cậy `conf >= 0.30` không khớp được với người nhỏ đó qua quy tắc ghép 1-1 với `IoU >= 0.50`.
- Một ảnh được tính là `verified = true` nếu có **ít nhất 1 người nhỏ bị bỏ sót**.

### Câu 3: Vì sao mô hình `yolo26n-seg.pt` hay bỏ sót người cao dưới 32 px?
Khi đưa một ảnh vào `yolo26n-seg.pt` với `imgsz=640`, toàn bộ ảnh bị co về kích thước tối đa 640 px. Qua các tầng tích chập (stride 8, 16, 32), một người cao `20 px` trên ảnh gốc chỉ còn chiếm khoảng **1 đến 2 ô đặc trưng (feature cells)** trên feature map — quá ít thông tin hình dạng để mô hình tự tin vượt ngưỡng `conf >= 0.30`. Ngoài ra, `yolo26n-seg` là phiên bản nano phải chia sẻ dung lượng cho cả nhánh segmentation mask nên càng dễ mất chi tiết nhỏ.

### Câu 4: Ý tưởng "SAHI-480 Disagreement Mining" hoạt động ra sao?
**SAHI (Slicing Aided Hyper Inference)** cắt ảnh gốc thành các ô nhỏ chồng lấn nhau (nhóm dùng `tile_size = 480`, `overlap_ratio = 0.20`) rồi phóng mỗi ô lên để `yolo26n-seg.pt` (ở `aux_conf = 0.25`) soi kỹ hơn:
1. Chạy YOLO trên **toàn ảnh** (`conf >= 0.30`) → ra tập hộp dự đoán $P_{\text{full}}$.
2. Chạy YOLO trên **từng lát cắt SAHI-480** (`aux_conf >= 0.25`) → ra tập hộp dự đoán $P_{\text{sahi}}$.
3. Những hộp người mà **SAHI nhìn thấy nhưng YOLO toàn ảnh không khớp được** (`IoU < 0.50`) chính là **bất đồng (disagreement)**. Tổng điểm tin cậy của các hộp bất đồng này tạo thành `sahi_480_score`. Điểm càng cao, khả năng ảnh đang giấu người nhỏ bị bỏ sót càng lớn.

### Câu 5: Vì sao nhóm tách 200 ảnh thành 40 DEV và 160 POOL? Chống rò rỉ dữ liệu thế nào?
Nếu dùng nhãn thật của 160 ảnh POOL để chỉnh tham số hay chọn ảnh, kết quả sẽ bị "gian lận" (Data Leakage). Nhóm tách cố định (`seed=16`):
- **40 ảnh DEV:** Được mở nhãn (`data/dev/annotations_dev.json`) để đo tương quan và chọn `SAHI-480` thay vì `SAHI-320`.
- **160 ảnh POOL:** Ảnh gốc nằm ở `public_pool/images/` và metadata không nhãn ở `public_pool/metadata.json`. Nhãn thật bị khóa trong `private_gt/annotations_pool.json` (đưa vào `.gitignore`).
- Trước khi mở `private_gt`, nhóm **khóa cứng** 2 danh sách Top-30 (`baseline_locked.csv`, `proposed_locked.csv`) tại commit `783aabb` và lưu mã băm SHA-256 vào `artifacts/selection_hashes.json`. Script `src/verify.py` tự động kiểm tra lại SHA-256 trước khi chấm điểm.

### Câu 6: Nhóm kiểm tra trùng lặp ảnh giữa DEV và POOL bằng cách nào?
Nhóm chạy kiểm tra 2 lớp trong `src/split_data.py` (`data/dedup_report.json`):
1. **SHA-256 nhị phân:** Phát hiện ảnh giống hệt từng byte.
2. **Perceptual Hash (`pHash`):** Phát hiện ảnh giống nhau về mặt thị giác dù bị nén hoặc đổi kích thước nhẹ.
Kết quả kiểm tra trên toàn bộ 200 ảnh cho thấy **0 cặp trùng lặp** giữa DEV và POOL.

### Câu 7: Trên tập DEV (40 ảnh), nhóm đã chứng minh điều gì để chọn `SAHI-480`?
Phân tích trên 40 ảnh DEV (`reports/CORRELATION.md`, `reports/dev_correlation.json`) cho thấy:
- `sahi_480_score` đạt tương quan hạng Spearman **$\rho = +0.8260$** ($p = 5.34 \times 10^{-11}$) với số người nhỏ bị bỏ sót — cao hơn `sahi_320_score` ($\rho = +0.7284$).
- Ở mức phân loại ảnh (`sahi_score > 0`), **SAHI-480 đạt Precision = 1.00 (4/4)** và **F1 = 0.80**, không có báo động giả nào trên DEV (trong khi SAHI-320 bị 1 FP).
- Ngoài ra, `yolo_detected_persons` đạt tương quan Spearman **$\rho = +0.4833$** ($p = 0.00158$): ảnh càng đông người mà YOLO thấy thì càng dễ có thêm người nhỏ bị sót.

### Câu 8: Khi nhiều ảnh có `sahi_480_score == 0`, Proposed xếp hạng tiếp bằng cách nào?
Trong 160 ảnh POOL, chỉ có **11 ảnh** có `sahi_480_score > 0` (Rank 1–11), nhưng ngân sách cần chọn là `K = 30`. Để không rơi về chọn bừa cho 19 vị trí còn lại (Rank 12–30), nhóm dùng **tie-breaker tất định**:
1. Ưu tiên 1: `sahi_480_score` **giảm dần**.
2. Ưu tiên 2 (phá vỡ đồng hạng): `yolo_person_count` **giảm dần** (dựa trên phát hiện $\rho = +0.4833$ ở DEV).
3. Ưu tiên 3 (đảm bảo lặp lại 100%): `image_id` **tăng dần**.

### Câu 9: Baseline và Proposed được so sánh công bằng như thế nào? Kết quả ra sao?
Cả hai cùng chọn đúng **`K = 30` ảnh** từ **cùng 160 ảnh POOL** và cùng chấm bằng một hàm `src/verify.py`:
- **Baseline (Random `seed=16`):** Đạt **4 / 30 ảnh (`13.33%`)**, tìm được **22 người nhỏ bị bỏ sót**.
- **Proposed (SAHI-480 + Tie-breaker):** Đạt **13 / 30 ảnh (`43.33%`)**, tìm được **54 người nhỏ bị bỏ sót**.
- **Chênh lệch:** **+30.00 điểm phần trăm** (tỷ lệ phát hiện gấp **3.25×**, số người nhỏ bị bỏ sót gấp **2.45×**). Trong đó, riêng 11 ảnh tầng SAHI-480 đóng góp 7/11 TP (63.64%) và 36/54 người nhỏ bị bỏ sót; 19 ảnh tầng tie-breaker đóng góp thêm 6/19 TP (31.58%).

### Câu 10: Quy tắc khớp 1-1 trong `src/verify.py` hoạt động như thế nào?
Để tránh một dự đoán của YOLO khớp cùng lúc với nhiều nhãn thật (hoặc ngược lại), `src/verify.py` sắp xếp tất cả dự đoán YOLO (`conf >= 0.30`) theo độ tin cậy giảm dần, rồi duyệt ghép 1-1 tham lam với các ground truth `person` (`iscrowd=0`) chưa được ghép nếu `IoU >= 0.50`. Sau khi ghép xong toàn bộ, những ground truth có `0 < height < 32` px mà vẫn chưa có cặp ghép nào được xác nhận là **người nhỏ bị bỏ sót**.

### Câu 11: Nhóm đã chuẩn bị dữ liệu cho CVAT như thế nào và trạng thái hiện tại là gì?
Từ tập hợp 53 ảnh duy nhất của Baseline + Proposed (`30 + 30 - 7` ảnh trùng), `src/build_cvat_bundle.py` và `src/cvat_export.py` đã:
- Xuất tệp **`artifacts/cvat_t048_export.xml`** theo chuẩn **CVAT for images 1.1** (chuyển đổi chính xác từ COCO `[x, y, w, h]` sang `xtl, ytl, xbr, ybr`), gắn 3 nhãn: `YOLO_PRED`, `SAHI_CANDIDATE`, `MISSED_SMALL_PERSON`.
- Tạo 53 ảnh render QC (`artifacts/qc_renders/`) và trích xuất 4 ảnh minh chứng chuẩn vào `evidence/screenshots/`.
- **Trạng thái trung thực:** Khi đẩy tự động lên `https://cvat.edufun.ai`, server trả về **`401` (token trong `.env.local` đã hết hạn)** (`artifacts/cvat_upload_status.json`). Do đó 53 frame trong `artifacts/cvat_review_frames.csv` đang ở trạng thái `PENDING_BAO_REVIEW`, chờ thành viên Bảo đăng nhập làm mới token, upload XML và hoàn tất rà soát thủ công.

### Câu 12: Giới hạn lớn nhất của phương pháp là gì? (Minh họa qua ca lỗi `image_id=225670`)
Ảnh `000000225670.jpg` (`evidence/screenshots/03_proposed_fp_limitation.png`) lọt vào **Rank 6** của Proposed (`sahi_score = 0.3021`, đồng thời có mặt ở Rank 21 của Baseline), nhưng kết quả xác minh là **`verified = false`** (`gt_persons = 0`, `missed_small_count = 0`). Nguyên nhân là vì SAHI-480 dùng ngưỡng phụ `aux_conf = 0.25` nên đã nhận nhầm một vùng chi tiết nền thành người. Ngoài ra, giao thức còn 5 giới hạn khác đã ghi rõ trong `docs/PROTOCOL.md` (cỡ mẫu nhỏ 40/160, ảnh COCO ~640 px khiến tile 480 chỉ phóng ~1.33×, `yolo26n-seg.pt` đã tiền huấn luyện trên COCO, thiếu `group_id` cảnh quay, và hạn chế dung lượng của nhánh nano segmentation).

---

## Phần 2: Kịch bản Demo & Bảo vệ 3 Phút (3 Thành viên)

> **Tổng thời lượng:** 180 giây (3 phút) — Mỗi thành viên phụ trách đúng 60 giây, trình bày ngắn gọn, có lệnh chạy hoặc tệp bằng chứng đi kèm.

### Phút 1 (0:00 – 1:00) — **Bùi Văn Thịnh** (Trưởng nhóm · Dữ liệu, Pháp lý & Phân tích DEV)
- **Nội dung nói:**
  - Chào thầy/cô và hội đồng, em là **Bùi Văn Thịnh**, trưởng nhóm **T048** (Day 16 Lab A).
  - Bài toán của nhóm là tìm thêm ảnh chứa **người nhỏ (`0 < h < 32 px`)** bị `yolo26n-seg.pt` (`imgsz=640, conf>=0.30`) bỏ sót trên tập **200 ảnh COCO 2017 val**.
  - Nhóm kiểm tra kỹ bản quyền từng ảnh Flickr và ghi đủ 200 dòng vào `data_manifest.csv` (`rights_status=allowed`, `share_allowed=yes`).
  - Nhóm tách `seed=16` thành **40 DEV** và **160 POOL**, kiểm tra SHA-256 & pHash xác nhận **0 ảnh trùng lặp**.
  - Trên 40 ảnh DEV, phân tích tương quan cho thấy `sahi_480_score` đạt Spearman **$\rho = +0.8260$** và **F1 = 0.80** (Precision 1.00), còn `yolo_person_count` đạt **$\rho = +0.4833$**. Từ đó nhóm chốt dùng SAHI-480 làm tín hiệu chính và `yolo_person_count` làm tie-breaker.
- **Minh chứng mở trên màn hình:** `data_manifest.csv`, `reports/CORRELATION.md`, `reports/figures/dev_scatter_plots.png`.

### Phút 2 (1:00 – 2:00) — **Phạm Phú Nguyễn Hưng** (Protocol, Anti-Leakage & Kết quả Đối chứng)
- **Nội dung nói:**
  - Em là **Phạm Phú Nguyễn Hưng**, phụ trách giao thức và kiểm định đối chứng.
  - Để chống rò rỉ dữ liệu, `private_gt/annotations_pool.json` bị cô lập hoàn toàn trong `.gitignore`. Nhóm khóa 2 danh sách Top-30 (`baseline_locked.csv`, `proposed_locked.csv`) tại commit **`783aabb`** kèm mã băm SHA-256 trong `artifacts/selection_hashes.json` trước khi mở nhãn POOL.
  - Kết quả chấm bằng `src/verify.py` trên `K=30` ảnh:
    - **Baseline (Random `seed=16`):** **4/30 ảnh (`13.33%`)**, tìm thấy **22** người nhỏ bị bỏ sót.
    - **Proposed (SAHI-480 + Tie-breaker):** **13/30 ảnh (`43.33%`)**, tìm thấy **54** người nhỏ bị bỏ sót.
    - **Mức vượt trội:** **+30.00 điểm phần trăm** (gấp **3.25×** tỷ lệ ảnh lỗi và **2.45×** số người nhỏ bị bỏ sót).
- **Lệnh chạy demo trực tiếp (10 giây):**
  ```powershell
  D:\07-Competitions-Hackathons\vinai20k\.venv_gpu\Scripts\python.exe src\verify.py
  ```
  *(Hiển thị kiểm tra SHA-256 PASS và bảng so sánh 13.33% vs 43.33%.)*

### Phút 3 (2:00 – 3:00) — **Bảo** (CVAT Annotation, Phân tích Lỗi & Bước tiếp theo)
- **Nội dung nói:**
  - Em là **Bảo**, phụ trách trực quan hóa CVAT và phân tích lỗi.
  - Nhóm đã xuất gói **53 ảnh hợp nhất** sang chuẩn **CVAT XML 1.1** (`artifacts/cvat_t048_export.xml`) và tạo 4 ảnh minh chứng trong `evidence/screenshots/`.
  - Về ca đúng tiêu biểu (`01_proposed_tp_sahi_caught.png`, `02_yolo_missed_small_person.png`), SAHI-480 bắt được các người nhỏ đứng xa mà YOLO toàn ảnh bỏ sót.
  - Về ca sai điển hình (`03_proposed_fp_limitation.png` — `image_id=225670`, Rank 6 Proposed), ảnh có `sahi_score=0.3021` nhưng `verified=false` vì `gt_persons=0`; nguyên nhân là ngưỡng phụ `aux_conf=0.25` tạo báo động giả trên chi tiết nền.
  - **Báo cáo trung thực trạng thái:** Hiện bước upload tự động lên `cvat.edufun.ai` gặp lỗi `401` do token hết hạn, nên 53 frame đang ở trạng thái `PENDING_BAO_REVIEW` và `submission.json` đặt `status="partial"`. Bước tiếp theo là làm mới token CVAT, upload XML và hoàn tất duyệt tay 53 ảnh.
- **Minh chứng mở trên màn hình:** `evidence/screenshots/01_proposed_tp_sahi_caught.png`, `evidence/screenshots/03_proposed_fp_limitation.png`, `artifacts/cvat_upload_status.json`.

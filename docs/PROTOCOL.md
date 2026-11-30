---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# PROTOCOL ĐÓNG BĂNG THỰC NGHIỆM — DAY 16 LAB A (TEAM T048)

Tài liệu này khóa cứng giao thức thực nghiệm (Frozen Experimental Protocol) trước khi mở khóa nhãn kiểm định `private_gt/annotations_pool.json` để đánh giá cuối cùng.

---

## 1. Dữ liệu & Phân chia (Dataset & Split)

- **Nguồn dữ liệu:** COCO 2017 Validation (`val2017`, `instances_val2017.json`).
- **Tổng số ảnh:** 200 ảnh, chia tách cố định với `seed=16`:
  - **DEV:** 40 ảnh (dùng để khám phá, hiệu chỉnh tham số và đo tương quan).
  - **POOL:** 160 ảnh (chỉ công khai ảnh và metadata không nhãn; nhãn thật nằm trong `private_gt/annotations_pool.json`).
- **Kiểm tra trùng lặp:** 0 ảnh trùng lặp (kiểm tra bằng SHA-256 và perceptual hash `phash`, 0 cặp trùng giữa DEV và POOL).
- **Ngân sách chọn mẫu (Selection Budget):** `K = 30` ảnh từ tập 160 ảnh POOL.

---

## 2. Định nghĩa Đối tượng Mục tiêu (Small Person Definition)

Một ground-truth box được tính là **người nhỏ (small person)** khi thỏa mãn đồng thời:
- `category_id == 1` (`person` trong COCO)
- `iscrowd == 0`
- `0 < height < 32` px trên ảnh gốc (chiều cao bounding box tính theo pixel gốc).

---

## 3. Detector Mục tiêu & Quy tắc Khớp (Target Detector & Matching)

- **Mô hình:** `yolo26n-seg.pt`
  - **Weights SHA-256:** `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f`
- **Cấu hình suy luận chuẩn:**
  - `imgsz = 640`
  - `conf >= 0.30`
  - Lớp mục tiêu: `person` (`person_class_id = 0` trong YOLO)
- **Quy tắc khớp xác minh (Verification Matching):**
  - `IoU_verify >= 0.50`
  - Khớp một-một (one-to-one greedy matching theo độ tin cậy giảm dần / IoU cao nhất).
  - Một `gt_small_person` không khớp được với bất kỳ dự đoán `yolo26n-seg.pt` nào ở `conf >= 0.30` và `IoU >= 0.50` được tính là **missed small person (FN)**.

---

## 4. Phương pháp Baseline & Proposed (Đóng băng trước khi mở GT)

### 4.1. Baseline (Random Sampling)
- Lấy mẫu ngẫu nhiên không hoàn lại `K = 30` ảnh từ 160 ảnh POOL (đã sắp xếp tăng dần theo `image_id`) bằng `random.Random(16).sample(..., 30)` (`seed = 16`).
- Đầu ra khóa cứng: `artifacts/baseline_locked.csv` (`rank,sample_id,image_id,seed=16`).

### 4.2. Proposed (SAHI-480 Disagreement Mining + Secondary Tie-Breaker)
- **Bộ khai thác chính:** `yolo26n-seg.pt` kết hợp **SAHI** với tham số cố định từ kết quả DEV:
  - `tile_size = 480`
  - `overlap_ratio = 0.20`
  - `aux_conf = 0.25`
  - `match_iou = 0.50`
- **Căn cứ lựa chọn trên DEV (`reports/dev_correlation.json`):**
  - `sahi_480` đạt **F1 = 0.8000** (Precision = 1.0000, Recall = 0.6667, vượt trội `sahi_320` với F1 = 0.7273).
  - Hệ số tương quan hạng Spearman giữa `sahi_480_score` và số `missed_small_persons` trên DEV đạt **ρ = +0.8260** (`rho = 0.825971`, `p = 5.34e-11`, `n = 40`).
- **Quy tắc xếp hạng & phá vỡ đồng hạng (Deterministic Ranking & Tie-breaking):**
  1. Khóa chính: `sahi_480_score` (`mining_score`) **giảm dần**.
  2. Khóa phụ (khi `sahi_480_score == 0` hoặc đồng điểm): `yolo_detected_persons` (`yolo_person_count`, DEV Spearman **ρ = +0.4833**, `p = 0.00158`) **giảm dần**.
  3. Khóa cuối (đảm bảo tất định tuyệt đối): `image_id` **tăng dần**.
- Đầu ra khóa cứng: `artifacts/proposed_locked.csv` (`rank,sample_id,image_id,sahi_score,disagreement_count,yolo_person_count`).

---

## 5. Quy tắc Chống Rò rỉ Dữ liệu (Anti-Leakage Rules)

1. **Cách ly tuyệt đối nhãn POOL:** Trong suốt quá trình phát triển pipeline, chạy detector, chạy SAHI mining, xếp hạng và đóng băng lựa chọn, **NGHIÊM CẤM** đọc, truy cập hoặc tham chiếu `private_gt/annotations_pool.json`.
2. **Chỉ sử dụng đầu vào công khai hợp lệ:** Pipeline chọn mẫu `src/select.py` chỉ được phép đọc `public_pool/metadata.json`, `artifacts/pool_yolo_preds.json`, và `artifacts/pool_sahi_480.json`.
3. **Khóa SHA-256 trước khi đánh giá:** Mọi tệp lựa chọn (`baseline_locked.csv`, `proposed_locked.csv`), `public_pool/metadata.json`, và tài liệu `docs/PROTOCOL.md` phải được băm SHA-256 và ghi nhận vào `artifacts/selection_hashes.json` cùng `artifacts/frozen_protocol.json` trước bước chấm điểm với `private_gt`.

---

## 6. Sáu Giới hạn Đã Biết của Giao thức (6 Known Protocol Limitations)

1. **Kích thước mẫu nhỏ (Small Sample Size, N=40/160):** Tập DEV chỉ gồm 40 ảnh (trong đó chỉ 6 ảnh có `small person`, tổng cộng 23 hộp GT nhỏ) và tập POOL gồm 160 ảnh; khoảng tin cậy thống kê tương đối rộng.
2. **Độ phân giải COCO so với kích thước lát cắt 480 (COCO Resolution vs Tile 480):** Ảnh COCO `val2017` thường có cạnh lớn nhất ~640 px, nên lát cắt `tile_size=480` chỉ phóng đại nhẹ (~1.33x) so với suy luận toàn ảnh `imgsz=640`.
3. **Khả năng phơi nhiễm dữ liệu tiền huấn luyện (Potential Pretrained Benchmark Exposure on COCO val2017):** Trọng số `yolo26n-seg.pt` được tiền huấn luyện trên hệ sinh thái COCO; dù không huấn luyện thêm trong lab, mức độ phản ứng trên tập `val2017` có thể mang tính lạc quan nhẹ so với dữ liệu ngoài phân phối hoàn toàn.
4. **Phân tách không theo ngữ cảnh cảnh quay (`group_id=unknown` Non-Scene Split):** COCO `val2017` không cung cấp `group_id` theo chuỗi video/cảnh quay nên việc tách DEV/POOL chỉ dựa trên `image_id` và kiểm tra trùng pixel/phash, chưa đảm bảo cô lập tuyệt đối các bối cảnh chụp gần giống nhau.
5. **Đánh đổi dung lượng đầu phân đoạn (Seg-Head Capacity Trade-off):** `yolo26n-seg.pt` là mô hình nano tích hợp cả nhánh detection và segmentation; việc chia sẻ năng lực biểu diễn cho nhánh mask có thể làm giảm độ nhạy với các đối tượng người siêu nhỏ (`height < 32` px).
6. **Đánh đổi ngưỡng tự tin phụ trợ (`aux_conf=0.25` vs `conf=0.30`):** Việc hạ ngưỡng SAHI xuống `0.25` (thấp hơn ngưỡng xác minh `0.30`) giúp tăng khả năng phát hiện ứng viên bị bỏ sót, nhưng đồng thời tạo ra rủi ro tăng dương tính giả nếu không được kiểm soát chặt bằng `tile_size=480` và bước đối chiếu IoU.

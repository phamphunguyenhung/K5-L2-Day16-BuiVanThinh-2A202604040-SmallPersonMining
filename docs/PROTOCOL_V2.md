---
status: ACTIVE_SSOT
ttl: permanent
owner: A09
created: 2026-11-30
expires: never
---

# ĐẶC TẢ GIAO THỨC PROTOCOL V2 (`PedMine` — M38 Framework)

> **Tóm tắt:** Tài liệu này là chuẩn mực kỹ thuật đầy đủ cho **Protocol V2** trên nhánh `research/protocol-v2` (cấu hình chuẩn hóa tại `configs/protocol_v2.yaml`). Mọi thành viên (Thịnh — dữ liệu, Hưng — giao thức & benchmark, Bảo — kiểm chứng CVAT) tuân thủ thống nhất 7 phần dưới đây trước khi mở nhãn kiểm định mới.

---

## 1. Hợp đồng Dữ liệu & Cổng Chất lượng (`Dataset Contract V2`)

Triển khai tại `src/protocol/dataset_contract.py` (`QualityGateConfig`, `run_data_quality_gate`). Mọi bộ dữ liệu nộp cho V2 (cụ thể là bộ dữ liệu độc lập mới của **Bùi Văn Thịnh**) phải qua **9/9 kiểm định tự động**:

| Hạng mục | Ngưỡng bắt buộc (`configs/protocol_v2.yaml`) | Ý nghĩa thực tế |
| :--- | :--- | :--- |
| **Số lượng ảnh (`image_count`)** | `expected_total_images = 200` (`40 dev`, `160 pool` — hoặc khai báo tường minh nếu mở rộng) | Đủ số lượng mẫu tối thiểu và đúng tỷ lệ DEV / POOL. |
| **Tồn tại tệp (`missing_files`)** | `0` ảnh thiếu trên đĩa | Toàn bộ ảnh trong manifest phải đọc được đường dẫn vật lý. |
| **Toàn vẹn ảnh (`pil_integrity_and_dimensions`)** | `PIL verify()` + `load()` pass `100%`, khớp `(width, height)` | Loại bỏ ảnh hỏng byte hoặc sai siêu dữ liệu kích thước. |
| **Quyền sử dụng (`rights_status`)** | Cấm tuyệt đối: `restricted`, `unknown`, `rejected`, `violation`, `copyright_claimed` | Chỉ nhận ảnh có giấy phép hợp lệ (`allowed` / `cc-by-4.0`). |
| **Chống trùng lặp nội bộ (`duplicate_rate`)** | `max_duplicate_rate = 0.0` (trùng `SHA-256` hoặc `pHash` Hamming `<= 4`) | Không để cùng một bức ảnh (hoặc bản nén lại) xuất hiện 2 lần. |
| **Chống trùng DEV ↔ POOL (`cross_split_overlap`)** | `max_cross_split_overlap = 0` (theo `image_id`, `file_name`, `sha256`, `pHash <= 4`) | Không rò rỉ mẫu giữa tập phát triển và kho ứng viên. |
| **Chống tái sử dụng V1 (`cross_version_overlap`)** | `max_cross_version_overlap = 0` đối chiếu với `data/selected_200_meta.json` | Cấm dùng lại 200 ảnh V1 (vì nhãn V1 POOL đã mở). |
| **Phủ & Phân bố DEV (`dev_small_person_coverage_and_concentration`)** | `coverage >= 0.20` và `concentration <= 0.35` | Ít nhất 20% ảnh DEV có người nhỏ và không 1 ảnh nào chiếm `> 35%` tổng số hộp nhỏ (tránh lệch như V1 DEV chỉ đạt `15.0%` coverage và `39.1%` concentration). |
| **Sạch nhãn công khai (`public_pool_zero_gt_leakage`)** | `0` tệp chứa token `annotation/gt` và `0` khóa JSON GT trong `public_pool/` | Đảm bảo kho POOL công khai hoàn toàn mù nhãn trước khi khóa danh sách. |

---

## 2. Phân loại Người nhỏ 6 Tầng (`Small Person 6-Bin Taxonomy`)

Định nghĩa đối tượng mục tiêu (`target_failure`): nhãn `person` hợp lệ (`category_id == 1` trong COCO / `person_class_id = 0` trong YOLO), **không phải đám đông gộp (`iscrowd == 0`)**, khung bao hợp lệ (`w > 0, h > 0`), và có **chiều cao pixel trên ảnh gốc thỏa `0 < height < 32` px**.

Để không bị che mờ bởi con số trung bình, `src/protocol/matching.py` (`HEIGHT_BINS`) chia toàn bộ nhãn `person` thành **6 bin không chồng lấn** theo chiều cao `h` (px):

| Tên bin | Khoảng chiều cao `h` (px) | Nhóm mục tiêu? | Thực đo Baseline `yolo26n-seg` (`imgsz=640`) trên V1 DEV (`N=40`) |
| :--- | :---: | :---: | :--- |
| `ultra_tiny` | `[0, 8)` | **Có (`< 32 px`)** | `3` hộp GT · `0` TP · **`3` FN (`100.00%` bỏ sót)** |
| `tiny` | `[8, 16)` | **Có (`< 32 px`)** | `8` hộp GT · `1` TP · **`7` FN (`87.50%` bỏ sót)** |
| `small` | `[16, 24)` | **Có (`< 32 px`)** | `5` hộp GT · `1` TP · **`4` FN (`80.00%` bỏ sót)** |
| `upper_small` | `[24, 32)` | **Có (`< 32 px`)** | `7` hộp GT · `3` TP · **`4` FN (`57.14%` bỏ sót)** |
| *Tổng `Small Person`* | **`(0, 32)`** | **Mục tiêu Lab A** | **`23` hộp GT · `5` TP · `18` FN (`78.26%` bỏ sót trên `6/40` ảnh)** |
| `medium` | `[32, 64)` | Đối chứng ngoài mục tiêu | `26` hộp GT · `16` TP · `10` FN (`38.46%` bỏ sót) |
| `large` | `[64, ∞)` | Đối chứng ngoài mục tiêu | `40` hộp GT · `33` TP · `7` FN (`17.50%` bỏ sót) |

> **Quy tắc cốt lõi (`match_all_persons_before_height_filter = true`):** Luôn thực hiện ghép 1-1 trên **toàn bộ** nhãn `person` hợp lệ (kể cả `medium` và `large`) **trước khi** lọc nhóm `0 < h < 32` px. Nếu lọc nhỏ trước rồi mới ghép, một dự đoán vốn đã khớp với người `medium` (`33 px`) có thể bị "tái sử dụng trái phép" để khớp cho một người nhỏ (`30 px`) đứng cạnh, làm sai lệch số FN!

---

## 3. Hợp đồng Mô hình Mục tiêu (`Target Detector Contract`)

| Tham số | Giá trị khóa cứng (`configs/protocol_v2.yaml`) | Ghi chú |
| :--- | :--- | :--- |
| **Tên mô hình & trọng số** | `yolo26n-seg.pt` (`D:/07-Competitions-Hackathons/vinai20k/yolo26n-seg.pt`) | Không fine-tune / không đổi trọng số trong bài lab mining. |
| **Mã băm SHA-256 trọng số** | `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f` | Kiểm chứng cố định trên mọi script V1 & V2. |
| **Kích thước suy luận chuẩn** | `imgsz = 640` | Độ phân giải baseline để định nghĩa lỗi bỏ sót. |
| **Ngưỡng tin cậy xác minh** | `conf >= 0.30` | Dùng cho xác minh GT và làm đường chuẩn phát hiện. |
| **Ngưỡng IoU xác minh** | `iou_verify = 0.50` | Điều kiện ghép 1-1 hợp lệ (`IoU >= 0.50`). |
| **Lớp mục tiêu** | `person_class_id = 0` (YOLO) ↔ `category_id = 1` (COCO) | Chỉ xét lớp người, bỏ qua `iscrowd = 1`. |

---

## 4. Bộ Khớp Nhãn: Greedy (`greedy_conf`) vs Hungarian (`hungarian`)

Triển khai trong `src/protocol/matching.py` và kiểm chứng qua 10 tình huống biên trực quan tại `evidence/charts/matching_cases/`:

1. **Chính sách chính — `greedy_conf` (`match_greedy_conf`):**
   - Lọc các dự đoán hợp lệ có `conf >= 0.30`.
   - Sắp xếp dự đoán theo **`conf` giảm dần** (đồng hạng giữ nguyên thứ tự chỉ số gốc).
   - Mỗi dự đoán chọn **1 GT chưa ghép có `IoU` cao nhất**; nếu `IoU >= 0.50` thì chốt cặp 1-1.
   - *Ưu điểm:* Chuẩn xác theo thông lệ COCO/detector ưu tiên dự đoán tự tin cao trước, nhanh và tất định 100%.
2. **Chính sách kiểm chứng nhạy — `hungarian` (`match_hungarian`):**
   - Giải bài toán ghép cặp cực đại tổng `IoU` toàn cục bằng `scipy.optimize.linear_sum_assignment(-iou_matrix)`, sau đó chỉ giữ cặp có `IoU >= 0.50`.
   - *Vai trò trong V2:* Dùng để kiểm tra chéo xem kết quả `small_fn` có bị phụ thuộc vào thứ tự tham lam ở các cụm người đứng sát nhau hay không. (Trên V1 DEV `N=40`, cả `greedy_conf` và `hungarian` cho kết quả giống hệt nhau: `23` small GT, `5` TP, `18` FN trên `6` ảnh).

---

## 5. Khung Thi đấu Phương pháp `M00–M07` & Thước đo M38

Protocol V2 định nghĩa **8 slot phương pháp (`M00`–`M07`)** trong `configs/protocol_v2.yaml`, đánh giá cùng lúc trên các mức ngân sách **`K ∈ {5, 10, 20, 30}`** và **4 họ chỉ số M38** (`src/metrics/evaluator.py`, chi tiết công thức tại `docs/METRIC_DICTIONARY.md`):

### 5.1. Cấu trúc các Nhóm Phương pháp (`M00`–`M07`)
- **`M00` (Baseline — Khóa cứng):** Lấy mẫu ngẫu nhiên không hoàn lại (`Random Sampling`, `seed=16`), làm mốc đối chứng bắt buộc.
- **`M01`–`M07` (7 Ứng viên Mining V2 trên DEV Tournament):** Bao phủ các hướng nghiên cứu từ `docs/TECHNICAL_RESEARCH_V2.md` và benchmark GPU thực đo trong `artifacts/v2_dev_benchmark_timings.json`:
  - Nhóm tham chiếu V1: **SAHI-480** (`tile=480, overlap=0.20, aux_conf=0.25`) + tie-breaker `yolo_person_count`.
  - Nhóm Low-Conf Proxy (~0 chi phí thêm): **1-pass `imgsz=640`, `conf=0.05`** (`p50 = 25.5 ms`).
  - Nhóm High-Res 1-pass (kiểm chứng *Resolution Effect*): **`imgsz=960`** (`p50 = 41.2 ms`) và **`imgsz=1280`** (`p50 = 65.1 ms`).
  - Nhóm Tuned SAHI: **`tile=224`** (`p50 = 294.9 ms`, `10.53` tiles/ảnh) và **`tile=160`** (`p50 = 485.4 ms`, `17.85` tiles/ảnh).
  - Nhóm **Cascade / Hybrid + Exploration Quota**: Tầng 1 chạy 1-pass rẻ (`640`/`lowconf`) để lọc ảnh nghi ngờ sang tầng 2 (`High-Res 1280` hoặc `SAHI 224/160`), kèm tỷ lệ thăm dò cố định (exploration quota) cho ảnh im lặng.

### 5.2. Bốn Trục Chỉ số M38 Bắt buộc
1. **Image-level Mining:** `Yield@K` (`K=5,10,20,30`), `Delta Yield`, `Lift@K`, `AP Ranking`, `Spearman rho`.
2. **Object-level Detection & Recovery:** `Small Person Recall`, `Small Person FN Rate`, `FN Recovery Rate`, `Recovery Precision`, `Recovery F1`, `Per-height-bin FN Rate` (6 bin).
3. **Compute Efficiency:** `p50_ms`, `p95_ms`, `throughput_ips`, `total_s`, `peak_vram_mb`, `forward_passes`, `tiles`.
4. **Annotation Efficiency (Human-in-the-loop, giả định `45s/ảnh`):** `confirmed_fn_images_per_30`, `confirmed_fn_boxes_per_30`, `images_per_discovery`, `review_hours`, `verified_discoveries_per_hour`.

---

## 6. Danh sách Kiểm tra Đóng băng Trước khi Mở POOL Mới (`Freeze Checklist` cho Dữ liệu Thịnh)

Trước khi chạm vào nhãn bí mật của bộ POOL mới do **Bùi Văn Thịnh** cung cấp, bắt buộc tích đủ **6/6 mục** sau:

- [ ] **1. Chạy Data Quality Gate:** `run_data_quality_gate(...)` đạt **9/9 PASS** (`reports/DATASET_ACCEPTANCE_V2.md` cập nhật cho bộ mới), đặc biệt `cross_version_overlap = 0` với V1 và `public_pool_zero_gt_leakage = True`.
- [ ] **2. Chốt phương pháp thắng cuộc trên DEV:** Hoàn tất DEV tournament trên tập DEV mới (tuyệt đối không mở POOL), chọn **1 phương pháp V2 duy nhất** kèm tie-breaker tất định.
- [ ] **3. Đóng băng cấu hình:** Cập nhật thông số chốt vào `configs/protocol_v2.yaml` và ghi rõ quy tắc xếp hạng.
- [ ] **4. Xuất & khóa danh sách Top-`K`:** Chạy `M00` (Baseline) và phương pháp V2 trên `public_pool` không nhãn, xuất CSV Top-`K` (`K=30`, cùng các lát cắt `K=5,10,20`).
- [ ] **5. Ghi SHA-256 & Commit Git:** Băm SHA-256 toàn bộ danh sách Top-`K`, metadata public pool và `configs/protocol_v2.yaml` vào tệp lock, tạo Git commit đóng băng trước khi đọc GT.
- [ ] **6. Chạy kiểm định 1 lần duy nhất (`Single-Pass Verify`):** Script kiểm định tự động kiểm tra khớp SHA-256 rồi mới đọc nhãn GT POOL mới để xuất bảng kết quả chính thức.

---

## 7. Hướng dẫn Bàn giao Kiểm duyệt Mù trên CVAT cho Bảo (`CVAT Blind-Review Handoff`)

Thành viên **Bảo** thực hiện kiểm chứng trực quan trên CVAT (`https://cvat.edufun.ai`) theo quy trình **kiểm duyệt mù (blind review)** để tránh thiên vị phương pháp:

1. **Làm mới token & kết nối an toàn:**
   - Đăng nhập lại `https://cvat.edufun.ai`, cập nhật token vào tệp bí mật cục bộ `.env.local` (file nằm trong `.gitignore`, **tuyệt đối không commit lên Git**).
2. **Chuẩn bị gói XML mù nguồn gốc:**
   - Gộp tập hợp duy nhất (union) các ảnh Top-`K` của Baseline (`M00`) và Proposed V2, **xáo trộn ngẫu nhiên thứ tự frame** và **ẩn tên phương pháp (`baseline`/`proposed`)** khỏi tên ảnh và thẻ mô tả trên giao diện CVAT.
   - Tải lên tệp chuẩn **CVAT for images 1.1** gồm 3 lớp gợi ý: `YOLO_PRED` (dự đoán baseline `imgsz=640, conf>=0.30`), `SAHI_CANDIDATE` / `V2_CANDIDATE` (ứng viên do bộ khai thác phát hiện), và khung rà soát.
3. **Quy tắc chấm mù từng frame:**
   - Mở từng ảnh, quan sát toàn ảnh (zoom vào vùng xa/nền) để tìm **người thật có chiều cao `< 32 px`** mà `YOLO_PRED` không phủ trúng (`IoU < 0.50`).
   - Phân biệt rõ **FN thật** (người thật bị sót → vẽ/xác nhận `MISSED_SMALL_PERSON`) với **FP của miner** (cột đèn, tượng, áp phích như ca `image_id=225670` → bác bỏ, không gắn nhãn người).
   - Cập nhật kết quả `verified` (`true`/`false`) và ghi chú vào bảng theo dõi kiểm duyệt (ví dụ `artifacts/cvat_review_frames.csv`).
4. **Hoàn tất nghiệm thu:**
   - Chỉ sau khi toàn bộ frame không còn trạng thái `PENDING_BAO_REVIEW`, tổng hợp tỷ lệ xác minh thủ công để đối chiếu với kết quả tự động và cập nhật `status` trong `submission.json` từ `partial` sang `completed`.

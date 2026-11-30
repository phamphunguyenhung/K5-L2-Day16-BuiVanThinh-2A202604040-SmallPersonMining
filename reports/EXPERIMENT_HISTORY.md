---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# LỊCH SỬ THỰC NGHIỆM — PROTOCOL V1 & CHUYỂN TIẾP SANG PROTOCOL V2 (TEAM T048 · DAY 16 LAB A)

> **Mục đích tài liệu:** Ghi chép đầy đủ, trung thực và có thể kiểm chứng lịch sử thực nghiệm từ **Protocol V1** (nhánh `main`) sang **Protocol V2** (nhánh `research/protocol-v2`), khóa ranh giới chống rò rỉ dữ liệu đối với tập V1 POOL đã mở nhãn, và làm rõ sự khác biệt đơn vị đo trên tập V1 DEV.

---

## 1. Tóm tắt Chuyển tiếp V1 → V2

| Hạng mục | Protocol V1 (`main`) | Protocol V2 (`research/protocol-v2`) |
| :--- | :--- | :--- |
| **Mốc Git tham chiếu** | Khóa danh sách: `783aabb` · Hoàn tất nộp V1: `2caafa7` | Nhánh `research/protocol-v2` (phát triển từ `2caafa7`) |
| **Nguồn dữ liệu V1** | 200 ảnh COCO `val2017` (`seed=16`): **40 DEV** / **160 POOL** | Chỉ sử dụng **40 ảnh DEV** cho tournament & benchmark |
| **Trạng thái V1 POOL** | **Đã mở `private_gt/annotations_pool.json` và chấm điểm** | **CẤM TÁI SỬ DỤNG** để chọn phương pháp/siêu tham số V2 |
| **Mô hình mục tiêu** | `yolo26n-seg.pt` (SHA-256: `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f`, rút gọn `361fbfab...`) | Giữ nguyên `yolo26n-seg.pt` (`361fbfab...`, `imgsz=640`, `conf>=0.30`) |
| **Phạm vi đánh giá hiện tại** | Đã hoàn tất đối chứng Baseline vs Proposed (`K=30` trên V1 POOL) | **DEV-only tournament** (40 ảnh) trong lúc chờ bộ dữ liệu độc lập mới của **Bùi Văn Thịnh** |

---

## 2. Hồ sơ Chi tiết Protocol V1 (`main`, Commit `2caafa7`)

### 2.1. Thiết lập Dữ liệu, Định nghĩa Lỗi & Giao thức Khóa
- **Dữ liệu nguồn:** 200 ảnh trích từ **COCO 2017 Validation** (`instances_val2017.json`), chia ngẫu nhiên có kiểm soát với `seed=16`:
  - **DEV (`N = 40` ảnh):** Dùng để thăm dò, đo tương quan Spearman, so sánh SAHI-320 vs SAHI-480 và chốt quy tắc xếp hạng.
  - **POOL (`N = 160` ảnh):** Tách biệt hoàn toàn giữa `public_pool/` (chỉ ảnh + metadata không nhãn) và `private_gt/annotations_pool.json` (nhãn đối chứng bí mật).
  - **Kiểm tra trùng lặp:** Đã kiểm tra bằng `SHA-256` nhị phân và `pHash` trong `src/split_data.py` → **0 cặp ảnh trùng lặp** giữa DEV và POOL.
- **Định nghĩa đối tượng mục tiêu (`target_failure`):**
  - Nhãn `person` hợp lệ (`category_id == 1`, `iscrowd == 0`).
  - Kích thước người nhỏ: chiều cao khung bao trên ảnh gốc thỏa **`0 < height < 32` px**.
  - Bị bỏ sót (False Negative — FN): không khớp được với bất kỳ dự đoán nào của `yolo26n-seg.pt` (`imgsz=640`, `conf >= 0.30`) theo quy tắc khớp tham lam 1-1 (`IoU >= 0.50`, duyệt theo `confidence` giảm dần).
  - Đơn vị đánh giá chính (`evaluation_unit = "image"`): một ảnh được xác minh dương tính (`verified = true`) khi chứa **ít nhất 1 `missed_small_person`**.
- **Quy trình khóa chống rò rỉ:**
  - Tại commit **`783aabb`** (*"Freeze protocol and lock Baseline/Proposed top-30 before opening POOL GT"*), nhóm khóa cứng `docs/PROTOCOL.md`, `artifacts/baseline_locked.csv` (`4f784a21...`), `artifacts/proposed_locked.csv` (`43f10b96...`), và `artifacts/selection_hashes.json`.
  - Tại commit **`2caafa7`** (*"Complete Protocol V1 submission, verification, CVAT bundle, and QC report"*), nhóm hoàn tất chạy `src/verify.py`, xuất `evidence/selected.csv`, `reports/EXPERIMENT_RESULTS.md`, `reports/DATA_LEAKAGE_AUDIT.md`, `reports/QC_REPORT.md` và gói CVAT XML 1.1 (`53` ảnh union).

### 2.2. Kết quả Đối chứng V1 trên Tập POOL (`N = 160`, Ngân sách `K = 30`)

| Chỉ số đánh giá (`src/verify.py`) | Baseline (Random, `seed=16`) | Proposed (SAHI-480 + `yolo_person_count` tie-breaker) | Chênh lệch (Proposed − Baseline) |
| :--- | :---: | :---: | :---: |
| **Số ảnh được chọn (`selected`)** | 30 | 30 | 0 |
| **Ảnh xác minh có lỗi (`verified_true`)** | **4 / 30** | **13 / 30** | **+9 ảnh** |
| **Ảnh không có lỗi (`verified_false`)** | 26 / 30 | 17 / 30 | −9 ảnh |
| **Tỷ lệ phát hiện lỗi (`yield`)** | **13.33%** | **43.33%** | **+30.00 pp** (gấp **3.25×**) |
| **Tổng số người nhỏ bị bỏ sót (`total_missed_small_persons`)** | **22** | **54** | **+32 người nhỏ** (gấp **2.45×**) |

- **Phân rã hai tầng của Proposed trên V1 POOL:**
  1. **Tầng 1 — Bất đồng SAHI-480 (`sahi_score > 0`, Rank 1–11):** `7 / 11` ảnh (`63.64%`) được xác minh `verified_true`, đóng góp **`36 / 54` (`66.67%`)** tổng số người nhỏ bị bỏ sót.
  2. **Tầng 2 — Tie-breaker `yolo_person_count` giảm dần (`sahi_score == 0`, Rank 12–30):** `6 / 19` ảnh (`31.58%`) được xác minh `verified_true`, đóng góp thêm **`18 / 54`** người nhỏ bị bỏ sót.
- **Tập hợp giao (Union):** `53` ảnh duy nhất (`30 + 30 - 7` ảnh trùng lặp).
- **Trạng thái CVAT của V1 (`QC_REPORT.md`):** Gói XML (`artifacts/cvat_t048_export.xml`, 53 ảnh) đã sinh hợp lệ và pass `8/8` unit test (`tests/test_cvat_export.py`), nhưng upload tự động lên `https://cvat.edufun.ai` bị `HTTP 401` (token hết hạn) nên `submission.json` V1 giữ trung thực trạng thái `status = "partial"`.

---

## 3. Tuyên bố Bắt buộc về Tính Không thể Tái sử dụng V1 POOL

> [!CAUTION]
> **QUY TẮC CẤM TÁI SỬ DỤNG V1 POOL (NON-REUSABLE TEST SET RULE):**
> Trong Protocol V1 trên nhánh `main` (commit `2caafa7`), tệp nhãn kiểm định **`private_gt/annotations_pool.json` (160 ảnh V1 POOL) ĐÃ ĐƯỢC MỞ VÀ XÁC MINH**.
>
> Vì nhãn của 160 ảnh V1 POOL đã lộ vào báo cáo, bảng lỗi và nhận thức của nhóm nghiên cứu:
> 1. **TUYỆT ĐỐI KHÔNG ĐƯỢC PHÉP** dùng V1 POOL để tuyển chọn phương pháp (method selection), so sánh biến thể (ablation), tinh chỉnh ngưỡng (`conf`, `tile_size`, `overlap`, ROI gate), hay chọn thuật toán thắng cuộc cho Protocol V2.
> 2. Mọi kết quả chạy thử trên V1 POOL sau thời điểm `2caafa7` (nếu có) chỉ mang giá trị chẩn đoán hậu kiểm (post-hoc audit), **không được công nhận là bằng chứng tổng quát hóa độc lập**.
> 3. Protocol V2 chỉ được phép công nhận bằng chứng kiểm định cuối cùng trên **bộ dữ liệu độc lập mới** do **Bùi Văn Thịnh** chuẩn bị (chưa từng mở GT trong quá trình thiết kế V2).

---

## 4. Giải trình Rõ ràng Sự khác biệt Đơn vị trên V1 DEV (`N = 40`)

Trong báo cáo DEV của V1 (`reports/CORRELATION.md`, `reports/dev_correlation.json`), hai con số **`0.6667` (`4/6`)** và **`88.89%` (`16/18`)** đều xuất hiện cho cả SAHI-320 và SAHI-480 nhưng đo **hai đơn vị (unit) hoàn toàn khác nhau**. Nhằm tránh nhầm lẫn khi đối chiếu sang Protocol V2, cần phân biệt rành mạch:

| Đại lượng trong V1 DEV | Giá trị SAHI-480 | Công thức & Tử số / Mẫu số | Đơn vị đo (Unit) | Ý nghĩa thực nghiệm |
| :--- | :---: | :---: | :---: | :--- |
| **Image-level Mining Recall (`recall`)** | **0.6667 (66.67%)** | `4 / 6` ảnh dương tính | **Ảnh (Image-level)** | Trong 6 ảnh DEV có ít nhất 1 `missed_small_person`, SAHI-480 gắn cờ (`sahi_score > 0`) được **4 ảnh** (`44590`, `74646`, `252716`, `374545`) và bỏ lỡ **2 ảnh** (`385190`, `411754` — mỗi ảnh chỉ có đúng 1 hộp FN nhỏ). |
| **Object-level FN Box Recovery (`fn_box_yield`)** | **0.8889 (88.89%)** | `16 / 18` hộp FN nhỏ | **Đối tượng / Box (Object-level)** | Trong tổng số **18** `missed_small_persons` trên toàn bộ tập DEV, 4 ảnh được SAHI-480 gắn cờ chứa tới **16 hộp FN nhỏ** (`1 + 6 + 2 + 7 = 16`), chỉ bỏ lỡ `2` hộp nằm ở 2 ảnh âm tính giả (`385190` và `411754`). |

- **Hệ quả quan trọng cho V2:**
  - Nếu đánh giá **đúng trọng tâm xếp hạng ảnh để gửi gán nhãn (`evaluation_unit = image`)**, chỉ số chuẩn là **Image-level Recall (`4/6 = 66.67%`)**, **Precision (`4/4 = 100.00%`)**, **F1 (`0.8000`)**, và xếp hạng top-`K` theo ảnh.
  - Chỉ số **Object-level FN Box Recovery (`16/18 = 88.89%`)** giải thích *vì sao* tuy bỏ lỡ `2/6` ảnh có `1` lỗi đơn lẻ, phương pháp vẫn thu hồi được phần lớn khối lượng hộp người nhỏ bị bỏ sót (các ảnh đông người nhỏ thường tạo điểm bất đồng cao hơn rõ rệt).
  - Trong Protocol V2, mọi bảng benchmark trên DEV bắt buộc phải ghi rõ cả hai cột (`Image-level` vs `Object-level`) kèm tử số/mẫu số tường minh, không gộp chung khái niệm "Recall".

### Bảng tham chiếu nhanh các chỉ số V1 DEV (`N = 40`, `reports/dev_correlation.json`)
- Tổng số ảnh DEV: `40` | Ảnh có GT `person`: `20` | Ảnh có `gt_small_persons > 0`: `6` | Tổng `gt_small_persons`: `23` | Tổng `missed_small_persons`: `18` (`78.26%`).
- Spearman $\rho$ với `missed_small_persons` (`n = 40`):
  - `sahi_480_score`: **$\rho = +0.8260$** (`p = 5.34e-11`)
  - `sahi_320_score`: **$\rho = +0.7284$** (`p = 9.92e-08`)
  - `yolo_detected_persons`: **$\rho = +0.4833$** (`p = 1.58e-03`)

---

## 5. Phạm vi & Kỷ luật của Protocol V2 (`research/protocol-v2`)

Trong giai đoạn chờ **Bùi Văn Thịnh** hoàn thiện bộ dữ liệu kiểm định độc lập mới (thay thế hoàn toàn V1 POOL đã mở nhãn), mọi hoạt động nghiên cứu trên nhánh `research/protocol-v2` tuân thủ 4 nguyên tắc sau:

1. **DEV-only Tournament & Benchmarking:** Toàn bộ thử nghiệm thuật toán mới (cải tiến slicing, chiến lược adaptive/ROI-gating, dense fusion/scoring, tie-breaker, kiểm soát chi phí latency/VRAM/cascade) **chỉ được chạy và so sánh trên 40 ảnh DEV** (`data/dev/annotations_dev.json`).
2. **Đo lường đa chiều bắt buộc trên DEV:** Mỗi ứng viên V2 phải báo cáo đồng thời:
   - Hiệu năng mining ở mức ảnh (`Image-level Precision / Recall / F1`, Spearman $\rho$, Top-`k` yield trên DEV với ghi chú cỡ mẫu nhỏ `N=40`, `6` ảnh dương tính).
   - Hiệu năng ở mức đối tượng (`Object-level FN Box Recovery` trên `18` hộp FN).
   - Chi phí tính toán thực nghiệm (số lượng tile trung bình/ảnh, latency mỗi ảnh, VRAM đỉnh, so với Baseline 1-pass `imgsz=640` và V1 SAHI-480).
3. **Chống Overfitting trên 40 ảnh DEV:** Vì DEV chỉ có `6` ảnh dương tính, mọi thiết kế V2 phải có cơ chế giải thích được về mặt nguyên lý (không tinh chỉnh siêu tham số phức tạp khớp cứng vào 6 ảnh DEV) và ưu tiên phương pháp kiểm soát chi phí rõ ràng.
4. **Đóng băng trước khi mở POOL mới:** Chỉ sau khi kết thúc DEV tournament, chốt một giao thức V2 duy nhất và ghi nhận mã băm SHA-256 trên bộ dữ liệu mới của Thịnh, nhóm mới được mở nhãn kiểm định mới một lần duy nhất để báo cáo kết quả V2 chính thức.

<div align="center">

# PedMine — Small Person False Negative Mining

**AI20K Cohort 5 · Level 2 · Day 16 · Track A · Team T048**

[![Status](https://img.shields.io/badge/Submission-partial_(PENDING__BAO__REVIEW)-amber)](#10--cvat-evidence-gallery)
[![Tests](https://img.shields.io/badge/Unit_Tests-48%2F48_PASS-brightgreen)](#12--reproduce)
[![Detector](https://img.shields.io/badge/Target_Model-yolo26n--seg.pt_(640px)-blue)](#04--problem-definition)
[![Protocol](https://img.shields.io/badge/Anti--Leakage-SHA--256_Locked-informational)](#06--scientific-protocol)

*Khai thác bất đồng không cần nhãn (Label-Free Disagreement Mining) giữa suy luận toàn ảnh và lát cắt phóng đại SAHI nhằm phát hiện sớm các ảnh chứa **người kích thước nhỏ (`0 < height < 32 px`)** bị mô hình `yolo26n-seg.pt` bỏ sót, giúp tối ưu ngân sách kiểm duyệt thủ công trên CVAT.*

</div>

---

### 01 — Executive KPI Summary

<table>
  <tr>
    <td width="50%" valign="top">
      <h4 align="center">V1 Blind PoC (<code>COCO val2017</code> · 200 ảnh)</h4>
      <p align="center">
        <code>40 DEV / 160 POOL</code> · Budget <code>K = 30</code><br/>
        <b>Proposed Yield@30: <code>43.33%</code> (13/30)</b><br/>
        vs Random Baseline: <code>13.33%</code> (4/30)<br/>
        <b>+30.00 pp</b> (<b>3.25×</b>) · <code>54</code> vs <code>22</code> hộp FN
      </p>
    </td>
    <td width="50%" valign="top">
      <h4 align="center">Thịnh V2 Crowded COCO (200 ảnh chọn lọc)</h4>
      <p align="center">
        <code>50 DEV / 150 POOL</code> · Budget <code>K = 30</code><br/>
        <b>Proposed Yield@30: <code>100.00%</code> (30/30)</b><br/>
        vs Random Baseline: <code>93.33%</code> (28/30)<br/>
        <b>+6.67 pp</b> · <code>183</code> vs <code>157</code> hộp FN (<b>+26</b>) · <b>59.56%</b> FN Recovery
      </p>
    </td>
  </tr>
</table>

---

### 02 — Research Story: Tại sao cần Data Mining cho False Negative?

1. **Điểm mù của AI Pre-labeling ở kích thước `< 32 px`:** Khi chạy `yolo26n-seg.pt` toàn ảnh ở `imgsz = 640`, một người cao dưới `32 px` bị nén chỉ còn vài ô đặc trưng trên feature map, khiến độ tin cậy rơi xuống dưới ngưỡng `conf = 0.30` và biến mất hoàn toàn khỏi dự đoán.
2. **False Negative (FN) khó bắt gấp nhiều lần False Positive (FP) trên CVAT:** Một khung dự đoán nhầm (FP) hiển thị rõ ranh giới nên người kiểm duyệt chỉ mất ~2 giây để xóa. Ngược lại, một ca bỏ sót (FN) để lại vùng nền trống trơn giữa đám đông hoặc hậu cảnh phức tạp, khiến mắt người rất dễ lướt qua khi duyệt ngẫu nhiên.
3. **Khai thác dữ liệu chủ động thắng lấy mẫu ngẫu nhiên:** Thay vì kiểm tra mù toàn bộ kho ảnh với chi phí `~45 giây/ảnh`, **PedMine** dùng chính `yolo26n-seg.pt` chạy trên các lát cắt chồng lấn **SAHI** (hoặc độ phân giải cao) để tìm các vùng **bất đồng không cần nhãn (label-free disagreement)**, xếp hạng ưu tiên những ảnh giàu ca bỏ sót nhất đưa lên đầu hàng đợi CVAT.

---

### 03 — Team T048

| Thành viên | MSSV | GitHub | Vai trò & Đóng góp chính |
| :--- | :--- | :--- | :--- |
| **Bùi Văn Thịnh** *(Trưởng nhóm)* | `2A202604040` | [@buivanthinhtxt-del](https://github.com/buivanthinhtxt-del) | Nghiên cứu COCO/SAHI ([docs/RESEARCH.md](docs/RESEARCH.md)), chuẩn bị dữ liệu V1 & Thịnh V2, kiểm tra bản quyền `data_manifest.csv` & `thinh_v2_manifest.csv`, phân tích tương quan DEV. |
| **Phạm Phú Nguyễn Hưng** | `2A202604062` | [@phamphunguyenhung](https://github.com/phamphunguyenhung) | Thiết kế giao thức chống rò rỉ V1/V2 ([docs/PROTOCOL.md](docs/PROTOCOL.md), [docs/PROTOCOL_V2.md](docs/PROTOCOL_V2.md)), xây dựng framework M38, khóa SHA-256, kiểm định `src/verify.py` & `verify_thinh_v2.py`, kiểm toán [docs/RUBRIC_AUDIT.md](docs/RUBRIC_AUDIT.md). |
| **Lê Duy Bảo** | `2A202603257` | [@baodu1204](https://github.com/baodu1204) | Pipeline xuất CVAT XML 1.1 (`src/cvat_export.py`, `src/build_cvat_bundle.py`), tạo ảnh minh chứng, phân tích ca sai `225670`. *Đã import 6 task lên CVAT local (`localhost:8080`); đang chờ hoàn tất duyệt tay `PENDING_BAO_REVIEW` & đồng bộ server online.* |

---

### 04 — Problem Definition

- **Định nghĩa lỗi mục tiêu (`target_failure`):** Ảnh chứa ít nhất **1 nhãn thật `person` hợp lệ** (`category_id == 1`, `iscrowd == 0`) có chiều cao khung bao trên ảnh gốc **`0 < height < 32 px`** bị mô hình mục tiêu bỏ sót.
- **Khác biệt với chuẩn COCO `AP_small`:** COCO `AP_small` lọc theo diện tích `area < 32²` (`1024 px²`), trong khi tiêu chuẩn Day 16 Lab A dùng **chiều cao khung bao `height < 32 px`** trên ảnh gốc (phù hợp với bài toán tầm nhìn người đi bộ đứng thẳng).
- **Mô hình mục tiêu & Quy tắc khớp 1-1:**
  - Detector cố định: **`yolo26n-seg.pt`** (`imgsz = 640`, `conf >= 0.30`, `iou_nms = 0.70`).
  - Matching: Khớp tham lam 1-1 (`greedy_conf`, `IoU >= 0.50`) trên **toàn bộ** `gt_person` (`iscrowd == 0`) **trước** khi lọc `height < 32 px` (nhằm ngăn hộp lớn hoặc hộp trùng cướp cặp khớp).
- **Đơn vị đánh giá (`evaluation_unit`):** `image` — mỗi ảnh trong `K = 30` ảnh được gán `verified = true` nếu có ít nhất 1 `small_person` không được khớp 1-1.

---

### 05 — Dataset & Licensing Governance

| Thuộc tính | Protocol V1 — Blind COCO 2017 | Thịnh V2 — Crowded COCO (`DeA_data_coco200_dongnguoi`) |
| :--- | :--- | :--- |
| **Quy mô & Chia tập** | `200` ảnh (`seed = 16`): `40 DEV` / `160 POOL` | `200` ảnh chọn lọc: `50 DEV` / `150 POOL` |
| **Manifest & Bản quyền** | [data_manifest.csv](data_manifest.csv): `200/200` `rights_status=allowed`, `share_allowed=yes` | [artifacts/thinh_v2_manifest.csv](artifacts/thinh_v2_manifest.csv): `200/200` `rights_status=allowed`; **`69/200` ảnh NoDerivs (`share_allowed=review`)** (`23` DEV / `46` POOL) bị loại khỏi render công khai |
| **Khử trùng lặp nội bộ** | `0` trùng DEV–POOL (SHA-256 + `pHash`, [data/dedup_report.json](data/dedup_report.json)) | `0` trùng nội bộ & `0` trùng DEV–POOL ([reports/DATASET_ACCEPTANCE_THINH_V2.md](reports/DATASET_ACCEPTANCE_THINH_V2.md)) |
| **Công bố minh bạch (Honest Disclosures)** | `group_id = unknown` (COCO `val2017` thiếu mã cảnh quay); `license_ref` ghi chung cấp bộ dữ liệu | **Curation Bias:** Lọc GT `>= 5` người `< 40 px`/ảnh $\rightarrow$ `base_rate = 0.9733` (`146/150` POOL), nén trần `Lift@30` tối đa xuống `1.03×`. **Overlap:** Trùng **`24` ảnh** với V1 (`cross_version_overlap = 24` FAIL). |

---

### 06 — Scientific Protocol (Zero-Leakage Guarantee)

```mermaid
flowchart LR
    A["Dataset<br/>(COCO val2017)"] --> B["Hard Split<br/>DEV vs POOL<br/>(SHA-256 & pHash Dedup)"]
    B --> C["DEV-Only Mining<br/>(assert_dev_only)<br/>Tune & Tournament"]
    C --> D["SHA-256 Lock & Commit<br/>V1: 783aabb | V2: b494bb7<br/>(Before Opening GT)"]
    D --> E["Blind GT Verification<br/>1-to-1 Match IoU>=0.50<br/>conf>=0.30, 0<h<32px"]
    E --> F["CVAT Export & Review<br/>XML 1.1 + ND-Safe<br/>Human QC"]
```

- **Chống rò rỉ tuyệt đối:** Thư mục nhãn `private_gt/` (V1) và `labels_pool_LOCKED/` (Thịnh V2) được cách ly hoàn toàn khỏi quá trình khai thác. Hai danh sách Top-30 (`Baseline` vs `Proposed`) được băm **SHA-256** và khóa cứng trong Git trước khi mở nhãn kiểm định ([reports/DATA_LEAKAGE_AUDIT.md](reports/DATA_LEAKAGE_AUDIT.md), [reports/DATA_LEAKAGE_AUDIT_V2.md](reports/DATA_LEAKAGE_AUDIT_V2.md)).

---

### 07 — Proposed Method (`PedMine`)

1. **Suy luận đối chứng toàn ảnh (`imgsz = 640`, `conf >= 0.30`):** Tạo tập dự đoán chuẩn của mô hình mục tiêu `yolo26n-seg.pt`.
2. **Khai thác bất đồng bằng lát cắt SAHI (Label-Free):**
   - **V1 (`SAHI-480` + Tie-breaker):** Cắt ảnh với `tile_size = 480`, `overlap = 0.20`, `aux_conf = 0.25`; tính điểm bất đồng của các hộp SAHI không khớp với dự đoán toàn ảnh (`IoU < 0.50`). Khi `sahi_score == 0`, dùng `yolo_person_count` giảm dần làm tie-breaker tất định.
   - **Thịnh V2 (`M04_SAHI_t224`, khóa tại `b494bb7`):** Sử dụng lát cắt mịn hơn (`tile_size = 224`, `overlap = 0.20`, `aux_conf = 0.25`) nhằm tối đa hóa **tỷ lệ thu hồi hộp nhỏ (`FN Recovery Rate`)** trên đám đông dày đặc trong giới hạn ngân sách GPU POOL `<= 45s` (`44.259s` thực đo trên `150` ảnh).
3. **Mở rộng nghiên cứu M38 (DEV-only):** Đánh giá thêm các nhánh `M02_LowConf_Small` (hạ ngưỡng `conf = 0.05` một lượt chạy, chỉ `26.4 ms`), `M04_SAHI` (đa kích thước lát cắt `160..480`), và `M07_Cascade` (lọc thô trước khi cắt lát mịn).

---

### 08 — Experimental Results (Locked POOL Verification)

#### A. Protocol V1 — Blind COCO 2017 (`160 POOL`, `K = 30`, Commit `783aabb`)

| Chỉ số đánh giá (`K = 30`, đơn vị: ảnh) | Baseline (Random, `seed=16`) | Proposed (`SAHI-480` + Tie-breaker) | Chênh lệch (Proposed − Baseline) |
| :--- | :---: | :---: | :---: |
| **Ảnh có lỗi bỏ sót (`verified=true`)** | **4 / 30** | **13 / 30** | **+9 ảnh** |
| **Ảnh không có lỗi (`verified=false`)** | 26 / 30 | 17 / 30 | −9 ảnh |
| **Tỷ lệ phát hiện lỗi (`Yield@30`)** | **13.33%** | **43.33%** | **+30.00 pp** (**3.25×**) |
| **Tổng số người nhỏ bị bỏ sót (`total_missed_small_persons`)** | **22** | **54** | **+32 hộp** (**2.45×**) |

- **Đóng góp theo tầng (V1 Proposed):** Tầng 1 (`sahi_score > 0`, Rank 1–11) đạt **`7/11` (`63.64%`)** và thu hồi `36/54` hộp FN; Tầng 2 (`yolo_person_count` tie-breaker, Rank 12–30) đạt **`6/19` (`31.58%`)** và thu hồi thêm `18` hộp FN.

#### B. Thịnh V2 — Crowded COCO (`150 POOL`, `K = 30`, Commit `b494bb7`, `base_rate = 0.9733`)

| Chỉ số đánh giá (`K = 30`) | Baseline (Random, `seed=16`) | Proposed (`M04_SAHI_t224`) | Chênh lệch (Proposed − Baseline) |
| :--- | :---: | :---: | :---: |
| **Yield@5 / Yield@10** | 80.00% (`4/5`) / 80.00% (`8/10`) | **100.00%** (`5/5`) / **100.00%** (`10/10`) | **+20.00 pp** / **+20.00 pp** |
| **Yield@20 / Yield@30** | 90.00% (`18/20`) / **93.33%** (`28/30`) | **100.00%** (`20/20`) / **100.00%** (`30/30`) | **+10.00 pp** / **+6.67 pp** |
| **Lift@30** *(trần tối đa `1.03×`)* | `0.959×` | **`1.027×`** | `+0.068×` |
| **FN Recovery Rate** | `52.87%` | **`59.56%`** | **+6.70 pp** |
| **Tổng số người nhỏ bị bỏ sót (`missed_small_persons`)** | `157` | **`183`** | **+26 hộp** |
| **Hiệu suất kiểm duyệt (`45s/ảnh`)** | `74.67` ảnh lỗi/giờ | **`80.00`** ảnh lỗi/giờ | **+5.33** ảnh lỗi/giờ |

---

### 09 — Research Extensions (`DEV-only` M38 Tournament)

> **Lưu ý:** Toàn bộ bảng xếp hạng `M00–M07` và 3 biểu đồ dưới đây được đo **chỉ trên tập `DEV` (`DEV-only`)** để lựa chọn phương pháp và phân tích đánh đổi chi phí–hiệu quả, **không** dùng dữ liệu `POOL`.

- **Tournament trên Thịnh V2 DEV (`50` ảnh, `298` người `< 32 px`, Baseline bỏ sót `234/298 = 78.52%`):**
  - **`M04_SAHI_t320_o20_c25` (Top AP / Pareto Reference):** `AP Ranking = 0.999`, `Yield@30 = 1.000`, `FN Recovery = 32.5%` (`76/234`), `p50 = 163.3 ms` (giảm `67.0%` chi phí tính toán so với `t160`).
  - **`M04_SAHI_t224_o20_c25` (Frozen for Thịnh V2 POOL @ `b494bb7`):** Tăng **`FN Recovery` lên `40.6%`** (`+8.1 pp` so với `t320`) trong khi tổng thời gian chạy trên 150 ảnh POOL là **`44.259s`** (đạt ngưỡng `<= 45s`).
  - **`M02_LowConf_Small` (Single-Pass siêu nhẹ):** Đạt `33.3%` FN Recovery chỉ với `26.4 ms/ảnh` (giảm `93.9%` chi phí tính toán).
- **V3 Prototype Benchmarks (`DEV-only` — [reports/V3_PROTOTYPE_BENCHMARKS.md](reports/V3_PROTOTYPE_BENCHMARKS.md)):**
  - **`R02` ROI-Gated + Horizon-Band `SAHI-224` (`<= 3` tiles/ảnh):** Giảm `73.2–79.1%` số tile, tăng tốc **`3.22×–4.31×`** (`p50 = 68.4 ms` V1 DEV / `96.1 ms` Thịnh V2 DEV), nâng `Recovery Precision` lên **`46.2%–48.6%`** và `AP Ranking` lên **`0.7309` (V1) / `0.9934` (Thịnh V2)**.
  - **`R03` `IoA >= 0.50` Containment Filter:** Giảm `33–36%` ứng viên rác và tăng `Recovery Precision` thêm **`+7.64` đến `+12.50 pp`** (`48/48` unit tests PASS).

#### Bảng Benchmark đầy đủ 17 cấu hình trên tập Thịnh V2 DEV (`M00–M07`, 50 ảnh; chi tiết tại [reports/THINH_V2_DEV_TOURNAMENT.md](reports/THINH_V2_DEV_TOURNAMENT.md))

**Giải thích các cột chỉ số (không viết tắt):**
- **Phương pháp & Nhóm kỹ thuật:** Tên cấu hình thử nghiệm và họ phương pháp (`SAHI cắt ô cố định`, `SAHI cắt ô thích ứng`, `Đa độ phân giải 1 lượt`, `Lọc 1 lượt ngưỡng thấp`, `Tầng lọc tiết kiệm chi phí (Cascade)`, `Kết hợp đa tín hiệu (Hybrid)`, `Chọn ngẫu nhiên đối chứng`).
- **Tỷ lệ ảnh có lỗi ở Top 5 / Top 10 / Top 20 / Top 30 (`Yield@5..30`):** Trong `K` ảnh được xếp hạng cao nhất, tỷ lệ ảnh thực sự chứa ít nhất 1 người nhỏ bị YOLO bỏ sót (trên tập Thịnh V2 DEV có `49/50` ảnh dương tính nên các phương pháp đều đạt `0.95–1.00`).
- **Chất lượng xếp hạng (`AP Ranking`):** Điểm trung bình độ chính xác thứ tự xếp hạng ảnh lỗi (càng gần `1.000` nghĩa là ảnh lỗi càng được đẩy lên đầu).
- **Tỷ lệ cứu lại người nhỏ bị bỏ sót (`FN Recovery Rate`):** Tỷ lệ % số hộp người nhỏ bị YOLO bỏ sót (`234` hộp) được phương pháp phụ trợ tìm lại đúng (`IoU >= 0.50`).
- **Độ chính xác hộp tìm lại (`Recovery Precision`):** Tỷ lệ % các hộp nghi vấn do phương pháp phụ trợ đề xuất thực sự khớp đúng người nhỏ bị bỏ sót (càng cao càng ít báo động giả).
- **Độ trễ trung vị (`p50 ms/ảnh`) & Tổng thời gian (`giây / 50 ảnh`):** Thời gian xử lý thực đo trên GPU Quadro P1000.
- **Mức giảm chi phí tính toán (`% Compute Reduction`):** % thời gian GPU tiết kiệm được so với phương pháp nặng nhất (`SAHI tile 160` tốn `23.53 giây`).

| Cấu hình phương pháp | Nhóm kỹ thuật | Tỷ lệ ảnh lỗi Top 5 | Tỷ lệ ảnh lỗi Top 10 | Tỷ lệ ảnh lỗi Top 20 | Tỷ lệ ảnh lỗi Top 30 | Chất lượng xếp hạng (AP) | Tỷ lệ cứu người nhỏ bị sót | Độ chính xác hộp tìm lại | Độ trễ trung vị (ms/ảnh) | Tổng thời gian (giây) | Giảm chi phí tính toán |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M04_SAHI_t320_o20_c25` | SAHI cắt ô cố định (`320 px`) | 1.000 | 1.000 | 1.000 | 1.000 | **0.999** | 32.5% | 45.5% | 163.3 | 7.77 | 67.0% |
| `M03_MultiRes_960` | Đa độ phân giải 1 lượt (`960 px`) | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 16.7% | **63.9%** | 42.8 | 2.46 | 89.6% |
| `M03_MultiRes_1280` | Đa độ phân giải 1 lượt (`1280 px`) | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 26.5% | 58.5% | 70.6 | 3.66 | 84.5% |
| `M04_SAHI_t480_o20_c25` | SAHI cắt ô cố định (`480 px`) | 1.000 | 1.000 | 1.000 | 1.000 | 0.997 | 14.5% | 52.3% | 53.6 | 3.08 | 86.9% |
| `M00_Random` | Chọn ngẫu nhiên đối chứng (`seed=16`) | 1.000 | 1.000 | 1.000 | 1.000 | 0.996 | 0.0% | 0.0% | 0.0 | 0.00 | 100.0% |
| `M02_LowConf_Small` | Lọc 1 lượt ngưỡng thấp (`conf 0.05–0.30`, `<32px`) | 1.000 | 1.000 | 1.000 | 1.000 | 0.996 | 33.3% | 21.4% | 26.4 | 1.44 | 93.9% |
| `M02_LowConf_S04` | Lọc 1 lượt ngưỡng thấp (đếm tất cả hộp phụ) | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 | 33.3% | 21.4% | 26.4 | 1.44 | 93.9% |
| `M04_SAHI_t160_o20_c25` | SAHI cắt ô cố định (`160 px`) | 1.000 | 1.000 | 1.000 | 1.000 | 0.991 | 40.6% | 26.7% | 506.3 | 23.53 | 0.0% |
| `M05_Adaptive_SAHI` | SAHI cắt ô thích ứng theo kích thước ảnh | 1.000 | 1.000 | 1.000 | 0.967 | 0.990 | **41.0%** | 35.7% | 314.6 | 15.53 | 34.0% |
| `M07_Cascade_B100` | Tầng lọc Cascade (chạy SAHI `100%` ảnh) | 1.000 | 1.000 | 1.000 | 0.967 | 0.990 | **41.0%** | 35.7% | 343.2 | 16.94 | 28.0% |
| `M07_Cascade_B50` | Tầng lọc Cascade (chỉ chạy SAHI `50%` ảnh rủi ro) | 1.000 | 1.000 | 1.000 | 0.967 | 0.987 | 33.3% | 29.2% | 114.0 | 9.14 | 61.2% |
| `M07_Cascade_B75` | Tầng lọc Cascade (chỉ chạy SAHI `75%` ảnh rủi ro) | 1.000 | 1.000 | 1.000 | 0.967 | 0.986 | 35.9% | 31.8% | 339.0 | 13.26 | 43.7% |
| `M07_Cascade_B25` | Tầng lọc Cascade (chỉ chạy SAHI `25%` ảnh rủi ro) | 1.000 | 1.000 | 1.000 | 0.967 | 0.985 | 34.2% | 26.3% | 26.8 | 5.22 | 77.8% |
| `M06_Hybrid_3Signal` | Kết hợp 3 tín hiệu (SAHI + Ngưỡng thấp + Mật độ) | 1.000 | 1.000 | 1.000 | 0.967 | 0.984 | **41.0%** | 35.7% | 380.5 | 19.49 | 17.2% |
| **`M04_SAHI_t224_o20_c25`** *(Đã khóa chạy POOL)* | SAHI cắt ô cố định (`224 px`) | 1.000 | 1.000 | 0.950 | 0.967 | 0.982 | **40.6%** | 34.2% | 309.4 | 14.09 | 40.1% |
| `M06_Hybrid_Fusion` | Kết hợp 2 tín hiệu (SAHI + Mật độ người) | 1.000 | 1.000 | 0.950 | 0.967 | 0.972 | **41.0%** | 35.7% | 337.5 | 17.05 | 27.6% |
| `M01_PersonDensity` | Đếm số người YOLO dự đoán (1 lượt `640 px`) | 1.000 | 0.900 | 0.950 | 0.967 | 0.958 | 0.0% | 0.0% | 22.6 | 1.53 | 93.5% |

| Pareto Frontier (Cost vs Quality) | Budget Sensitivity (`Yield@K`) | Height-Bin FN Rate (`[0,8)` đến `[64,∞)`) |
| :---: | :---: | :---: |
| ![Pareto](evidence/charts/mining_pareto.png) | ![Budget](evidence/charts/yield_vs_budget.png) | ![HeightBins](evidence/charts/height_bin_fn_rate.png) |

---

### 10 — CVAT Evidence Gallery

> **Trạng thái CVAT hiện tại:** Gói V1 ([artifacts/cvat_t048_export.xml](artifacts/cvat_t048_export.xml)) và gói 1-click Thịnh V2 ([artifacts/v2_thinh_cvat_upload_bundle.zip](artifacts/v2_thinh_cvat_upload_bundle.zip)) đều đã xuất hoàn chỉnh (`53` ảnh union mỗi gói). Tuy nhiên, lần upload tự động lên `https://cvat.edufun.ai` trả về **`HTTP 401`** do token trong `.env.local` hết hạn ([artifacts/cvat_upload_status.json](artifacts/cvat_upload_status.json)), nên `53/53` frame đang ở trạng thái **`PENDING_BAO_REVIEW`** chờ Bảo làm mới token và duyệt tay.

#### V1 Blind COCO Screenshots (`evidence/screenshots/` — 4/4 `share_allowed=yes`)

| `image_id=7511` — Proposed TP (SAHI bắt được FN) | `image_id=282037` — YOLO bỏ sót người nhỏ | `image_id=225670` — Ca sai FP (`aux_conf=0.25`) | `image_id=95862` — Đám đông / Tie-breaker |
| :---: | :---: | :---: | :---: |
| ![7511](evidence/screenshots/01_proposed_tp_sahi_caught.png) | ![282037](evidence/screenshots/02_yolo_missed_small_person.png) | ![225670](evidence/screenshots/03_proposed_fp_limitation.png) | ![95862](evidence/screenshots/04_dense_crowd_or_tiebreaker.png) |

#### Thịnh V2 Crowded COCO Screenshots (`evidence/screenshots_v2_thinh/` — Lọc chặt `share_allowed=yes`, loại bỏ 69 ảnh ND)

| `image_id=432898` — Proposed TP recovered FN | `image_id=421060` — YOLO missed small person | `image_id=365521` — Edge / FP analysis | `image_id=509014` — Dense crowd small persons |
| :---: | :---: | :---: | :---: |
| ![432898](evidence/screenshots_v2_thinh/01_proposed_tp_recovered_fn.png) | ![421060](evidence/screenshots_v2_thinh/02_yolo_missed_small_person.png) | ![365521](evidence/screenshots_v2_thinh/03_proposed_edge_or_fp_case.png) | ![509014](evidence/screenshots_v2_thinh/04_dense_crowd_small_persons.png) |

#### CVAT 6-Task Refactor & So sánh 3 cột (`evidence/cvat_demo/` — 100% `share_allowed=yes`)

Để loại bỏ tình trạng `1.998` boxes chồng 4 lớp trên Task 72 gốc, toàn bộ 53 ảnh union (Thịnh V2) được tách thành **6 task chuyên biệt** trong Project CVAT Local (`T048-00-MASTER-EVIDENCE` giữ nguyên `1.998` shapes; `01-YOLO-BASELINE`: `263`; `02-SAHI-DETECTION`: `489` sau lọc `IoA >= 0.50`; `03-FALSE-NEGATIVE-REVIEW`: `292`; `04-FINAL-QC-DEMO`: `788`; `05-DEMO-SHORTLIST`: `181` trên 10 frames — môi trường demo cục bộ `localhost:8080`, xem [docs/CVAT_REVIEW_GUIDE.md](docs/CVAT_REVIEW_GUIDE.md) & [reports/CVAT_IMPORT_VERIFICATION.md](reports/CVAT_IMPORT_VERIFICATION.md)).

- **Bất biến kiểm toán GT (53 ảnh union):** `Total Small-Person FN (292) = RECOVERED (119, 40.75%) + UNRECOVERED (173, 59.25%)` — mỗi đối tượng GT xuất hiện **đúng 1 lần**.
- **SAHI Tile-Fragment Suppression (`IoA >= 0.50`):** Loại `187` mảnh trùng nội bộ + `288` box trùng `YOLO_PERSON` từ `964` box SAHI thô → còn **`489`** box SAHI sạch (`293` `AUXILIARY_FALSE_POSITIVE` gồm `242` `CROWD_AMBIGUOUS` + `51` `UNMATCHED_FP`).

| `image_id=266981` — SAHI cứu `7/9` người nhỏ | `image_id=5586` — Giới hạn ảnh `320×240` (`0/9`) | `image_id=39405` — Lỗi cắt mảnh SAHI (`IoA` fix) | `image_id=421060` — Cả YOLO & SAHI sót nhiều |
| :---: | :---: | :---: | :---: |
| ![266981_3col](evidence/cvat_demo/01_266981_sahi_recovered_clear.png) | ![5586_3col](evidence/cvat_demo/03_5586_crowded_scene.png) | ![39405_3col](evidence/cvat_demo/07_39405_auxiliary_fp.png) | ![421060_3col](evidence/cvat_demo/10_421060_both_missed.png) |

---

### 11 — Limitations

1. **Cỡ mẫu kiểm định nhỏ:** `40 DEV / 160 POOL` (V1) và `50 DEV / 150 POOL` (Thịnh V2) với ngân sách đánh giá `K = 30`.
2. **Khoảng cách miền dữ liệu (COCO ≠ ADAS ODD):** Ảnh COCO `val2017` (~640 px, ảnh Flickr đa bối cảnh) khác với camera hành trình ADAS độ phân giải cao (1080p/4K).
3. **Phơi nhiễm tiền huấn luyện (Pretrained Exposure):** `yolo26n-seg.pt` được tiền huấn luyện trên hệ sinh thái COCO nên hiệu năng có thể hơi lạc quan so với dữ liệu ngoài phân phối.
4. **Thiếu `group_id` cảnh quay ở V1:** Toàn bộ `data_manifest.csv` V1 ghi `group_id = unknown` do COCO `val2017` không cung cấp mã chuỗi video/chuyến thu.
5. **Thịnh V2 Curation Bias & Overlap:** Tập Thịnh V2 lọc theo GT (`>= 5` người `< 40 px`) đẩy `base_rate` POOL lên `0.9733` (làm hẹp trần `Lift@30` xuống `1.03×`), đồng thời còn **`24` ảnh trùng với V1** (`cross_version_overlap = 24` FAIL).
6. **Chi phí tính toán của SAHI lát cắt mịn:** `SAHI-160` tốn `~506 ms/ảnh` và `SAHI-224` tốn `~309 ms/ảnh` trên Quadro P1000 so với `~24 ms/ảnh` của 1-pass `640`.
7. **Báo động giả ở ngưỡng phụ (`image_id=225670`):** Hạ `aux_conf = 0.25` (thấp hơn `0.30`) giúp tăng độ nhạy nhưng có thể sinh dự đoán dương tính giả trên nền trống không chứa người thật.
8. **Lỗi cắt mảnh rìa tile SAHI (`image_id=39405`):** Khi chưa có bộ lọc `IoA >= 0.50`, các phần cơ thể người lớn bị cắt qua rìa tile (`24×27 px`) có `IoU < 0.50` với box gốc nên bị tính nhầm thành người nhỏ bất đồng (đã khắc phục trong `src/mine.py` & `src/cvat_refactor.py`).
9. **Ngưỡng phân giải vật lý (`image_id=5586`, `320×240 px`):** Với ảnh gốc độ phân giải quá thấp và người `< 15 px` bị nhòe trên khán đài, cả `yolo26n-seg.pt` lẫn `SAHI-224` đều bỏ sót `9/9`.

---

### 12 — Reproduce (Zero Credentials)

```powershell
# 1. Cài đặt phụ thuộc
pip install -r requirements.txt

# 2. Kiểm định V1 POOL (kiểm tra SHA-256 lock + chấm điểm Baseline vs Proposed)
python src/verify.py

# 3. Kiểm định Thịnh V2 POOL (kiểm tra SHA-256 lock + xuất báo cáo & CVAT bundle)
python src/benchmarks/verify_thinh_v2.py

# 4. Chạy toàn bộ unit tests (48/48 PASS)
python -m unittest discover -s tests -v
```

*(Bước upload CVAT tách riêng để không lộ thông tin xác thực: cấu hình `CVAT_TOKEN` trong tệp cục bộ `.env.local` ngoài Git và chạy `python src/build_cvat_bundle.py` hoặc upload thủ công `artifacts/v2_thinh_cvat_upload_bundle.zip`.)*

---

### 13 — Rubric Coverage ([docs/RUBRIC_AUDIT.md](docs/RUBRIC_AUDIT.md))

| Rubric | Max Points | Key Evidence | Status |
| :--- | :---: | :--- | :---: |
| **Mandatory Gate** | Pass/Fail | `git log -p --all` (0 secrets/GT), SHA-256 locks (`783aabb`, `b494bb7`), `24` V1/V2 overlap disclosed | **PARTIAL** |
| **RUB-01** | 20 pts | `submission.json`, `docs/RESEARCH.md`, `docs/TECHNICAL_RESEARCH_V2.md`, `docs/PROTOCOL.md` | **PASS** |
| **RUB-02** | 20 pts | `data_manifest.csv`, `artifacts/thinh_v2_manifest.csv`, `src/protocol/dataset_contract.py` (`7/7` PASS) | **PARTIAL** |
| **RUB-03** | 25 pts | `evidence/selected.csv`, `reports/EXPERIMENT_RESULTS.md`, `reports/THINH_V2_EXPERIMENT_RESULTS.md`, `48/48` tests | **PARTIAL** |
| **RUB-04** | 25 pts | `evidence/screenshots/`, `evidence/screenshots_v2_thinh/` (ND-safe), CVAT XML (`HTTP 401`, `PENDING_BAO_REVIEW`) | **PENDING_HUMAN_REVIEW** |
| **RUB-05** | 10 pts | `README.md`, `TEAM.md` (MSSV Bảo chờ xác minh), `docs/DEMO_SCRIPT.md`, `docs/DEFENSE_QA.md` | **PARTIAL** |
| **RUB-06 (Bonus)** | +15 pts | Protocol V2 M38 framework, 6-bin matching, Quadro P1000 benchmarks, Pareto & Thinh V2 | **PARTIAL** |

---

### 14 — Conclusion

- **Hiệu quả thực chứng trên kho mù V1:** `SAHI-480 + Tie-breaker` nâng `Yield@30` từ `13.33%` (`4/30`) lên **`43.33%` (`13/30`)** (**`+30.00 pp`**, **`3.25×`**) và tìm thấy **`54`** người nhỏ bị bỏ sót (so với `22` của Random).
- **Khả năng thu hồi trên đám đông dày đặc (Thịnh V2):** `M04_SAHI_t224` đạt **`100.00%` (`30/30`)** `Yield@30` (so với `93.33%` của Random), nâng `FN Recovery Rate` lên **`59.56%`** (`+26` hộp FN) trong `44.259s` GPU POOL.
- **Kỷ luật khoa học nghiêm ngặt:** Tách cứng `DEV`/`POOL`/`private_gt`, khóa SHA-256 trước khi mở nhãn, và công bố minh bạch mọi hạn chế (`base_rate=0.9733`, `24` ảnh overlap, `69` ảnh ND).
- **Tối ưu chi phí–hiệu năng trên DEV:** Bộ benchmark M38 chỉ ra `M04_SAHI_t320` là điểm Pareto cân bằng nhất (`AP=0.999`, `163.3 ms`) còn `M02_LowConf_Small` đạt `33.3%` FN Recovery chỉ trong `26.4 ms`.
- **Hành động cuối để chốt `completed`:** Bảo làm mới token CVAT (`401`), hoàn tất rà soát `53` frame (`PENDING_BAO_REVIEW`), và cập nhật MSSV đầy đủ trong `TEAM.md`.

---

### 15 — Submission & Artifact Index

- **Core Submission:** [submission.json](submission.json) · [data_manifest.csv](data_manifest.csv) · [evidence/selected.csv](evidence/selected.csv)
- **Presentation & Defense:** [docs/PRESENTATION.md](docs/PRESENTATION.md) · [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) · [docs/DEFENSE_QA.md](docs/DEFENSE_QA.md) · [docs/RUBRIC_AUDIT.md](docs/RUBRIC_AUDIT.md)
- **Protocols & Reports:** [docs/PROTOCOL.md](docs/PROTOCOL.md) · [docs/PROTOCOL_V2.md](docs/PROTOCOL_V2.md) · [docs/CVAT_REVIEW_GUIDE.md](docs/CVAT_REVIEW_GUIDE.md) · [docs/FUTURE_IMPROVEMENTS.md](docs/FUTURE_IMPROVEMENTS.md) · [reports/EXPERIMENT_RESULTS.md](reports/EXPERIMENT_RESULTS.md) · [reports/THINH_V2_EXPERIMENT_RESULTS.md](reports/THINH_V2_EXPERIMENT_RESULTS.md) · [reports/CVAT_IMPORT_VERIFICATION.md](reports/CVAT_IMPORT_VERIFICATION.md) · [reports/V3_PROTOTYPE_BENCHMARKS.md](reports/V3_PROTOTYPE_BENCHMARKS.md)

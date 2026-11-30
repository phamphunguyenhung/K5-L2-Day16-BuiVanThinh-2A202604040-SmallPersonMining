---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# BÀI TRÌNH BÀY 5 PHÚT — TEAM T048 (DAY 16 · LAB A)

**Đề tài:** *PedMine: Khai thác ảnh chứa người nhỏ bị bỏ sót trên COCO 2017 (`yolo26n-seg.pt` + SAHI Disagreement & Cost-Aware Cascade)*  
**Thời lượng:** 5 phút (8 phần) · **Nhóm:** T048 (Bùi Văn Thịnh, Phạm Phú Nguyễn Hưng, Bảo)

---

## 01 — Bài toán & Động lực (Problem)

- **Nỗi đau trong AI pre-labeling:**
  - Lỗi **False Positive (FP)** hiện sẵn khung bao sai → người duyệt mất ~2 giây để xóa.
  - Lỗi **False Negative (FN)** ở người nhỏ (`0 < height < 32 px`) **không để lại dấu vết**: vùng ảnh trống trơn khiến người duyệt rất dễ bỏ sót.
- **Mức độ nghiêm trọng thực đo trên `yolo26n-seg.pt` (`imgsz=640`, `conf >= 0.30`, `IoU >= 0.50`):**
  - Trên **V1 DEV (`N=40`)**: bỏ sót **`18 / 23` (`78.26%`)** người nhỏ; riêng nhóm `ultra_tiny [0,8)` px bị sót **`100.00%` (`3/3`)**, `tiny [8,16)` px sót **`87.50%` (`7/8`)**.
  - Trên **Thịnh V2 DEV (`N=50`)**: bỏ sót **`234 / 298` (`78.52%`)** người nhỏ.
- **Mục tiêu Lab A:** Từ kho ảnh **chưa có nhãn (`POOL`)**, chọn đúng **`K = 30` ảnh** sao cho tỷ lệ ảnh có người nhỏ bị bỏ sót (`Yield@30`) vượt trội so với lấy mẫu ngẫu nhiên (`Baseline`).

---

## 02 — Giả thuyết Nghiên cứu (Research Hypotheses: H1, H2, H3)

| Giả thuyết | Nội dung cốt lõi | Căn cứ kiểm chứng trên DEV |
| :--- | :--- | :--- |
| **H1 (Suy giảm độ phân giải)** | Ở `imgsz=640`, người `< 32 px` bị nén qua stride 8/16/32 nên tỷ lệ FN tăng đơn điệu khi chiều cao hộp giảm. | V1 DEV: `median_person_height_px` tương quan âm mạnh với số FN (`Spearman rho = -0.7563`, `p = 1.14e-04`); FN Rate giảm đơn điệu từ `100.0%` (`[0,8)`) xuống `17.5%` (`[64,inf)`). |
| **H2 (Tín hiệu bất đồng không cần nhãn)** | Các phát hiện người từ góc nhìn phóng đại (`SAHI`) hoặc ngưỡng thấp (`conf 0.05..0.30`) / độ phân giải cao (`1280`) không khớp với dự đoán `640` sẽ tương quan dương mạnh với số FN ẩn. | V1 DEV: `sahi_480_score` đạt **`rho = +0.8260`** (`p = 5.34e-11`, `F1 = 0.80`); `yolo_person_count` đạt **`rho = +0.4833`** (`p = 0.00158`). |
| **H3 (Cascade tối ưu biên Pareto)** | Sàng lọc tầng 1 chi phí thấp (`lowconf_005` + `S05`) kết hợp tầng 2 chọn lọc + `20%` Exploration Quota giữ chất lượng ngang Full Adaptive SAHI nhưng cắt giảm mạnh compute. | V1 DEV: `M02_LowConf_Small` giảm **`94.1%`** compute (`AP=0.8690`); `M07_Cascade_B50` đạt **`Yield@10=0.600`** (6/6 ảnh FN) và giảm **`60.8%`** compute. |

---

## 03 — Dữ liệu & Chống Rò rỉ Dữ liệu (Dataset & Leakage Prevention)

1. **Bộ dữ liệu V1 (`COCO 2017 val2017`, `200` ảnh, `seed=16`):**
   - Chia cứng **`40 DEV` / `160 POOL`**; kiểm tra **SHA-256 + pHash** → **`0` cặp trùng lặp**.
   - Bản quyền `data_manifest.csv`: **`200/200` `rights_status=allowed`**, `share_allowed=yes`, `approved_use=lab` (`group_id=unknown` do COCO không có mã cảnh quay).
   - **Khóa chống rò rỉ trước khi mở `private_gt/annotations_pool.json`:** Toàn bộ `docs/PROTOCOL.md`, `baseline_locked.csv`, `proposed_locked.csv`, `public_pool/metadata.json` được băm SHA-256 trong `artifacts/selection_hashes.json` tại commit **`783aabb`**.
2. **Bộ dữ liệu mở rộng V2 của Thịnh (`DeA_data_coco200_dongnguoi`, `200` ảnh COCO đông người):**
   - Quy mô: **`50 DEV` / `150 POOL`** (`labels_pool_LOCKED/instances_pool.json` tuyệt đối không mở).
   - **Data Quality Gate (`7/8` PASS, `1/8` FAIL):** Không trùng nội bộ hay DEV–POOL (`0`), `coverage=1.000`, `concentration=0.044`, nhưng **`cross_version_overlap=24` ảnh trùng với V1** → bị cổng V2 chặn lại theo đúng thiết kế.
   - **Kiểm tra bản quyền & thiên lệch:** Có **`69/200` (`34.5%`)** ảnh `share_allowed=review` (NoDerivs — chỉ dùng nội bộ lab, không phân phối lại crop); lọc GT `>= 5` người `< 40 px` tạo **`base_rate = 49/50 = 0.980`** trên DEV.
   - **Quy tắc V2:** Cấm tuyệt đối tái sử dụng V1 POOL (`assert_dev_only()` chặn ở tầng code).

---

## 04 — Phương pháp Đề xuất (SAHI-480 + Giải đấu M02/M04/M07)

- **V1 Proposed (đóng băng tại `783aabb`):**
  1. **Tầng 1 — `SAHI-480 Disagreement` (`tile_size=480`, `overlap=0.20`, `aux_conf=0.25`):** Tính `sahi_480_score` từ các hộp `SAHI` không khớp (`IoU < 0.50`) với dự đoán toàn ảnh `yolo26n-seg` (`imgsz=640, conf>=0.30`).
  2. **Tầng 2 — Tie-breaker tất định:** Khi `sahi_480_score == 0`, xếp hạng theo `yolo_person_count` giảm dần, cuối cùng theo `image_id` tăng dần.
- **V2 Mở rộng (`M00–M07` trên DEV Tournament):**
  - **`M02_LowConf_Small`:** 1 pass duy nhất `imgsz=640, conf=0.05`, lấy box `< 32 px` trong `[0.05, 0.30)` chưa khớp (`p50 = 25.49 ms`, `0` hyperparameter mới).
  - **`M04_SAHI`:** Quét sensitivity 11 cấu hình (`tile ∈ {160, 224, 256, 320, 480}`, `overlap ∈ {0.15, 0.20, 0.30}`, `aux_conf ∈ {0.15, 0.25, 0.30}`).
  - **`M07_Cascade`:** Tầng 1 dùng `0.5*Rank(LowConf_Small) + 0.5*Rank(S05)`, dành **`20%` Exploration Quota** cho ảnh `0-pred` ở `640`, tầng 2 chạy Adaptive SAHI theo ngân sách `B25/B50/B75/B100`.

---

## 05 — Kết quả Thực nghiệm (V1 POOL & V2 DEV Tournament)

### A. Kết quả Kiểm định Độc lập trên V1 POOL (`N = 160`, `K = 30`, `src/verify.py`)

| Chỉ số đánh giá | Baseline (`Random, seed=16`) | Proposed (`SAHI-480 + Tie-breaker`) | Chênh lệch |
| :--- | :---: | :---: | :---: |
| **Ảnh xác minh có FN nhỏ (`verified_true`)** | **4 / 30** | **13 / 30** | **+9 ảnh** |
| **Tỷ lệ phát hiện lỗi (`Yield@30`)** | **13.33%** | **43.33%** | **+30.00 pp** (**3.25×**) |
| **Tổng người nhỏ bị bỏ sót tìm thấy** | **22** | **54** | **+32 người nhỏ** (**2.45×**) |

- **Đóng góp theo tầng của Proposed:**
  - Tầng 1 (`sahi_score > 0`, Rank 1–11): **`7/11` (`63.64%`)** `verified=true`, đóng góp **`36/54` (`66.67%`)** người nhỏ bị sót.
  - Tầng 2 (tie-breaker `yolo_person_count`, Rank 12–30): **`6/19` (`31.58%`)** `verified=true`, thu hồi thêm **`18`** người nhỏ.

### B. Kết quả Giải đấu DEV & Biên Pareto (`M00–M07`, Quadro P1000)

- **Trên V1 DEV (`N = 40`, `6` ảnh FN, `18` hộp FN):**
  - **`M02_LowConf_Small`** và **`M07_Cascade_B50`** thống trị hoàn toàn **11/11 cấu hình Fixed SAHI**, `M05_Adaptive_SAHI` và `M06_Hybrid`:
    - `M02_LowConf_Small`: `Yield@5 = 1.000`, `Yield@10 = 0.500`, **`AP Ranking = 0.8690`**, `p50 = 25.49 ms`, **`total = 1.043s`** (**giảm `94.1%` compute**).
    - `M07_Cascade_B50`: **`Yield@10 = 0.600`** (thu hồi 6/6 ảnh FN), `FN Recovery = 44.4%` (`8/18`), `p50 = 104.94 ms`, `total = 6.957s` (**giảm `60.8%` compute**).
    - `M03_MultiRes_1280`: `Spearman rho = 0.8266`, `FN Recovery = 38.9%` (`7/18`), `Rec Prec = 0.700`, `p50 = 65.10 ms` (**giảm `84.7%` compute**).
- **Trên Thịnh V2 DEV (`N = 50`, `298` người nhỏ, `234` FN, `base_rate = 0.980`):**
  - **`M04_SAHI_t320_o20_c25`** đứng đầu biên Pareto (`p50` vs `AP Ranking`): **`AP = 0.999`**, `Yield@5/10/20/30 = 1.000`, `FN Recovery = 32.5%` (`76/234`), `p50 = 163.3 ms` (**giảm `67.0%` compute** so với `t160_o20_c25` `23.53s`).

---

## 06 — Kiểm chứng Trực quan CVAT & Checklist của Bảo

- **Gói xuất CVAT (`artifacts/cvat_t048_export.xml`):** Chuẩn **CVAT 1.1** cho **`53` ảnh hợp nhất** (`30 + 30 - 7` trùng), pass **`8/8`** unit test (`tests/test_cvat_export.py`), với **4 nhãn chuẩn**:
  1. `GT_PERSON` (`#22c55e`) — Nhãn gốc người hợp lệ (`iscrowd=0`)
  2. `YOLO_PERSON` (`#3b82f6`) — Dự đoán `yolo26n-seg` (`imgsz=640, conf>=0.30`)
  3. `SAHI_PERSON` (`#f59e0b`) — Dự đoán từ `SAHI-480` (`aux_conf=0.25`)
  4. `MISSED_SMALL_PERSON` (`#ef4444`) — Người `< 32 px` bị YOLO bỏ sót
- **4 ảnh minh chứng (`evidence/screenshots/`):**
  1. `01_proposed_tp_sahi_caught.png` (`image_id=7511`, `sahi_score=1.2812`, `10` FN nhỏ, `verified=true`) — Ca đúng tiêu biểu: SAHI bắt được chùm người nhỏ bị YOLO bỏ sót.
  2. `02_yolo_missed_small_person.png` (`image_id=282037`, `sahi_score=0.8426`, `8` FN nhỏ, `verified=true`) — Minh họa rõ zoom inset người nhỏ `< 32 px` bị bỏ sót.
  3. `03_proposed_fp_limitation.png` (`image_id=225670`, Rank 6 Proposed, `sahi_score=0.3021`, `gt_persons=0`, `verified=false`) — Ca sai điển hình: `aux_conf=0.25` sinh báo động giả trên chi tiết nền.
  4. `04_dense_crowd_or_tiebreaker.png` (`image_id=95862`, `sahi_score=0.0`, `yolo_person_count=12`, `3` FN nhỏ, `verified=true`) — Bằng chứng Tầng 2 tie-breaker hoạt động hiệu quả ở ảnh đông người.
- **Trạng thái & Checklist rà soát thủ công của Bảo:**
  - Upload tự động lên `https://cvat.edufun.ai` gặp **`HTTP 401`** (token `.env.local` hết hạn); 53 frame trong `artifacts/cvat_review_frames.csv` đang ở `PENDING_BAO_REVIEW`, nên `submission.json` giữ trung thực `status="partial"`.
  - **Checklist bàn giao cho Bảo:** (1) Làm mới token CVAT trong `.env.local`, (2) Upload `artifacts/cvat_t048_export.xml`, (3) Duyệt mù 53 frame phân biệt `MISSED_SMALL_PERSON` thật vs FP của miner (`225670`), (4) Cập nhật `cvat_review_frames.csv` & MSSV vào `TEAM.md`, (5) Đổi `submission.json` → `completed`.

---

## 07 — Nghiên cứu Bổ sung & Giới hạn Trung thực

- **Độ vững thống kê (`reports/STATISTICAL_ROBUSTNESS.md`):**
  - `greedy_conf` vs `hungarian` cho kết quả **khớp 100%** trên V1 DEV (`54 TP / 16 FP / 35 FN`; `5 TP / 18 FN` nhỏ).
  - Image-level Bootstrap (`1000` lần, `seed=16`): `sahi_t480` giữ 95% CI $\rho \in [0.5199, 1.0000]$, LOO $\rho \ge 0.7804$; ngược lại `res_960` có CI cắt qua 0 (`[-0.0367, 0.9060]`).
- **Giới hạn đã nhận diện (Không suy diễn quá mức):**
  1. Cỡ mẫu V1 DEV nhỏ (`N=40`, `6` ảnh dương tính, `2` ảnh cụm dày `374545` & `74646` chiếm `72.2%` số FN nhỏ); CI của `Yield@10` rộng (`[0.10, 0.80]`).
  2. Ảnh COCO `~640 px` nên `tile=480` chỉ phóng đại ~`1.33×`; một số kỹ thuật từ VisDrone/xView không chuyển giao trực tiếp.
  3. `yolo26n-seg.pt` đã tiền huấn luyện trên COCO và là bản nano chia sẻ dung lượng cho nhánh mask.
  4. Bộ V2 của Thịnh có `24` ảnh trùng V1, `69/200` ảnh bản quyền `review` (ND), và thiên lệch chọn mẫu (`base_rate=0.980`).
  5. COCO PoC ≠ dữ liệu camera xe tự lái thực địa; nhóm chưa chạy vòng retrain để đo tăng `AP_small`.

---

## 08 — Kết luận & Đóng góp Thành viên

- **Kết luận:** PedMine chứng minh trên kiểm định mù V1 POOL (`K=30`) rằng tín hiệu bất đồng `SAHI-480 + tie-breaker` nâng tỷ lệ tìm ảnh lỗi từ **`13.33%` lên `43.33%` (`+30.00 pp`, `3.25×`)** và thu hồi **`54` vs `22` người nhỏ (`2.45×`)**; sang V2, khung M38 + Biên Pareto chỉ ra **`M02_LowConf_Small`** (giảm `94.1%` compute) và **`M07_Cascade_B50`** (giảm `60.8%` compute) vượt trội Fixed SAHI về hiệu suất trên chi phí.
- **Đóng góp Team T048:**

| Thành viên | MSSV / GitHub | Vai trò & Đóng góp chính |
| :--- | :--- | :--- |
| **Bùi Văn Thịnh** *(Trưởng nhóm)* | `2A202604040` · `@buivanthinhtxt-del` | Nghiên cứu COCO/SAHI, tải & tách 200 ảnh V1 (`seed=16`), kiểm tra bản quyền `data_manifest.csv` (`200/200 allowed`), phân tích tương quan DEV, chuẩn bị bộ mở rộng V2 (`DeA_data_coco200_dongnguoi`). |
| **Phạm Phú Nguyễn Hưng** | `2A202604062` · `@phamphunguyenhung` | Thiết kế giao thức V1/V2 chống rò rỉ, khóa SHA-256 (`783aabb`), chạy kiểm định `src/verify.py`, benchmark GPU & giải đấu M38 (`M00–M07`), phân tích Pareto & báo cáo thực nghiệm. |
| **Bảo** | *Cần xác minh MSSV* · `@baodu1204` | Xây dựng pipeline xuất CVAT XML 1.1 (`src/cvat_export.py`, `src/build_cvat_bundle.py`), tạo 4 ảnh minh chứng (`evidence/screenshots/`), phân tích ca lỗi `225670` và phụ trách rà soát mù 53 frame trên CVAT. |

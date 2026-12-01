---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# BỘ 25 CÂU HỎI & TRẢ LỜI BẢO VỆ (DEFENSE Q&A) — TEAM T048 · DAY 16 LAB A

> Mọi câu trả lời dưới đây bám sát 100% giao thức thực nghiệm (`docs/PROTOCOL.md`, `docs/PROTOCOL_V2.md`), mã nguồn (`src/`), và các báo cáo đã xác minh của Team T048 (`reports/`).

---

## Nhóm A — Bài toán, Mô hình & Định nghĩa Kỹ thuật (Câu 1–5)

### Câu 1: Bài toán cốt lõi của Team T048 là gì và vì sao lỗi False Negative (FN) nguy hiểm hơn False Positive (FP) trong AI pre-labeling?
- Nhóm giải bài toán **Small Person False Negative Mining** (Track A): từ một kho ảnh chưa có nhãn (`POOL`, `N=160`), chọn **`K = 30` ảnh** có xác suất cao nhất chứa **người kích thước nhỏ bị bỏ sót** để ưu tiên gửi duyệt/sửa nhãn trên CVAT, so sánh với chọn ngẫu nhiên (`Baseline`).
- Trong quy trình AI pre-labeling, **FP** hiện sẵn khung bao sai trên màn hình nên người kiểm duyệt chỉ mất vài giây để xóa; ngược lại, **FN** không vẽ bất kỳ khung nào nên vùng đó trống trơn, rất dễ trượt qua khâu kiểm duyệt nếu không có cơ chế ưu tiên.

### Câu 2: Vì sao nhóm chọn `yolo26n-seg.pt` và chạy baseline ở `imgsz=640`, `conf >= 0.30`?
- `yolo26n-seg.pt` (`SHA-256: 361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f`) là mô hình mục tiêu cố định của lab, chạy cực nhẹ (`p50 = 24.04 ms/ảnh`, `122.90 MB` VRAM trên Quadro P1000) ở độ phân giải chuẩn `imgsz=640`, `conf >= 0.30`.
- Ngoài ra, đây là bản nano tích hợp cả nhánh detection và segmentation mask nên dễ mất chi tiết người nhỏ (`78.26%` FN nhỏ trên V1 DEV, `78.52%` trên Thịnh V2 DEV). PedMine không thay thế hay fine-tune mô hình này mà dùng chính nó ở góc nhìn bất đồng/phóng đại để tìm điểm mù cho khâu gán nhãn.

### Câu 3: Định nghĩa "người nhỏ" (`0 < height < 32 px`) của Lab A khác gì với `APsmall` của COCO?
- **Lab A (`target_failure`):** Lấy `category_id == 1` (`person`), `iscrowd == 0`, và **chiều cao khung bao trên ảnh gốc `0 < height < 32` px** (`src/verify.py`, `src/protocol/matching.py`).
- **COCO `AP_small`:** Lọc theo **diện tích** `area < 32² = 1.024 px²`. Hai tiêu chí không đồng nhất: một người đứng gầy kích thước `16 × 60 px` có `area = 960 < 1.024` (vào `AP_small`) nhưng `height = 60 px` (không phải người nhỏ theo tiêu chí `< 32 px` của Lab A), và ngược lại một người rộng `36 × 30 px` có `area = 1.080 > 1.024` nhưng `height = 30 < 32 px`.

### Câu 4: Quy tắc xác minh `IoU >= 0.50` hoạt động thế nào và tại sao phải ghép toàn bộ `person` trước khi lọc `height < 32 px`?
- Trong `src/verify.py` và `src/protocol/matching.py` (`match_all_persons_before_height_filter = true`), toàn bộ dự đoán `yolo26n-seg` (`conf >= 0.30`) được sắp xếp theo `confidence` giảm dần và ghép **1-1 tham lam (`IoU >= 0.50`)** với **toàn bộ** ground-truth `person` hợp lệ (`iscrowd == 0`), **sau đó** mới lọc những GT chưa ghép có `0 < height < 32 px` để đếm FN.
- **Lý do bắt buộc ghép trước khi lọc:** Nếu lọc `h < 32 px` trước rồi mới ghép, một dự đoán vốn đã ghép đúng với người `medium` (`h = 33 px`) đứng ngay cạnh có thể bị tái sử dụng trái phép để ghép cho người nhỏ (`h = 30 px`), làm đếm thiếu FN.

### Câu 5: Nhóm đã kiểm tra xem kết quả FN có phụ thuộc vào thuật toán ghép tham lam (`greedy_conf`) hay tối ưu toàn cục (`hungarian`) chưa?
- Đã kiểm chứng trực tiếp trong `reports/STATISTICAL_ROBUSTNESS.md` (trên V1 DEV `N=40`, `89` GT `person`, `23` small GT): **`greedy_conf` và `hungarian` (`linear_sum_assignment`) cho kết quả giống hệt nhau 100%** (`54 TP / 16 FP / 35 FN` toàn bộ; `5 TP / 18 FN` cho nhóm `< 32 px`; chênh lệch `0.0000`).

---

## Nhóm B — Dữ liệu, Bản quyền & Chống Rò rỉ (Câu 6–11)

### Câu 6: Tập dữ liệu V1 (200 ảnh COCO 2017 `val2017`) được tách như thế nào (`seed=16`) và vì sao `group_id = unknown`?
- Từ `instances_val2017.json`, nhóm lấy mẫu cố định với **`seed=16`** thành **200 ảnh**: **`40` ảnh `DEV`** (phân tích tương quan, chọn tham số SAHI) và **`160` ảnh `POOL`** (kho ứng viên mù nhãn, từ đó chọn `K=30`).
- Trong `data_manifest.csv`, cột `group_id` ghi là **`unknown`** vì COCO `val2017` là tập ảnh Flickr đơn lẻ, không cung cấp mã cảnh quay, chuyến thu hay chuỗi video liên tiếp để gom cụm.

### Câu 7: Nhóm đảm bảo chống Data Leakage trên V1 bằng quy trình kỹ thuật cụ thể nào?
- **Cách ly tệp:** Nhãn kiểm định `private_gt/annotations_pool.json` nằm trong `.gitignore`; script chọn mẫu `src/select.py` chỉ đọc `public_pool/metadata.json`, `artifacts/pool_yolo_preds.json` và `artifacts/pool_sahi_480.json`.
- **Khóa mật mã trước khi mở GT:** Tại Git commit **`783aabb`** (`2026-11-30T09:16:53Z`), nhóm băm SHA-256 của `baseline_locked.csv`, `proposed_locked.csv`, `public_pool/metadata.json` và `docs/PROTOCOL.md` vào `artifacts/selection_hashes.json`. Khi chạy `src/verify.py`, script xác minh khớp 4/4 mã SHA-256 trước khi đọc `private_gt/annotations_pool.json` (`reports/DATA_LEAKAGE_AUDIT.md`).

### Câu 8: Nhóm kiểm tra trùng lặp ảnh giữa DEV và POOL như thế nào?
- Chạy kiểm tra 2 lớp trong `src/split_data.py` và `src/protocol/dataset_contract.py`: (1) **SHA-256 nhị phân** bắt ảnh giống hệt từng byte, và (2) **Perceptual Hash (`pHash`)** khoảng cách Hamming `<= 4` bắt ảnh nén/resize lại.
- Kết quả: **0 cặp trùng lặp** nội bộ và **0 cặp trùng lặp** giữa DEV và POOL trên cả V1 (`40/160`) lẫn Thịnh V2 (`50/150`).

### Câu 9: Về bản quyền (`rights_status`, `share_allowed`, giấy phép ND), bộ V1 và bộ Thịnh V2 khác nhau thế nào?
- **V1 (`data_manifest.csv`):** Kiểm tra từng ảnh Flickr và nhãn COCO CC BY 4.0 đạt **`200/200` `rights_status=allowed`**, **`share_allowed=yes`**, `approved_use=lab` → được phép lưu và chia sẻ 4 ảnh minh chứng trong `evidence/screenshots/`.
- **Thịnh V2 (`artifacts/thinh_v2_manifest.csv`):** **`69/200` ảnh (`34.5%` — gồm `23/50` DEV và `46/150` POOL) có `share_allowed=review` do giấy phép NoDerivs (ND)**. Theo kiểm toán bản quyền (`reports/DATASET_ACCEPTANCE_THINH_V2.md`), các ảnh ND này chỉ dùng cho đánh giá nội bộ `lab-noncommercial`, **không được phân phối công khai các ảnh cắt/chỉnh sửa phái sinh**.

### Câu 10: Bộ dữ liệu Thịnh V2 (`DeA_data_coco200_dongnguoi`) có kết quả Data Quality Gate và thiên lệch chọn mẫu ra sao?
- **Data Quality Gate (`7/8` PASS, `1/8` FAIL):** Đạt toàn vẹn PIL, bản quyền, `duplicate_rate = 0`, `cross_split_overlap = 0`, `coverage = 1.000`, `concentration = 0.044`; nhưng **FAIL ở `cross_version_overlap = 24`** vì có 24 ảnh trùng với 200 ảnh V1 (ví dụ `7511`, `282037`, `369812`, `374545`, `74646`).
- **Thiên lệch chọn mẫu (GT-based curation bias):** Bộ này lọc từ COCO theo điều kiện `>= 5` người `< 40 px` mỗi ảnh, nên `49/50` ảnh DEV đều có FN (`base_rate = 0.980`, `298` người nhỏ, `234` FN). Điều này làm trần `Yield@K` tiến sát `1.000` cho mọi phương pháp (kể cả `M00_Random`) và thu hẹp `Lift@K`.

### Câu 11: Vì sao Protocol V2 cấm tuyệt đối dùng lại V1 POOL (`160` ảnh) và cơ chế bảo vệ trong code là gì?
- Vì `private_gt/annotations_pool.json` của V1 **đã được mở** ở cuối V1 (`commit 2caafa7`), mọi thử nghiệm V2 chạy lại trên V1 POOL đều vi phạm quy tắc tập kiểm định không tái sử dụng (*Non-Reusable Test Set Rule*).
- Trong nhánh `research/protocol-v2`, hàm `assert_dev_only(images_dir)` ở `src/benchmarks/dev_gpu_benchmarks.py` tự động ném **`PermissionError("ANTI-LEAKAGE VIOLATION")`** nếu đường dẫn chạm `"public_pool"` hoặc `"private_gt"`, đảm bảo 100% benchmark V2 chỉ chạy trên `DEV`.

---

## Nhóm C — Phương pháp, Tương quan & Giải đấu V2 (Câu 12–17)

### Câu 12: `SAHI-480 Disagreement Mining` + tie-breaker xếp hạng các ảnh POOL không nhãn bằng cách nào?
- Chạy `yolo26n-seg` toàn ảnh (`imgsz=640, conf>=0.30`) lấy tập $P_{\text{full}}$ và chạy `SAHI` (`tile_size=480, overlap=0.20, aux_conf=0.25`) lấy tập $P_{\text{sahi}}$.
- Các hộp trong $P_{\text{sahi}}$ không khớp được với $P_{\text{full}}$ (`IoU < 0.50`) được xem là **bất đồng**, cộng dồn độ tin cậy thành `sahi_480_score`.
- Xếp hạng Top-`30` tất định theo 3 khóa: (1) `sahi_480_score` giảm dần → (2) `yolo_person_count` giảm dần (phá vỡ đồng hạng khi `sahi_480_score == 0`) → (3) `image_id` tăng dần.

### Câu 13: Vì sao trên V1 DEV nhóm chọn `SAHI-480` thay vì `SAHI-320` hay `SAHI-160`?
- Trên V1 DEV (`N=40`), `SAHI-480` đạt **Precision = `1.0000` (`4/4`)**, **F1 = `0.8000`**, và Spearman **$\rho = +0.8260$**, vượt trội `SAHI-320` (`Precision = 0.80`, `F1 = 0.7273`, $\rho = +0.7284$, bị `1` ảnh FP `110042`).
- So với `SAHI-160` (`p50 = 485.38 ms`, `714` tiles, `AP = 0.5591`, `10` ảnh FP ở `c=0.15`), `SAHI-480` nhanh hơn gần **`10×`** (`p50 = 50.43 ms`, `85` tiles, giảm `87.7%` compute) mà vẫn thu hồi cùng **`16/18` (`88.89%`)** hộp FN nhỏ trên DEV.

### Câu 14: Diễn giải tương quan Spearman trên DEV thế nào và tại sao `correlation != causation`?
- Trên V1 DEV (`N=40`), `sahi_480_score` đạt $\rho = +0.8260$ ($p = 5.34 \times 10^{-11}$), `yolo_detected_persons` đạt $\rho = +0.4833$ ($p = 0.00158$), và `median_person_height_px` đạt $\rho = -0.7563$ ($n=20$).
- **Tương quan không đồng nghĩa nhân quả (`correlation != causation`):** Việc ảnh có nhiều người YOLO thấy (`yolo_person_count` cao) không *gây ra* lỗi FN; cả hai cùng bắt nguồn từ **yếu tố ẩn (confounder)** là bối cảnh đông người ngoài đời thực (nhiều người đứng ở nhiều khoảng cách xa gần khác nhau). Tương tự, các biến GT (`gt_total_persons`, `median_person_height_px`) chỉ dùng để giải thích xu hướng trên DEV, không thể dùng trên `POOL`.

### Câu 15: Phân biệt `Yield@K` với `Recall`, và tại sao `4/6 = 66.67%` không mâu thuẫn với `16/18 = 88.89%`?
- **`Yield@K`** (`TP_images@K / K`) đo tỷ lệ ảnh trúng lỗi trong **đúng ngân sách `K` ảnh được chọn** (Precision@K ở mức ảnh — dùng để chấm V1 POOL `K=30`: `13/30 = 43.33%`).
- **`Recall` (Image-level vs Object-level)** đo tỷ lệ thu hồi trên **tổng số ca lỗi hiện có**: trên V1 DEV (`6` ảnh dương tính, `18` hộp FN), `SAHI-480` bắt được **`4/6` (`66.67%`) ảnh dương tính** (đơn vị: *ảnh*), và 4 ảnh này chứa **`16/18` (`88.89%`) hộp FN nhỏ** (đơn vị: *box*); 2 ảnh bị sót (`385190`, `411754`) mỗi ảnh chỉ có đúng 1 FN nhỏ đơn lẻ.

### Câu 16: Trong giải đấu M00–M07 (V2 DEV), kết quả biên Pareto rút ra bài học gì trên V1 DEV và Thịnh V2 DEV?
- **Trên V1 DEV (`N=40`):** Toàn bộ **11 cấu hình Fixed SAHI (`M04`), `M05_Adaptive_SAHI`, và `M06_Hybrid` đều bị thống trị** trên trục `compute` vs `Yield@10` / `AP Ranking` bởi **`M02_LowConf_Small`** (`1` pass `640`, `p50 = 25.49 ms`, `total = 1.043s`, `AP = 0.8690`, `Yield@5 = 1.000`, giảm **`94.1%` compute**) và **`M07_Cascade_B50`** (`Yield@10 = 0.600`, `FN Recovery = 44.4%`, giảm **`60.8%` compute**). Ngoài ra, `M03_MultiRes_1280` đạt `p50 = 65.10 ms` với `Recovery Precision = 0.700` và `rho = 0.8266`.
- **Trên Thịnh V2 DEV (`N=50` ảnh đông người):** Do mật độ người nhỏ dày (`298` box), **`M04_SAHI_t320_o20_c25`** đứng đầu biên Pareto (`p50` vs `AP Ranking`) với `AP = 0.999`, `FN Recovery = 32.5%` (`76/234`), `p50 = 163.3 ms` (giảm `67.0%` compute so với `t160` `23.53s`).

### Câu 17: Cơ chế `Exploration Quota 20%` trong `M07_Cascade` giải quyết vấn đề gì?
- Nếu Stage 2 chỉ chạy trên ảnh có tín hiệu ở Stage 1 (`lowconf_005` + `S05`), các ảnh chứa người siêu nhỏ đơn lẻ mà detector `640` trả về **`0` prediction** (như ca `385190` trên DEV) sẽ vĩnh viễn bị bỏ qua (*confirmation bias / điểm mù tuyệt đối*).
- Khóa cứng **`20%` ngân sách Stage 2** (ví dụ `4/20` ảnh ở `B50`) cho nhóm ảnh `0-pred` giúp mở khóa điểm mù này, đưa **`Yield@10` đạt `0.600` (bắt đủ `6/6` ảnh FN trên DEV)**.

---

## Nhóm D — Kết quả Thực nghiệm, CVAT & Phân tích Lỗi (Câu 18–22)

### Câu 18: Kết quả cuối cùng trên V1 POOL (`K=30`) là bao nhiêu và 2 tầng của Proposed đóng góp thế nào?
- Trên 160 ảnh V1 POOL (`K=30`): **Baseline (`Random, seed=16`)** đạt **`4/30` (`13.33%`)**, `22` người nhỏ bị sót; **Proposed** đạt **`13/30` (`43.33%`)**, `54` người nhỏ bị sót (**`+30.00 pp`**, gấp **`3.25×` tỷ lệ ảnh lỗi**, **`2.45×` số người nhỏ**).
- **Phân rã 2 tầng:** Tầng 1 (`sahi_score > 0`, Rank 1–11) đóng góp **`7/11` (`63.64%`)** ảnh lỗi và **`36/54` (`66.67%`)** người nhỏ bị sót; Tầng 2 (`sahi_score == 0`, tie-breaker `yolo_person_count`, Rank 12–30) đóng góp thêm **`6/19` (`31.58%`)** ảnh lỗi và **`18`** người nhỏ.

### Câu 19: Độ vững thống kê trên V1 DEV (`N=40`) qua LOO và Bootstrap 95% CI cho thấy điều gì?
- Tập DEV chỉ có **6/40 ảnh dương tính** và riêng 2 ảnh cụm dày (`374545` và `74646`) chiếm **`72.2%` (`13/18`)** tổng FN nhỏ → bắt buộc phân tích ở **cấp độ ảnh** (không lấy mẫu cấp box).
- Qua kiểm định **LOO** và **Image-level Bootstrap (`1000` resamples, `seed=16`)**: `sahi_t480` ($\rho = 0.8260$, LOO $\ge 0.7804$, 95% CI `[0.5199, 1.0000]`) và `res_1280` ($\rho = 0.8266$, 95% CI `[0.5199, 1.0000]`) vững chắc hơn hẳn `res_960` (95% CI cắt qua 0: `[-0.0367, 0.9060]`). Tuy nhiên, 95% CI của `Yield@10` còn rộng (`[0.10, 0.80]`), nên cần xác nhận trên POOL.

### Câu 20: Gói CVAT XML 1.1 gồm những nhãn nào và 4 ảnh minh chứng (`evidence/screenshots/`) thể hiện điều gì?
- Gói `artifacts/cvat_t048_export.xml` (`53` ảnh hợp nhất, pass `8/8` unit test) dùng **4 nhãn**: `GT_PERSON` (`#22c55e`), `YOLO_PERSON` (`#3b82f6`), `SAHI_PERSON` (`#f59e0b`), `MISSED_SMALL_PERSON` (`#ef4444`).
- **4 ảnh minh chứng:**
  1. `01_proposed_tp_sahi_caught.png` (`image_id=7511`, `sahi_score=1.2812`, `10` FN nhỏ, `verified=true`): Proposed bắt trúng chùm người nhỏ bị sót.
  2. `02_yolo_missed_small_person.png` (`image_id=282037`, `sahi_score=0.8426`, `8` FN nhỏ, `verified=true`): Minh họa rõ người `< 32 px` bị YOLO `640` bỏ qua.
  3. `03_proposed_fp_limitation.png` (`image_id=225670`, Rank 6 Proposed, `sahi_score=0.3021`, `verified=false`): Ca báo động giả điển hình.
  4. `04_dense_crowd_or_tiebreaker.png` (`image_id=95862`, `sahi_score=0.0`, `yolo_person_count=12`, `3` FN nhỏ, `verified=true`): Chứng minh tầng tie-breaker hoạt động hiệu quả.

### Câu 21: Nguyên nhân gốc rễ của ca sai `image_id=225670` (Rank 6 Proposed) là gì và cách khắc phục?
- Ảnh `000000225670.jpg` có `gt_persons = 0` (`missed_small_count = 0`) nhưng đạt `sahi_score = 0.3021`. Nguyên nhân gốc rễ là SAHI-480 dùng ngưỡng phụ **`aux_conf = 0.25`** (thấp hơn ngưỡng xác minh `0.30`), khiến một lát cắt phóng đại nhận nhầm chi tiết nền thành `1` người (`sahi_persons = 1`).
- **Hướng khắc phục:** Kết hợp kiểm duyệt mù trên CVAT để loại FP của miner, hoặc trong V2 cân nhắc `M03_MultiRes_1280` (`Recovery Precision = 0.700`, `0` ảnh FP trên V1 DEV) / lọc bất đồng đa tín hiệu.

### Câu 22: Tại sao `submission.json` hiện giữ `status="partial"` và các bước hoàn tất CVAT còn lại là gì?
- Khi chạy `src/build_cvat_bundle.py`, bước upload API tự động lên `https://cvat.edufun.ai` trả về **`HTTP 401`** (`CVAT authentication failed`, token trong `.env.local` hết hạn — `artifacts/cvat_upload_status.json`).
- Theo xác nhận của Bảo, hai checklist đã hoàn tất: **53/53 frame** trong `artifacts/cvat_review_frames.csv` và **292/292 box FN** đều ở trạng thái `COMPLETE`. Lần upload online gần nhất được ghi trong `artifacts/cvat_upload_status.json` trả về **`HTTP 401`**; đồng bộ lên `https://cvat.edufun.ai` vẫn chưa hoàn tất.
- Vì vậy, nhóm giữ `submission.json` ở trạng thái `partial`. Bước tiếp theo là đồng bộ lên server online bằng thông tin xác thực hợp lệ và lưu bằng chứng xác nhận; chỉ chuyển `submission.json` sang `completed` sau khi nghiệm thu đồng bộ.

---

## Nhóm E — Giá trị Ứng dụng, Giới hạn & Đóng góp Thành viên (Câu 23–25)

### Câu 23: PedMine ứng dụng ở đâu trong quy trình dữ liệu ADAS/xe tự lái và tiết kiệm công sức gán nhãn thế nào?
- PedMine đóng vai trò **cổng lọc ưu tiên (Bước 2: Failure Mining & Triage)** nằm giữa *AI Pre-labeling* (Bước 1) và *Human Review trên CVAT* (Bước 3) trước khi đưa dữ liệu sửa lỗi vào retrain (Bước 4).
- Với định mức `45 giây/ảnh`, mô phỏng trên `300` ảnh tốn `3.75 giờ` nếu duyệt hết, còn chọn Top-`30` tốn `22.5 phút` (tiết kiệm `90%` thời gian rà soát). Theo PoC V1 POOL, hiệu suất tìm ảnh có lỗi tăng từ **`10.67` lên `34.67` ca lỗi/giờ** (**`3.25×`** — chỉ xem `2.31` ảnh là trúng `1` ảnh lỗi thay vì `7.50` ảnh).

### Câu 24: Những giới hạn khoa học quan trọng nhất của nghiên cứu hiện tại là gì?
1. **COCO `val2017` là PoC, không phải dữ liệu ADAS thực địa** (thiếu góc camera gắn xe, chuyển động mờ, điều kiện thời tiết/ODD).
2. **Chưa chạy vòng retrain** trên dữ liệu đã sửa nhãn để đo mức cải thiện `AP_small` thực tế sau huấn luyện lại.
3. **Cỡ mẫu kiểm định nhỏ** (`40` DEV / `160` POOL, `K=30`), ảnh COCO cạnh dài ~`640 px` (tile `480` chỉ phóng ~`1.33×`), `yolo26n-seg.pt` đã tiền huấn luyện trên COCO, và thiếu `group_id` cảnh quay.
4. **Bộ V2 của Thịnh** hiện còn `24` ảnh trùng V1 (`cross_version_overlap` FAIL) và thiên lệch chọn mẫu (`base_rate = 0.980`) nên chưa được phép mở V2 POOL.

### Câu 25: Đóng góp cụ thể của 3 thành viên Team T048 là gì?
- **Bùi Văn Thịnh (`2A202604040`, `@buivanthinhtxt-del` — Trưởng nhóm):** Nghiên cứu tài liệu COCO/SAHI, tải & tách 200 ảnh V1 (`seed=16`), kiểm tra bản quyền `data_manifest.csv` (`200/200 allowed`), phân tích tương quan Spearman trên DEV, chuẩn bị bộ mở rộng V2 (`DeA_data_coco200_dongnguoi`).
- **Phạm Phú Nguyễn Hưng (`2A202604062`, `@phamphunguyenhung` — Protocol & Methodology):** Thiết kế giao thức chống Data Leakage V1/V2, chạy `yolo26n-seg` & `SAHI-480`, khóa SHA-256 tại commit `783aabb`, kiểm định `src/verify.py`, chạy benchmark GPU & giải đấu M38 (`M00–M07`), phân tích Pareto & biên soạn báo cáo/tài liệu bảo vệ.
- **Bảo (*Cần xác minh MSSV*, `@baodu1204` — CVAT & Visual Verification):** Xây dựng pipeline xuất CVAT XML 1.1 (`src/cvat_export.py`, `src/build_cvat_bundle.py`), tạo 4 ảnh minh chứng (`evidence/screenshots/`), phân tích ca lỗi `image_id=225670`, và phụ trách làm mới token CVAT để rà soát mù 53 frame.

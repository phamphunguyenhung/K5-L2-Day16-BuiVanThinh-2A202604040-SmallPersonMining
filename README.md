# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót

Tìm thêm ảnh chứa người nhỏ mà mô hình đã bỏ sót. So sánh cách tìm của nhóm với chọn ngẫu nhiên. Đây là bài làm theo nhóm.

## Nộp bài theo 4 bước

1. Sao chép cả thư mục mẫu của đề A. Giữ nguyên tên tệp và tiêu đề cột CSV.
2. Mở `submission.json`. Điền mã nhóm vào `group_id` và cấu hình thử nghiệm vào mục `protocol`. Giữ nguyên `schema` và `track`. Đổi `status` thành `completed` nếu đã hoàn thành, hoặc `partial` nếu nộp phần đã làm. Với bài chạy lỗi, ghi bước lỗi, log và hướng sửa trong báo cáo.
3. Điền `data_manifest.csv` và các bảng trong `evidence/` rồi lưu CSV dạng UTF-8. Hoàn thành phần **Khung báo cáo nộp bài** bên dưới.
4. Chuẩn bị một link repo hoặc notebook mà người chấm có quyền xem. Đặt README, JSON và CSV cùng bài nộp. Nếu dùng notebook, đính kèm hoặc liên kết tới các tệp minh chứng từ notebook. Xem thông báo của Lab Coach về kênh nộp, thời hạn và ai cần gửi link.

## Cách làm và ghi kết quả

- Trong `protocol.target_failure`, định nghĩa người nhỏ và thế nào là một ca bỏ sót. Nếu dùng mô hình phát hiện, ghi phiên bản, ngưỡng tin cậy và ngưỡng IoU (độ chồng giữa hai khung bao) dùng để xác minh.
- Chọn cùng `K` ảnh từ cùng kho ứng viên cho hai cách. Dùng chọn ngẫu nhiên làm đối chứng. Tách tập dùng để phát triển phương pháp khỏi kho ứng viên. Nếu giả lập kho chưa gán nhãn, chỉ mở nhãn sau khi đã chốt danh sách.
- Điền `evidence/selected.csv`. Đặt `method=baseline` cho chọn ngẫu nhiên và `method=proposed` cho cách của nhóm. Đánh `rank` từ 1 đến `K` riêng cho mỗi cách. `verified=true` khi ảnh có lỗi mục tiêu đã xác minh, `false` khi đã kiểm và ảnh không có lỗi đó.
- Báo tỷ lệ ảnh có lỗi mục tiêu cho từng cách và mức chênh theo điểm phần trăm. Nếu đối chứng bằng 0, chỉ báo chênh lệch. Minh họa ít nhất **3 ảnh** đúng hoặc sai bằng tư liệu được phép chia sẻ.

## Các cột dễ nhầm

| Trường | Cách điền |
| --- | --- |
| `group_id` | Trong `submission.json` là mã **nhóm học viên**. Trong `data_manifest.csv` là mã **cảnh, chuyến, phiên thu hoặc người tham gia** dùng để gom mẫu liên quan. Dùng `unknown` khi chưa xác định. |
| `sample_id`, `source_item_id` | `sample_id` là mã nhóm đặt để nối manifest với các bảng minh chứng. `source_item_id` là mã mẫu tại nguồn. |
| `role` | `train` = huấn luyện, `dev` = phát triển, `pool` = kho ứng viên hoặc nguồn đang phân tích, `test` = kiểm tra độc lập, `excluded` = loại khỏi thử nghiệm. Mẫu trong danh sách đã chọn phải thuộc `pool`. Tách các nhóm mẫu liên quan khi chúng thuộc những tập cần độc lập. |
| Quyền sử dụng | Ghi nguồn, URL, giấy phép hoặc điều khoản dùng, mục đích dùng, ngày và người kiểm quyền. `rights_status` dùng `allowed`, `review` hoặc `blocked`. `share_allowed` dùng `yes`, `no` hoặc `review`. Đưa mẫu chưa rõ quyền dùng vào `excluded`. Chỉ chia sẻ tư liệu gốc khi có quyền chia sẻ. |
| `seed`, `reference` | `seed` là số nguyên để có thể lặp lại lựa chọn ngẫu nhiên. Dùng `null` cho cách chạy tất định. `reference` ghi vị trí bằng chứng đã kiểm trong báo cáo hoặc tệp được phép chia sẻ. Các cờ trong CSV dùng `true` hoặc `false`. |

## Ví dụ điền mẫu

Các ID, số liệu và nguồn dưới đây là dữ liệu giả lập. Khi nộp, thay bằng dữ liệu của nhóm.

`submission.json`

```json
{
  "schema": "day16-codex-v1",
  "group_id": "NHOM-DEMO",
  "track": "A",
  "status": "completed",
  "protocol": {
    "pool": "kho-demo-v1",
    "evaluation_unit": "image",
    "baseline": {
      "name": "Lấy mẫu ngẫu nhiên",
      "seed": 16
    },
    "proposed": {
      "name": "Tìm ảnh tương tự",
      "seed": null
    },
    "split_rule": "Tách tập dev khỏi kho ứng viên theo cảnh.",
    "verification_rule": "Đối chiếu nhãn gốc và dự đoán sau khi khóa danh sách. Ngưỡng tin cậy 0,30 và IoU 0,50.",
    "k": 2,
    "target_failure": "Ảnh có ít nhất một người cao dưới 32 px mà detector bỏ sót."
  }
}
```

`data_manifest.csv` minh họa một dòng. Thêm một dòng cho mỗi mẫu dùng trong các bảng minh chứng.

```csv
sample_id,source_name,source_url,source_version,source_item_id,access_date,license_ref,rights_status,approved_use,rights_checked_on,rights_checked_by,share_allowed,transformations,checksum,role,group_id
img-01,DuLieuDemo,https://example.org/day16-demo,v1,goc-01,2026-11-29,Giay-phep-demo,allowed,lab,2026-11-29,Nguoi-kiem-demo,no,none,,pool,scene-01
```

`evidence/selected.csv`

```csv
method,rank,sample_id,verified,reference
baseline,1,img-02,false,README.md
baseline,2,img-03,false,README.md
proposed,1,img-01,true,README.md
proposed,2,img-02,false,README.md
```

Kết quả ví dụ: đối chứng 0/2, cách của nhóm 1/2, chênh lệch **+50 điểm phần trăm**.

## Khung báo cáo nộp bài — Nhóm T048

> **Trạng thái nộp bài (`submission.json`):** `partial` — Toàn bộ pipeline tự động, kiểm định chống rò rỉ dữ liệu, xuất gói CVAT XML 1.1 và 4 ảnh minh chứng đã hoàn tất và vượt qua QC; chỉ còn bước làm mới token CVAT (lỗi `401` khi upload tự động) và rà soát thủ công của thành viên Bảo (`PENDING_BAO_REVIEW`).

### Vấn đề và nghiên cứu

- **Phạm vi & Định nghĩa lỗi mục tiêu (`target_failure`):** Nhóm T048 nghiên cứu bài toán tìm thêm ảnh chứa **người kích thước nhỏ bị bỏ sót** (`Small Person False Negative Mining`) trên bộ dữ liệu COCO 2017 Validation. Một ca lỗi được xác định khi ảnh có ít nhất một nhãn thật `person` hợp lệ (`category_id == 1`, `iscrowd == 0`, chiều cao khung bao trên ảnh gốc `0 < height < 32` px) bị mô hình mục tiêu **`yolo26n-seg.pt`** (`imgsz = 640`, `conf >= 0.30`) bỏ sót qua quy tắc khớp 1-1 (`IoU >= 0.50`).
- **Giả thuyết kỹ thuật:** Khi chạy suy luận toàn ảnh ở `imgsz = 640`, người cao `< 32` px bị nén chỉ còn vài ô đặc trưng trên feature map nên dễ rơi xuống dưới ngưỡng `conf = 0.30`. Nếu cắt ảnh thành các lát cắt chồng lấn bằng **SAHI** (`tile_size = 480`, `overlap_ratio = 0.20`, `aux_conf = 0.25`) và đối chiếu với dự đoán toàn ảnh (`IoU < 0.50`), các vùng **bất đồng (disagreement)** mà SAHI phát hiện nhưng YOLO toàn ảnh bỏ qua sẽ là tín hiệu mạnh để định vị ảnh chứa người nhỏ bị bỏ sót mà không cần chạm vào nhãn thật.
- **Tài liệu kỹ thuật đã tham khảo (`docs/RESEARCH.md`):**
  1. **Microsoft COCO: Common Objects in Context** — Lin et al., ECCV 2014 ([arXiv:1405.0312](https://arxiv.org/abs/1405.0312)) và cổng dữ liệu chính thức [cocodataset.org](https://cocodataset.org/): làm rõ cấu trúc JSON, cờ `iscrowd`, và sự khác biệt giữa `AP_small` (`area < 32^2`) với tiêu chí `height < 32 px` của Lab A.
  2. **SAHI: Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection** — Akyon et al., ICIP 2022 ([arXiv:2202.06934](https://arxiv.org/abs/2202.06934) & [obss/sahi](https://github.com/obss/sahi)): cơ sở thiết kế bộ khai thác bất đồng không cần nhãn (`SAHI-480 Disagreement Mining`).
- **Căn cứ chốt phương pháp trên tập DEV (`N = 40`, `reports/CORRELATION.md`):**
  - `sahi_480_score` đạt tương quan hạng Spearman **$\rho = +0.8260$** ($p = 5.34 \times 10^{-11}$) với số người nhỏ bị bỏ sót, đạt **Precision = 1.00 (4/4)** và **F1 = 0.80** (cao hơn `sahi_320_score` với $\rho = +0.7284$, F1 = 0.7273).
  - `yolo_person_count` đạt tương quan **$\rho = +0.4833$** ($p = 0.00158$), được chọn làm **tie-breaker** tất định khi `sahi_480_score == 0`.

### Dữ liệu và quyền sử dụng

- **Nguồn dữ liệu & Quyền sử dụng (`data_manifest.csv`):** Nhóm trích xuất ngẫu nhiên (`seed = 16`) **200 ảnh** từ **COCO 2017 Validation (`val2017`)**. Toàn bộ 200 dòng trong `data_manifest.csv` đã được kiểm tra giấy phép từng ảnh Flickr (cùng nhãn COCO theo CC BY 4.0): **200/200 mẫu** có `rights_status = allowed`, `share_allowed = yes`, `approved_use = lab`.
- **Cách chia tập & Kiểm tra trùng lặp (`src/split_data.py`, `data/dedup_report.json`):**
  - **DEV (`40` ảnh):** Dùng để phân tích tương quan và hiệu chỉnh tham số SAHI.
  - **POOL (`160` ảnh):** Đóng vai trò kho ứng viên chưa gán nhãn; ảnh và metadata nằm tại `public_pool/`, còn nhãn kiểm định nằm riêng tại `private_gt/annotations_pool.json` (được liệt kê trong `.gitignore`).
  - **Khử trùng lặp:** Kiểm tra 2 lớp bằng SHA-256 nhị phân và perceptual hash (`pHash`) xác nhận **0 ảnh trùng lặp** giữa DEV và POOL.
- **Quyền mô hình:** Trọng số `yolo26n-seg.pt` (`SHA-256: 361fbfab...`) dùng cho mục đích học thuật/kiểm định trong Lab A, không huấn luyện lại.
- **Giới hạn dữ liệu:** COCO `val2017` không có mã cảnh quay/chuỗi video nên `group_id` trong `data_manifest.csv` được ghi là `unknown`.

### Cài đặt và chạy lại

- **Môi trường & Thư viện (`requirements.txt`):** Python 3.11+, `ultralytics>=8.4.0`, `torch>=2.5.0`, `numpy>=1.26.0`, `scipy>=1.11.0`, `pandas>=2.1.0`, `matplotlib>=3.8.0`, `Pillow>=10.0.0`, `imagehash>=4.3.1`, `pycocotools>=2.0.7`, `PyYAML>=6.0.1`, `requests>=2.31.0`.
- **Cấu hình chuẩn (`configs/experiment.yaml`):** `seed=16`, `k=30`, `imgsz=640`, `conf_threshold=0.30`, `iou_verify=0.50`, `tile_size=480`, `overlap_ratio=0.20`, `aux_conf=0.25`.
- **Thứ tự chạy lại pipeline (hoặc chạy nhanh bước kiểm định khi demo):**

```powershell
# 1. Cài đặt thư viện (nếu tạo môi trường mới)
pip install -r requirements.txt

# 2. Chạy kiểm định cuối cùng (kiểm tra SHA-256 lock + chấm điểm Baseline vs Proposed)
python src/verify.py

# 3. Chạy unit tests kiểm tra logic xuất CVAT XML 1.1
python -m unittest discover -s tests -v
```

*(Chi tiết giải thích từng bước cho người mới xem tại [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) và [docs/PROTOCOL.md](docs/PROTOCOL.md).)*

### Đối chứng và kết quả

- **Điều kiện đối chứng công bằng:** Cả hai phương pháp cùng chọn **`K = 30` ảnh** từ **cùng 160 ảnh `POOL`** (đơn vị đánh giá: `image`). Toàn bộ giao thức và 2 danh sách Top-30 (`artifacts/baseline_locked.csv`, `artifacts/proposed_locked.csv`) đã được khóa tại commit **`783aabb`** kèm mã băm SHA-256 trong `artifacts/selection_hashes.json` trước khi mở `private_gt/annotations_pool.json` ([reports/DATA_LEAKAGE_AUDIT.md](reports/DATA_LEAKAGE_AUDIT.md)).

| Chỉ số đánh giá (`K = 30`, đơn vị: ảnh) | Baseline (Random, `seed=16`) | Proposed (SAHI-480 + Tie-breaker) | Chênh lệch (Proposed − Baseline) |
| :--- | :---: | :---: | :---: |
| **Số ảnh được chọn** | 30 | 30 | 0 |
| **Ảnh có lỗi bỏ sót người nhỏ (`verified=true`)** | **4 / 30** | **13 / 30** | **+9 ảnh** |
| **Ảnh không có lỗi (`verified=false`)** | 26 / 30 | 17 / 30 | −9 ảnh |
| **Tỷ lệ phát hiện lỗi (`yield`)** | **13.33%** | **43.33%** | **+30.00 điểm phần trăm** (gấp 3.25×) |
| **Tổng số người nhỏ bị bỏ sót tìm thấy** | **22** | **54** | **+32 người nhỏ** (gấp 2.45×) |

- **Đóng góp theo tầng của Proposed:**
  - Tầng 1 (`sahi_score > 0`, Rank 1–11): **7 / 11 ảnh (`63.64%`)** `verified=true`, thu hồi **36 / 54** người nhỏ bị bỏ sót.
  - Tầng 2 (`sahi_score == 0`, tie-breaker `yolo_person_count`, Rank 12–30): **6 / 19 ảnh (`31.58%`)** `verified=true`, thu hồi thêm **18** người nhỏ bị bỏ sót.
- **Đường dẫn bằng chứng:**
  - Bảng kết quả từng mẫu (`60` dòng): [evidence/selected.csv](evidence/selected.csv)
  - Báo cáo thực nghiệm chi tiết: [reports/EXPERIMENT_RESULTS.md](reports/EXPERIMENT_RESULTS.md)
  - Tóm tắt JSON & chi tiết 53 ảnh union: [reports/verification_summary.json](reports/verification_summary.json), [artifacts/pool_verification_details.json](artifacts/pool_verification_details.json)
  - 4 ảnh minh chứng trực quan: [evidence/screenshots/](evidence/screenshots/) (`01_proposed_tp_sahi_caught.png`, `02_yolo_missed_small_person.png`, `03_proposed_fp_limitation.png`, `04_dense_crowd_or_tiebreaker.png`)

### Phân tích lỗi và bước tiếp theo

- **Phân tích ca sai điển hình (`evidence/screenshots/03_proposed_fp_limitation.png` — `image_id=225670`):**
  - Ảnh `000000225670.jpg` (`640×427` px) được Proposed xếp ở **Rank 6** với `sahi_score = 0.3021` (đồng thời xuất hiện ở **Rank 21** của Baseline), nhưng kết quả xác minh là **`verified = false`** (`gt_persons = 0`, `missed_small_count = 0`).
  - **Nguyên nhân gốc rễ:** Khi chạy SAHI-480 với ngưỡng phụ `aux_conf = 0.25` (thấp hơn ngưỡng xác minh `0.30`), bộ phát hiện trên lát cắt đã sinh ra một dự đoán dương tính giả (`sahi_persons = 1`) trên vùng chi tiết nền không chứa người thật. Vì ảnh không có nhãn `person` nào nên điểm bất đồng `0.3021` trở thành báo động giả (False Positive) ở mức ảnh.
- **6 giới hạn đã ghi nhận của giao thức (`docs/PROTOCOL.md`):**
  1. Cỡ mẫu kiểm định nhỏ (`40` DEV / `160` POOL, `K = 30`).
  2. Ảnh COCO `val2017` có kích thước ~640 px nên `tile_size = 480` chỉ phóng đại nhẹ (~1.33×).
  3. Trọng số `yolo26n-seg.pt` được tiền huấn luyện trên hệ sinh thái COCO nên phản ứng trên `val2017` có thể hơi lạc quan so với dữ liệu ngoài phân phối.
  4. Không có `group_id` cảnh quay (`group_id = unknown`) nên chưa cô lập được các bối cảnh chụp tương tự nhau.
  5. `yolo26n-seg.pt` là mô hình nano chia sẻ dung lượng cho nhánh segmentation nên nhạy cảm hơn với người `< 32 px`.
  6. Đánh đổi của ngưỡng `aux_conf = 0.25` vs `0.30` gây tăng nhẹ rủi ro dương tính giả như ca `225670`.
- **Bước tiếp theo (CVAT Upload & Human Review):**
  - Tệp CVAT XML 1.1 ([artifacts/cvat_t048_export.xml](artifacts/cvat_t048_export.xml)) cho 53 ảnh hợp nhất đã xuất hoàn chỉnh, nhưng lần đẩy tự động lên `https://cvat.edufun.ai` trả về mã lỗi **`401` (token trong `.env.local` hết hạn)** ([artifacts/cvat_upload_status.json](artifacts/cvat_upload_status.json)).
  - **Hành động tiếp theo:** Thành viên **Bảo** đăng nhập lại CVAT để làm mới token, upload `artifacts/cvat_t048_export.xml`, hoàn tất rà soát thủ công 53 frame đang ở trạng thái `PENDING_BAO_REVIEW` trong `artifacts/cvat_review_frames.csv`, rồi cập nhật `submission.json` từ `partial` sang `completed`.

### Demo và đóng góp

- **Kịch bản Demo 3 phút:** Xem chi tiết tại [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#phần-2-kịch-bản-demo--bảo-vệ-3-phút-3-thành-viên) (phân vai 60 giây/người, có lệnh chạy trực tiếp `src/verify.py` và giải thích ca sai `image_id=225670`).
- **Đóng góp của từng thành viên (`TEAM.md`):**

| Thành viên | MSSV / GitHub | Đóng góp chính & Trạng thái |
| :--- | :--- | :--- |
| **Bùi Văn Thịnh** *(Trưởng nhóm)* | `2A202604040` · `@buivanthinhtxt-del` | Nghiên cứu tài liệu COCO/SAHI (`docs/RESEARCH.md`), tải & tách 200 ảnh (`src/download_coco.py`, `src/split_data.py`), kiểm tra bản quyền `data_manifest.csv` (200/200 `allowed`), phân tích tương quan DEV (`src/correlation.py`, `reports/CORRELATION.md`). |
| **Phạm Phú Nguyễn Hưng** | `2A202604062` · `@phamphunguyenhung` | Thiết kế giao thức chống rò rỉ (`docs/PROTOCOL.md`), chạy `yolo26n-seg` & SAHI-480 (`src/detect.py`, `src/mine.py`), khóa SHA-256 Top-30 (`src/select.py`, commit `783aabb`), kiểm định `src/verify.py`, hoàn thiện `submission.json`, `reports/EXPERIMENT_RESULTS.md`, `reports/DATA_LEAKAGE_AUDIT.md`, `docs/HOW_IT_WORKS.md`, `README.md`. |
| **Bảo** | *Cần xác minh MSSV* · `@baodu1204` | Chuẩn bị pipeline xuất CVAT XML 1.1 (`src/cvat_export.py`, `src/build_cvat_bundle.py`), tạo 4 ảnh minh chứng (`evidence/screenshots/`), phân tích ca sai `image_id=225670`. **Trạng thái hiện tại:** Đang chờ làm mới token CVAT (`401`) và hoàn tất rà soát thủ công 53 frame (`PENDING_BAO_REVIEW`); MSSV đầy đủ được giữ nguyên trạng thái *cần xác minh*. |

---

## Protocol V2 (`PedMine` — M38 Framework)

> **Nhánh nghiên cứu:** `research/protocol-v2` · **Trạng thái hiện tại:** Hoàn tất hạ tầng kiểm định **DEV-only** (`N=40`), Data Quality Gate 9 bước, và benchmark GPU thực đo (`Quadro P1000`); **V2 POOL đang chờ** bộ dữ liệu độc lập mới từ trưởng nhóm **Bùi Văn Thịnh** (*cấm tuyệt đối tái sử dụng V1 POOL đã mở nhãn*).
>
> **Tài liệu cốt lõi V2:** [docs/BEGINNER_EXPLANATION.md](docs/BEGINNER_EXPLANATION.md) *(Dễ hiểu cho 3 thành viên)* · [docs/PROTOCOL_V2.md](docs/PROTOCOL_V2.md) *(Đặc tả đầy đủ)* · [docs/EXPERIMENT_DESIGN.md](docs/EXPERIMENT_DESIGN.md) *(Thiết kế M38 & Cascade)* · [docs/METRIC_DICTIONARY.md](docs/METRIC_DICTIONARY.md) · [reports/DATASET_ACCEPTANCE_V2.md](reports/DATASET_ACCEPTANCE_V2.md) · [reports/DATA_LEAKAGE_AUDIT_V2.md](reports/DATA_LEAKAGE_AUDIT_V2.md)

### 4 Thẻ KPI Cốt lõi (Observed V1 POOL PoC & V2 DEV Benchmarks)

| `Yield@30` *(V1 POOL PoC)* | `FN Recovery` *(V2 DEV, 18 hộp FN)* | `p50 ms` *(Quadro P1000 DEV)* | `FN/hour` *(45s/ảnh, K=30)* |
| :---: | :---: | :---: | :---: |
| **`43.33%`** (`13/30` ảnh)<br>**`+30.00 pp`** (**`3.25×`** vs Baseline `13.33%`)<br>*(V2 POOL chờ dữ liệu mới)* | **`38.9%`** (`7/18`) @ `High-Res 1280` (`0` ảnh FP)<br>**`50.0%`** (`9/18`) @ `SAHI-224` · **`55.6%`** (`10/18`) @ `SAHI-160 c=0.15`<br>*(Baseline `640` bỏ sót `18/23 = 78.26%`)* | **`24.0 ms`** (`640` 1-pass)<br>**`25.5 ms`** (`lowconf 0.05`) · **`65.1 ms`** (`1280`, $\rho=0.9148$)<br>**`50.4 ms`** (`SAHI-480`) · **`294.9 ms`** (`SAHI-224`) | **`34.67` ảnh lỗi/giờ** (`3.25×` vs `10.67` Baseline)<br>Mô phỏng `300` ảnh: **`3.75 giờ`** duyệt tay vs **`22.5 phút`** (`K=30`) |

### Nâng cấp Chính của Protocol V2 (`configs/protocol_v2.yaml`)

- **Data Quality Gate 9 bước (`src/protocol/dataset_contract.py`):** Kiểm tra toàn vẹn tệp, PIL, bản quyền, trùng lặp SHA-256/`pHash`, chồng chéo DEV–POOL, chặn `100%` ảnh trùng V1 (`cross_version_overlap=0`), kiểm tra `public_pool/` sạch GT, và siết phân bố DEV (`coverage >= 0.20`, `concentration <= 0.35`).
- **6-Bin Taxonomy & Matching Chuẩn hóa (`src/protocol/matching.py`):** Phân tầng `ultra_tiny [0,8)`, `tiny [8,16)`, `small [16,24)`, `upper_small [24,32)`, `medium [32,64)`, `large [64,∞)`; bắt buộc ghép 1-1 toàn bộ `person` **trước** khi lọc `< 32 px`, đối chiếu chéo `greedy_conf` vs `hungarian`.
- **Đánh giá Đa chiều M38 (`src/metrics/evaluator.py`, `M00..M07`):** Đo đồng thời **Mining Quality** (`Yield@K`, `Delta Yield`, `Lift@K`, `AP Ranking`, `Spearman rho`, `FN Recovery`), **Compute Cost** (`p50/p95 ms`, `VRAM`, `tiles`), và **Annotation Efficiency** (`verified_discoveries_per_hour`, `images_per_discovery`).

### 5 Điểm Nhấn Hỏi–Đáp Bảo vệ (5 Defense Q&A Highlights)

1. **Nỗi đau dữ liệu FN:** Trong AI pre-labeling, lỗi vẽ nhầm (FP) chỉ mất 2 giây để xóa, nhưng lỗi bỏ sót người nhỏ `< 32 px` (FN) để lại vùng ảnh trống trơn khiến người duyệt dễ bỏ qua; `yolo26n-seg` (`imgsz=640`) bỏ sót tới **`78.26%` (`18/23`)** người nhỏ trên DEV (và **`100%`** ở bin `< 8 px`).
2. **Dữ liệu sạch & Không leakage:** Tách cứng DEV/POOL, kiểm tra bản quyền `200/200` mẫu, khử trùng lặp SHA-256 + `pHash`, khóa SHA-256 trước khi mở GT V1 (`783aabb`), và sang V2 chạy **DEV-only** (`assert_dev_only()`), cấm dùng lại V1 POOL trong lúc chờ bộ dữ liệu mới của Thịnh vượt qua 9/9 cổng Quality Gate.
3. **Lý do chọn `yolo26n-seg`:** Đây là mô hình mục tiêu cố định cực nhẹ (`24.0 ms/ảnh`, `122.9 MB` VRAM trên Quadro P1000) dùng cho thực tế; PedMine không thay thế mô hình đích mà dùng chính nó ở góc nhìn phóng đại/bất đồng chi phí thấp để phát hiện điểm mù `< 32 px` gửi về CVAT sửa nhãn.
4. **Ưu điểm Protocol V2:** Bổ sung Data Quality Gate 9 bước (phát hiện V1 DEV mới đạt `15%` coverage và `39.1%` concentration), matching 6-bin không tái sử dụng hộp, thước đo đa chiều M38 (chứng minh `imgsz=1280` đạt $\rho=0.9148$ chỉ trong `65.1 ms` thay vì đốt `485 ms` cho `SAHI-160`), và thiết kế **Cascade + Exploration Quota** tránh thiên lệch điểm mù.
5. **PoC & Mô phỏng 300 ảnh (`3.75 giờ`):** Ở định mức `45 giây/ảnh`, rà soát toàn bộ `300` ảnh tốn **`3.75 giờ`**, trong khi chọn Top-`30` (`22.5 phút`) tiết kiệm `90%` nhân lực; theo PoC V1 thực nghiệm, PedMine nâng hiệu suất tìm lỗi từ `10.67` lên **`34.67` ca/giờ** (`3.25×` — xem `2.31` ảnh trúng `1` lỗi thay vì `7.50` ảnh).


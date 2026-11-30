---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# Hướng dẫn Review & Demo CVAT — Team T048 (Day 16 Lab A)

Tài liệu này là hướng dẫn chuẩn cho thành viên review (Bảo) và người trình bày demo bảo vệ khi làm việc với bộ 6 task CVAT 1.1 đã được tách lớp sạch sẽ từ `artifacts/cvat_t048_export.xml` và `artifacts/cvat_refactored/`.

---

## 1. Mục đích của 6 Task CVAT (`T048-00-MASTER-EVIDENCE` → `T048-05-DEMO-SHORTLIST`)

Thay vì gộp tất cả bounding box vào một màn hình gây rối mắt và chồng chéo nhãn, hệ thống chia thành 6 task chuyên biệt:

| STT | Tên Task (CVAT) | Tệp XML nguồn | Số frame | Mục đích chính |
| :--- | :--- | :--- | :---: | :--- |
| 1 | `T048-00-MASTER-EVIDENCE` (`T048-DAY16-A-SMALL-PERSON-FN`) | `artifacts/cvat_t048_export.xml` | 53 | **Kho bằng chứng gốc (Master Evidence):** Lưu toàn bộ GT, YOLO, SAHI gốc và FN trên 53 ảnh duy nhất (`30 + 30 - 7` ảnh trùng) để đối chiếu kiểm toán. Không dùng trực tiếp để demo vì nhiều lớp chồng nhau. |
| 2 | `T048-01-YOLO-BASELINE` (`T048-DAY16-B-YOLO-BASELINE`) | `artifacts/cvat_refactored/task_b_yolo_baseline.xml` | 53 | **Bước 1 Demo — Baseline:** Chỉ hiển thị các dự đoán của YOLO11n (`conf >= 0.30`). Cho thấy rõ YOLO bắt tốt người lớn/trung bình nhưng bỏ sót người nhỏ ở xa (`height < 32 px`). |
| 3 | `T048-02-SAHI-DETECTION` (`T048-DAY16-C-SAHI-DETECTION`) | `artifacts/cvat_refactored/task_c_sahi_detection.xml` | 53 | **Bước 2 Demo — SAHI IoA-Cleaned:** Chỉ hiển thị các box SAHI sau khi đã khử trùng lặp nội bộ (`IoA >= 0.50`) và khử các mảnh cắt trùng với YOLO (`489` box sạch từ `964` box thô). |
| 4 | `T048-03-FN-REVIEW` (`T048-DAY16-D-FN-REVIEW`) | `artifacts/cvat_refactored/task_d_fn_review.xml` | 53 | **Task Review Thủ công (Human QC):** Chứa `292` ca `MISSED_SMALL_PERSON` mà YOLO bỏ sót (`119` ca SAHI cứu được + `173` ca còn sót). Dùng để Bảo rà soát và điền trạng thái vào `artifacts/bao_fn_review_checklist.csv`. |
| 5 | `T048-04-FINAL-QC-DEMO` (`T048-DAY16-E-FINAL-QC-DEMO`) | `artifacts/cvat_refactored/task_e_final_qc_demo.xml` | 53 | **Bước 3 Demo — Kết quả Tổng hợp Độc quyền (1-1 Accounting):** Phân loại rạch ròi từng đối tượng trên 53 frame: đã bắt (`DETECTED_PERSON`), SAHI cứu được (`RECOVERED_SMALL_PERSON`), còn sót (`UNRECOVERED_SMALL_PERSON`) và FP phụ (`AUXILIARY_FALSE_POSITIVE`). |
| 6 | `T048-05-DEMO-SHORTLIST` (`T048-DAY16-F-DEMO-SHORTLIST`) | `artifacts/cvat_refactored/task_f_demo_shortlist.xml` | 10 | **Shortlist Bảo vệ (10 ảnh sạch bản quyền):** Lọc 10 frame tiêu biểu đều có `share_allowed = yes` (đã kiểm chứng qua `thinh_v2_manifest.csv`), bao phủ 5 nhóm tình huống (`sahi_recovered_clear`, `crowded_scene`, `distant_small_persons`, `auxiliary_fp`, `both_missed`) để trình chiếu nhanh và xuất ảnh 3 cột trong `evidence/cvat_demo/`. |

---

## 2. Ý nghĩa màu sắc các nhãn (Labels)

| Nhãn (Label) | Màu hiển thị | Mã Hex | Ý nghĩa & Thuộc tính đi kèm |
| :--- | :--- | :---: | :--- |
| `YOLO_PERSON` | Xanh dương | `#3b82f6` | Dự đoán từ YOLO11n baseline (`conf >= 0.30`). Thuộc tính: `confidence`, `height_px`. |
| `SAHI_PERSON` | Cam | `#f59e0b` | Dự đoán SAHI đã lọc sạch mảnh trùng (`IoA-cleaned`). Thuộc tính: `confidence`, `height_px`. |
| `MISSED_SMALL_PERSON` | Đỏ | `#ef4444` | Người nhỏ (`height < 32 px`) bị YOLO bỏ sót trong task D. Thuộc tính: `height_px`, `source_annotation_id`, `recovery_status`, `review_status`. |
| `DETECTED_PERSON` | Xanh lá | `#22c55e` | GT `person` đã được YOLO baseline bắt đúng (`IoU >= 0.50`). |
| `RECOVERED_SMALL_PERSON` | Xanh dương | `#3b82f6` | GT người nhỏ (`< 32 px`) bị YOLO sót nhưng **đã được SAHI cứu thành công**. |
| `UNRECOVERED_SMALL_PERSON` | Đỏ | `#ef4444` | GT người nhỏ (`< 32 px`) bị cả YOLO và SAHI bỏ sót (`MISSED_BY_BOTH`). |
| `AUXILIARY_FALSE_POSITIVE` | Cam | `#f59e0b` | Dự đoán thừa sau khớp GT (gồm `CROWD_AMBIGUOUS` rơi vào vùng `iscrowd=1` và `UNMATCHED_FP`). |

---

## 3. Thao tác chuẩn trên giao diện CVAT

### 3.1. Bật / tắt từng lớp nhãn (`Labels` tab)
1. Nhìn sang thanh công cụ bên phải màn hình CVAT, chọn tab **`Labels`** (hoặc nhấn phím tắt chuyển tab bên phải).
2. Nhấn vào **biểu tượng con mắt (Eye icon)** bên cạnh từng nhãn (ví dụ tắt `AUXILIARY_FALSE_POSITIVE` hoặc `DETECTED_PERSON`) để cô lập chỉ xem `RECOVERED_SMALL_PERSON` (xanh dương) và `UNRECOVERED_SMALL_PERSON` (đỏ).

### 3.2. Ẩn chữ đè lên hình (`F2` -> `Show object details`)
Khi cảnh đông người, nhãn chữ và thuộc tính (`confidence`, `height_px`) dễ che khuất đối tượng nhỏ:
1. Nhấn **`F2`** để mở bảng **Settings** (Cài đặt hiển thị).
2. Vào mục **Workspace** / **Player**, **BỎ TICK** tùy chọn **`Show object details`** (hoặc `Show projections` / `Text`).
3. Nhấn `F2` lần nữa để đóng bảng. Lúc này chỉ còn khung bounding box sắc nét, nhìn cực kỳ thoáng.

### 3.3. Zoom & Di chuyển (Pan)
- **Cuộn chuột (Mouse Wheel):** Phóng to / thu nhỏ trực tiếp vào vị trí con trỏ để kiểm tra các đối tượng `< 32 px`.
- **Giữ chuột giữa (hoặc `Space` + kéo chuột trái):** Kéo khung hình (Pan) khi đang zoom cận cảnh.
- **Phím `Esc` hoặc Double-click vào vùng trống / nút `Fit`:** Đưa ảnh về toàn khung chuẩn.

### 3.4. Quy trình Review & Báo lỗi (`task_d_fn_review.xml`)
1. Mở task `T048-03-FN-REVIEW` và mở song song tệp **`artifacts/bao_fn_review_checklist.csv`** (`292` dòng, mặc định `human_review_status = PENDING`, `reviewer = Bao`).
2. Với từng frame, kiểm tra các box `MISSED_SMALL_PERSON` theo `annotation_id`:
   - Đối chiếu `recovery_status` (`RECOVERED` vs `UNRECOVERED`) bằng cách zoom vào box.
   - Nếu phát hiện ca GT gán nhầm, box cắt cụt, hoặc SAHI bắt nhầm vào nền/tượng/vật thể không phải người, ghi rõ vào cột `comment` (ví dụ: `"crowd overlap"`, `"occluded > 70%"`, `"false positive on statue"`) và cập nhật `human_review_status` theo đúng biên bản review thực tế (**tuyệt đối không tự ý đánh dấu `ACCEPTED` hàng loạt khi chưa xem ảnh**).
3. Nếu thấy lỗi dữ liệu hệ thống (sai tọa độ, thiếu ảnh, nhãn sai màu), chụp màn hình kèm `image_id` + `annotation_id` báo lại cho nhóm kỹ thuật (A02/A04).

---

## 4. Kịch bản Demo 3 bước khi bảo vệ (`YOLO Baseline -> SAHI Detection -> Final QC`)

Sử dụng bộ `T048-05-DEMO-SHORTLIST` (10 frame đã duyệt `share_allowed=yes`) hoặc bộ ảnh so sánh 3 cột trong **`evidence/cvat_demo/`**:

1. **Bước 1 — `YOLO Baseline` (`T048-01-YOLO-BASELINE`):**
   - Mở frame mẫu (ví dụ `000000266981.jpg` hoặc `000000282037.jpg`).
   - Chỉ ra: YOLO11n bắt rất chắc người ở gần/trung bình (`YOLO_PERSON` xanh dương), nhưng hoàn toàn bỏ trống nhóm người nhỏ `< 32 px` ở phía xa.
2. **Bước 2 — `SAHI Detection` (`T048-02-SAHI-DETECTION`):**
   - Chuyển sang kết quả SAHI đã lọc trùng IoA (`SAHI_PERSON` cam).
   - Giải thích: Cắt lát (slicing) giúp phóng đại mật độ pixel cho người nhỏ; bộ lọc IoA giữ lại các phát hiện mới ở vùng xa mà không nhân bản mảnh vỡ đè lên box lớn của YOLO.
3. **Bước 3 — `Final QC` (`T048-04-FINAL-QC-DEMO` / `T048-05-DEMO-SHORTLIST`):**
   - Mở màn hình tổng hợp (hoặc ảnh 3 cột kèm khung Zoom Inset trong `evidence/cvat_demo/`).
   - Chốt số liệu kiểm toán 1-1:
     - `DETECTED_PERSON` (xanh lá): Giữ nguyên `203` ca YOLO đã bắt đúng.
     - `RECOVERED_SMALL_PERSON` (xanh dương): Cứu được **`119 / 292`** ca người nhỏ bị YOLO bỏ sót.
     - `UNRECOVERED_SMALL_PERSON` (đỏ): Còn **`173`** ca cực nhỏ/bị che khuất sâu chưa cứu được (trình bày trung thực giới hạn).
     - `AUXILIARY_FALSE_POSITIVE` (cam): Tách riêng `293` ca dư (`242` rơi vào vùng `iscrowd=1`, `51` unmatched FP) để đánh giá công bằng trade-off Precision–Recall.

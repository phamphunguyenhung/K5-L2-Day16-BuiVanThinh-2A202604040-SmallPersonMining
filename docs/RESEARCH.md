---
status: ACTIVE_SSOT
ttl: 30d
owner: A01
created: 2026-11-30
expires: 2026-12-30
---

# Báo cáo Nghiên cứu Kỹ thuật (A01) — Nhóm T048 · Day 16 Lab A

> **Đề tài:** Khai thác lỗi bỏ sót người kích thước nhỏ trên COCO 2017 (`Small Person False Negative Mining` với `yolo26n-seg` + SAHI Disagreement)  
> **Mục tiêu tài liệu:** Hệ thống hóa nền tảng khoa học, giấy phép dữ liệu và các nguyên tắc kỹ thuật cốt lõi giúp người mới bắt đầu hiểu rõ *vì sao* phương pháp của nhóm hoạt động, *cách áp dụng* đúng vào Lab A, và *những giới hạn* cần trung thực báo cáo.

---

## Mục lục

1. [Tổng quan tài liệu tham khảo cốt lõi (R01–R04)](#1-tổng-quan-tài-liệu-tham-khảo-cốt-lõi-r01r04)
   - [R01: Bộ dữ liệu COCO (cocodataset.org)](#r01-bộ-dữ-liệu-coco-cocodatasetorg)
   - [R02: Bài báo Microsoft COCO: Common Objects in Context](#r02-bài-báo-microsoft-coco-common-objects-in-context)
   - [R03: Bài báo SAHI: Slicing Aided Hyper Inference and Fine-tuning](#r03-bài-báo-sahi-slicing-aided-hyper-inference-and-fine-tuning)
   - [R04: Mã nguồn triển khai SAHI (GitHub)](#r04-mã-nguồn-triển-khai-sahi-github)
2. [Bài toán Small Object Detection & Lý do `yolo26n-seg` (input 640) bỏ sót người `< 32 px`](#2-bài-toán-small-object-detection--lý-do-yolo26n-seg-input-640-bỏ-sót-người--32-px)
3. [Detector Disagreement & Khai thác False Negative (FN Mining)](#3-detector-disagreement--khai-thác-false-negative-fn-mining)
4. [Phòng chống rò rỉ dữ liệu (Data Leakage Prevention)](#4-phòng-chống-rò-rỉ-dữ-liệu-data-leakage-prevention)
5. [Khử trùng lặp ảnh (Image Deduplication: SHA-256 & pHash)](#5-khử-trùng-lặp-ảnh-image-deduplication-sha-256--phash)
6. [Tương quan Pearson vs Spearman trên tập DEV nhỏ (`N = 40`)](#6-tương-quan-pearson-vs-spearman-trên-tập-dev-nhỏ-n--40)
7. [Định dạng nhãn CVAT: `COCO xywh` vs `CVAT xyxy XML 1.1`](#7-định-dạng-nhãn-cvat-coco-xywh-vs-cvat-xyxy-xml-11)

---

## 1. Tổng quan tài liệu tham khảo cốt lõi (R01–R04)

### R01: Bộ dữ liệu COCO (`cocodataset.org`)

- **Nguồn chính thức:** [https://cocodataset.org/](https://cocodataset.org/)
- **Giấy phép & Pháp lý (cực kỳ quan trọng cho `data_manifest.csv`):**
  - **Phần nhãn (`annotations`):** Phát hành theo giấy phép **Creative Commons Attribution 4.0 (CC BY 4.0)** — cho phép sử dụng, chỉnh sửa, chia sẻ miễn là ghi công đầy đủ.
  - **Phần ảnh gốc (`images`):** Ảnh được thu thập từ **Flickr**, nên **không dùng chung CC BY 4.0** với file nhãn! Mỗi ảnh chịu sự điều chỉnh của **Flickr Terms of Use** và giấy phép riêng của tác giả ảnh (ví dụ: CC BY 2.0, CC BY-NC 2.0, CC BY-SA 2.0...). Thông tin giấy phép từng ảnh nằm trong trường `license` và `flickr_url` của file JSON COCO.
- **Cấu trúc tệp JSON chuẩn của COCO (`instances_val2017.json`):**
  - `info`: Mô tả phiên bản, năm phát hành, URL gốc.
  - `licenses`: Danh sách các mã giấy phép (`id`, `name`, `url`).
  - `images`: Mảng thông tin từng ảnh (`id`, `file_name`, `width`, `height`, `license`, `flickr_url`, `coco_url`).
  - `annotations`: Mảng nhãn đối tượng (`id`, `image_id`, `category_id`, `bbox` dạng `[x, y, width, height]` tính bằng pixel từ góc trên-trái, `area`, `segmentation`, `iscrowd`).
  - `categories`: Ánh xạ ID lớp sang tên lớp.
- **Lớp `person` trong COCO:** Mang `category_id = 1` (`name: "person"`, `supercategory: "person"`). Đây là lớp phổ biến nhất trong COCO nhưng có độ biến thiên cực lớn về kích thước (từ người cận cảnh đến người đứng xa chỉ vài chục pixel), tư thế, mức độ che khuất và có thể mang cờ `iscrowd = 1` (nhóm đông người, được đánh dấu vùng bỏ qua/đám đông khi đánh giá).

#### Trả lời 4 câu hỏi trọng tâm cho R01
1. **Nghiên cứu / tài nguyên giải quyết vấn đề gì?**  
   Cung cấp một bộ dữ liệu quy mô lớn, đa dạng ngữ cảnh đời thực cùng quy chuẩn định dạng JSON và quy tắc kiểm tra bản quyền minh bạch cho bài toán phát hiện đối tượng, phân vùng thực thể (instance segmentation) và ước lượng tư thế.
2. **Kỹ thuật / cơ chế hoạt động thế nào?**  
   Lưu tách biệt hình ảnh (trỏ về ID/URL Flickr kèm mã `license`) và tệp nhãn JSON chuẩn hóa theo cấu trúc quan hệ (`image_id` ↔ `annotations`), sử dụng tọa độ pixel tuyệt đối `[x, y, w, h]` và cờ `iscrowd` để phân biệt cá thể đơn lẻ với đám đông.
3. **Nhóm T048 áp dụng phần nào?**  
   - Dùng tập **COCO 2017 `val`** làm nguồn dữ liệu gốc để tạo tập `DEV` và kho ứng viên `POOL`.
   - Lọc theo `category_id = 1` (`person`) để kiểm chứng sau khi chốt danh sách.
   - Ghi chép đầy đủ `source_item_id` (COCO `image_id`), URL gốc và `license_ref` từng ảnh vào `data_manifest.csv` nhằm kiểm soát `rights_status` và `share_allowed`.
4. **Có giới hạn gì?**  
   - **Rủi ro pháp lý nếu chia sẻ bừa bãi:** Không thể gộp toàn bộ ảnh COCO rồi mặc định là `CC BY 4.0`; một số ảnh Flickr có giấy phép `NC` (phi thương mại) hoặc `ND` (không sửa đổi), nên cần kiểm tra từng ảnh trước khi đưa hình minh họa vào báo cáo công khai.
   - **Domain Gap:** COCO là ảnh đời thực đa ngữ cảnh (ảnh du lịch, đường phố, thể thao...), không phản ánh 100% góc camera gắn cố định trên ô tô hoặc camera giám sát chuyên dụng.
   - **Nhiễu nhãn đám đông:** Các vùng `iscrowd = 1` gộp nhiều người nhỏ thành một khung lớn, cần loại trừ hoặc xử lý riêng khi đếm số ca người nhỏ bị bỏ sót.

---

### R02: Bài báo *Microsoft COCO: Common Objects in Context*

- **Nguồn chính thức:** Lin et al. (ECCV 2014) — [https://arxiv.org/abs/1405.0312](https://arxiv.org/abs/1405.0312)
- **Vì sao COCO trở thành chuẩn mực đánh giá (Benchmark Standard)?**  
  Trước COCO, các bộ dữ liệu như PASCAL VOC chủ yếu chứa ảnh "đối tượng ở trung tâm, kích thước lớn" (iconic views). Bài báo Microsoft COCO đưa ra các bức ảnh **"non-iconic"** (vật thể xuất hiện trong bối cảnh phức tạp tự nhiên, nhiều vật thể nhỏ, bị che khuất, đứng cạnh nhiều lớp khác). Đồng thời, COCO đặt ra bộ chỉ số đánh giá chuẩn theo nhiều ngưỡng IoU (`AP@[0.50:0.95]`) và tách riêng hiệu năng theo kích thước đối tượng (`AP_small`, `AP_medium`, `AP_large`).
- **So sánh `AP_small` của COCO vs Định nghĩa người nhỏ trong Lab A:**

| Tiêu chí | Chuẩn COCO (`AP_small`) | Quy chuẩn Lab A (Nhóm T048) |
| :--- | :--- | :--- |
| **Thước đo** | **Diện tích** (`area < 32² = 1.024 px²`) | **Chiều cao khung bao** (`height < 32 px`) |
| **Cách tính** | Diện tích mặt nạ segmentation (hoặc `w × h`) | Cạnh `h` của bounding box ground-truth |
| **Ý nghĩa trực giác** | Đo tổng số pixel chiếm chỗ của vật thể | Đo trực tiếp tầm vóc theo chiều đứng của người |
| **Điểm khác biệt** | Một người đứng thẳng `16 × 60 px` có `area = 960 < 1.024` (thuộc `small` theo COCO), nhưng `h = 60 ≥ 32 px` (không quá thấp). Ngược lại, một người ngồi/cúi `35 × 30 px` có `area = 1.050 > 1.024` nhưng `h = 30 < 32 px`. | Trong Lab A, ngưỡng `h < 32 px` giúp xác định nhanh, nhất quán và trực quan bằng mắt thường khi kiểm trên ảnh và trong CVAT. |

#### Trả lời 4 câu hỏi trọng tâm cho R02
1. **Nghiên cứu giải quyết vấn đề gì?**  
   Giải quyết sự thiếu hụt bộ chuẩn đánh giá chân thực cho nhận diện vật thể trong bối cảnh đời thực phức tạp, nơi các đối tượng thường có kích thước nhỏ, bị che khuất một phần và không nằm ở giữa khung hình.
2. **Kỹ thuật hoạt động thế nào?**  
   Xây dựng quy trình thu thập ảnh non-iconic trên Flickr, gán nhãn đa tầng (phân loại → đánh dấu điểm → vẽ polygon phân vùng chính xác), và chuẩn hóa bộ metric đánh giá phân tầng theo kích thước (`small`, `medium`, `large`) qua `pycocotools`.
3. **Nhóm T048 áp dụng phần nào?**  
   - Kế thừa tư duy **đánh giá phân tầng theo kích thước (size-sliced evaluation)** thay vì chỉ nhìn điểm `AP` hay `Recall` trung bình toàn tập (vì chỉ số trung bình che khuất tỷ lệ bỏ sót cực cao ở nhóm người nhỏ).
   - Dùng `pycocotools` để đọc và đối chiếu nhãn gốc khi nghiệm thu sau khi chốt danh sách, đồng thời áp dụng quy chuẩn định nghĩa mục tiêu rõ ràng (`height < 32 px`) trong `submission.json`.
4. **Có giới hạn gì?**  
   - Ngưỡng `area < 32²` và `height < 32 px` đều mang tính quy ước theo pixel tuyệt đối, **chưa chuẩn hóa theo độ phân giải ảnh gốc**: một box cao `30 px` trên ảnh `400×300` chiếm tới `10%` chiều cao ảnh (khá dễ thấy), nhưng trên ảnh `1920×1080` chỉ chiếm `2.7%` (rất khó thấy).
   - Nhãn COCO vẫn có tỷ lệ nhỏ sai sót hoặc thiếu gán nhãn ở các người cực nhỏ ở hậu cảnh xa.

---

### R03: Bài báo *SAHI: Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*

- **Nguồn chính thức:** Akyon, Altinuc, & Temizel (ICIP 2022) — [https://arxiv.org/abs/2202.06934](https://arxiv.org/abs/2202.06934)

#### Trả lời 4 câu hỏi trọng tâm cho R03
1. **Nghiên cứu giải quyết vấn đề gì?**  
   Giải quyết hiện tượng **suy giảm nghiêm trọng độ chính xác khi phát hiện vật thể nhỏ** (small object detection) của các mô hình detector hiện đại. Khi đưa một ảnh độ phân giải cao vào mạng CNN/YOLO, ảnh bị thu nhỏ (resize) xuống kích thước cố định (ví dụ `640×640`), khiến các đối tượng nhỏ mất gần hết đặc trưng hình học trước khi qua các tầng trích xuất đặc trưng.
2. **Kỹ thuật hoạt động thế nào?**  
   SAHI đề xuất hai cơ chế bổ trợ mà **không cần thay đổi kiến trúc mạng**:
   - **Slicing Aided Inference (SAI — suy luận hỗ trợ cắt lát):** Cắt ảnh gốc thành nhiều ô con (slices/patches) kích thước `M × N` có **phần chồng lấn (overlap)** (thường 20%–25%) để tránh cắt đứt vật thể nằm ở rìa lát cắt. Mô hình chạy suy luận trên từng ô con (lúc này người nhỏ chiếm tỷ lệ pixel lớn hơn rất nhiều so với khung input 640), có thể kết hợp thêm lượt suy luận toàn ảnh (Full-Image Inference). Sau đó, tọa độ dự đoán từ mọi ô được quy đổi về hệ tọa độ ảnh gốc và gộp lại bằng **NMS** (Non-Maximum Suppression) hoặc **NMM** (Non-Maximum Merging).
   - **Slicing Aided Fine-tuning (SF):** Cắt lát tương tự trong lúc huấn luyện để mô hình quen với tỷ lệ phóng đại của đối tượng nhỏ.
3. **Nhóm T048 áp dụng phần nào?**  
   Nhóm T048 **chỉ áp dụng nhánh Slicing Aided Inference (SAI)** ngay trên mô hình `yolo26n-seg` có sẵn (không huấn luyện lại / không fine-tune). Cụ thể: chạy `yolo26n-seg` ở hai chế độ trên cùng một ảnh trong `POOL`:
   - **Chế độ chuẩn (Base):** Toàn ảnh ở `imgsz = 640`.
   - **Chế độ SAHI (Sliced):** Cắt lát ảnh và suy luận bằng chính `yolo26n-seg` rồi gộp kết quả.  
   Sự **bất đồng (disagreement)** giữa chế độ SAHI và chế độ chuẩn chính là tín hiệu để tìm ra các ca người nhỏ mà `yolo26n-seg` thông thường đã bỏ sót.
4. **Có giới hạn gì?**  
   - **Tốn thời gian suy luận:** Nếu một ảnh được cắt thành 4–9 lát có chồng lấn, thời gian chạy tăng gấp 4–9 lần so với chạy 1 lần toàn ảnh.
   - **Dễ phát sinh nhận nhầm (False Positive) và vỡ khung:** Khi phóng to một lát cắt nền (ví dụ cột đèn, ma-nơ-canh, bóng người), mô hình có thể nhận nhầm thành người; hoặc vật thể lớn bị cắt qua nhiều lát có thể bị tách thành nhiều box nhỏ nếu ngưỡng gộp NMS/NMM chọn chưa khéo.
   - **Không tạo ra chi tiết nếu ảnh gốc quá mờ/quá nhỏ:** Nếu ảnh gốc vốn có độ phân giải thấp (ví dụ `320×240`) hoặc người cao `< 8 px` mờ nhòe, việc cắt lát không thể tự "vẽ thêm" thông tin điểm ảnh.

---

### R04: Mã nguồn triển khai SAHI (`github.com/Small-Object-Detection/SAHI`)

- **Nguồn chính thức:** [https://github.com/Small-Object-Detection/SAHI](https://github.com/Small-Object-Detection/SAHI)

#### Trả lời 4 câu hỏi trọng tâm cho R04
1. **Nghiên cứu / thư viện giải quyết vấn đề gì?**  
   Cung cấp gói thư viện Python mã nguồn mở (`sahi`), chuẩn hóa quy trình cắt lát ảnh, gọi suy luận trên nhiều framework detector phổ biến (Ultralytics YOLO, MMDetection, Detectron2, TorchVision, HuggingFace) và gộp kết quả đầu ra theo chuẩn COCO mà người dùng không phải tự viết lại toàn bộ toán học tọa độ và gộp box từ đầu.
2. **Kỹ thuật hoạt động thế nào?**  
   - Giao diện chuẩn hóa qua `AutoDetectionModel.from_pretrained(...)` để bọc mô hình detector.
   - Hàm lõi `get_sliced_prediction(...)` thực hiện 4 bước tự động:
     1. `slice_image`: Tính lưới tọa độ các lát cắt dựa trên `slice_height`, `slice_width`, `overlap_height_ratio`, `overlap_width_ratio`.
     2. Chạy detector trên từng lát cắt (kèm tùy chọn `perform_standard_pred=True` cho toàn ảnh).
     3. Quy đổi tọa độ `bbox` và `mask` từ hệ tọa độ lát cắt về hệ tọa độ ảnh gốc.
     4. Gọi `postprocess` (`NMM` hoặc `NMS` dựa trên `IOS` — Intersection over Smaller area, hoặc `IoU`) để loại bỏ dự đoán trùng lặp ở vùng chồng lấn.
3. **Nhóm T048 áp dụng phần nào?**  
   Nhóm tham khảo trực tiếp kiến trúc pipeline của repo `SAHI` (cách chia lưới có overlap, quy đổi tọa độ, và thuật toán lọc/gộp NMS/NMM theo IoU/IOS) để xây dựng bộ chấm điểm bất đồng (disagreement scoring) trên `yolo26n-seg`, đồng thời chuẩn hóa các tham số cắt lát (`slice_size`, `overlap_ratio`, `postprocess_match_threshold`) trên tập `DEV` trước khi khóa cấu hình.
4. **Có giới hạn gì?**  
   - **Tương thích phiên bản & chi phí phụ thuộc:** Khi dùng các mô hình Ultralytics đời mới (như `yolo26n-seg`), wrapper bên ngoài có thể cần cấu hình/cập nhật đúng version hoặc tự triển khai vòng lặp slicing nhẹ trên `ultralytics` để kiểm soát chính xác `mask`/`bbox` và tốc độ.
   - **Nhạy cảm với tham số cắt lát:** Nếu `slice_width/height` quá nhỏ, mất ngữ cảnh toàn thân của người; nếu quá lớn, mất tác dụng phóng đại người nhỏ. Tham số này phải được cố định trên `DEV`, không được chỉnh mò trên `POOL`.

---

## 2. Bài toán Small Object Detection & Lý do `yolo26n-seg` (input 640) bỏ sót người `< 32 px`

Tại sao một mô hình hiện đại như `yolo26n-seg` (nhận diện tốt người bình thường) lại thường xuyên bỏ sót người có chiều cao `< 32 px` khi chạy ở `imgsz = 640`? Có **3 nguyên nhân kỹ thuật trực tiếp**:

1. **Mất thông tin do thu nhỏ ảnh (Downscaling / Letterbox Resize):**  
   Mạng `yolo26n-seg` ép ảnh đầu vào về khung `640 × 640` (giữ tỷ lệ khung hình bằng letterbox padding).
   - Ví dụ: Một ảnh COCO có kích thước `1280 × 720` khi đưa vào `640 × 640` sẽ bị thu nhỏ với hệ số $s = 640 / 1280 = 0.5$.
   - Một người đứng xa cao `28 px` trong ảnh gốc sẽ bị thu lại chỉ còn **$28 \times 0.5 = 14\text{ px}$** trên tensor đầu vào! Nhiều chi tiết nhận dạng con người (đầu, vai, tay chân) bị trộn lẫn vào nhiễu nền do nội suy điểm ảnh.
2. **Giới hạn độ phân giải lưới đặc trưng (Feature Map Stride):**  
   Các nhánh phát hiện của kiến trúc YOLO thường trích xuất đặc trưng ở các mức stride $8$ (`P3`, lưới $80 \times 80$), $16$ (`P4`, lưới $40 \times 40$) và $32$ (`P5`, lưới $20 \times 20$).
   - Một người sau khi resize chỉ còn cao `14 px` và rộng `6 px` sẽ chiếm **chưa tới 2 ô lưới theo chiều dọc và chưa tới 1 ô lưới theo chiều ngang** ngay cả ở tầng có độ phân giải cao nhất (`P3`, mỗi ô ứng với $8 \times 8\text{ px}$).
   - Qua nhiều lớp tích chập (convolution) và gộp (pooling/strided conv), tín hiệu của người nhỏ bị lấn át bởi bối cảnh xung quanh (context dominance), dẫn đến điểm tin cậy (`confidence`) rớt xuống dưới ngưỡng lọc (ví dụ `< 0.25` hoặc `< 0.30`).
3. **Dung lượng kiến trúc dòng Nano (`n`):**  
   Phiên bản `yolo26n-seg` tối ưu cho tốc độ thời gian thực với số kênh (channels) và độ sâu ít hơn các bản lớn (`s/m/l`), đồng thời phải chia sẻ sức chứa cho nhánh phân vùng (`-seg`). Do đó, mô hình ưu tiên giữ các đối tượng vừa/lớn và dễ bỏ sót các mẫu nhỏ biên yếu.

> **Hệ quả trực tiếp cho Lab A:** Khi cắt lát ảnh gốc (theo nguyên lý SAHI) thành các vùng nhỏ hơn gần với `640 px`, hệ số thu nhỏ $s \approx 1.0$ (không bị bóp nhỏ hoặc thậm chí được phóng đại nhẹ). Người cao `28 px` vẫn giữ nguyên `28 px` (chiếm `3.5` ô lưới `P3` thay vì `1.75` ô), giúp `yolo26n-seg` đột ngột "nhìn thấy" người mà trước đó nó bỏ qua.

---

## 3. Detector Disagreement & Khai thác False Negative (FN Mining)

### Bối cảnh bài toán
Trong quy trình thu thập dữ liệu thực tế, kho ảnh ứng viên (`POOL`) **chưa có nhãn ground-truth** (nếu đã có nhãn thì không cần đi tìm lỗi nữa). Vì vậy, bài toán đặt ra là:

> *Làm sao chọn ra `K` ảnh có xác suất chứa người nhỏ bị bỏ sót cao nhất từ `POOL` **mà tuyệt đối không được đọc nhãn ground-truth**?*

### Cơ chế Detector Disagreement (Bất đồng giữa hai lượt suy luận)
Thay vì dựa vào nhãn thật, ta dùng chính **sự mâu thuẫn giữa hai góc nhìn của mô hình** để làm tín hiệu xếp hạng (scoring signal):

1. **Lượt 1 — Baseline Detector ($D_{\text{base}}$):** Chạy `yolo26n-seg` chuẩn toàn ảnh (`imgsz = 640`). Đây là mô hình mà nhóm đang muốn tìm điểm yếu (các ca nó bỏ sót).
2. **Lượt 2 — High-Res / SAHI Detector ($D_{\text{sahi}}$):** Chạy `yolo26n-seg` với kỹ thuật cắt lát SAHI trên cùng bức ảnh.
3. **So khớp tìm phần bất đồng (Unmatched Detections):**
   - Với mỗi dự đoán lớp `person` do $D_{\text{sahi}}$ tìm thấy (ưu tiên các box có kích thước nhỏ sau khi quy đổi về ảnh gốc), kiểm tra xem nó có trùng khớp (IoU $\ge \tau_{\text{match}}$, ví dụ `0.30` hoặc `0.50`) với bất kỳ dự đoán `person` nào của $D_{\text{base}}$ hay không.
   - Nếu **KHÔNG** khớp với $D_{\text{base}}$: Đây chính là một **ứng viên False Negative (Candidate FN)** — tức là người thực sự có mặt trong ảnh (được $D_{\text{sahi}}$ phát hiện ở độ phân giải cao) nhưng đã bị $D_{\text{base}}$ bỏ sót ở góc nhìn 640!
4. **Tính điểm xếp hạng cho mỗi ảnh:** Ảnh có nhiều ứng viên FN nhỏ hoặc điểm tin cậy bất đồng cao từ $D_{\text{sahi}}$ sẽ được xếp hạng ưu tiên cao trong danh sách top-`K`.

### Lưu ý phản biện (Hạn chế cần biết)
- **SAHI cũng có thể sinh False Positive:** Một box bất đồng chưa chắc 100% là người thật bị bỏ sót; có thể $D_{\text{sahi}}$ nhận nhầm tượng, hình trên biển quảng cáo hoặc vật thể giống người. Do đó bước xác minh sau khi chốt top-`K` (bằng `private_gt` và kiểm tra trực quan trên CVAT) là bắt buộc.
- **Nếu cả hai cùng bỏ sót:** Trường hợp người quá nhỏ hoặc bị che khuất nặng đến mức cả $D_{\text{base}}$ lẫn $D_{\text{sahi}}$ đều không thấy thì tín hiệu bất đồng bằng 0 (điểm mù chung của cùng họ kiến trúc).

---

## 4. Phòng chống rò rỉ dữ liệu (Data Leakage Prevention)

Rò rỉ dữ liệu (Data Leakage) trong Lab A xảy ra khi thông tin từ nhãn kiểm tra hoặc tập đánh giá lọt vào quá trình thiết kế, chọn ngưỡng hay xếp hạng ứng viên — khiến kết quả báo cáo "đẹp ảo" và **vi phạm điều kiện nghiệm thu bắt buộc của Day 16**.

Nhóm T048 áp dụng **3 hàng rào chống rò rỉ**:

1. **Tách biệt tuyệt đối `DEV` và `POOL` (Cross-Split Isolation):**
   - **`DEV` (tập phát triển, ví dụ `N = 40` ảnh):** Được phép mở nhãn gốc để phân tích lỗi, tính tương quan Spearman giữa điểm bất đồng và số ca FN thật, thử nghiệm các giá trị kích thước lát cắt, overlap và ngưỡng confidence.
   - **`POOL` (kho ứng viên):** Hoàn toàn độc lập với `DEV`. Không một ảnh nào trong `DEV` được phép xuất hiện trong `POOL`, kể cả ảnh trùng hoặc gần trùng (được kiểm tra bằng SHA-256 và pHash).
2. **Tách biệt `public_pool` và `private_gt` (Mô phỏng kho chưa gán nhãn):**
   - Trong môi trường lab dùng COCO 2017 (vốn có sẵn file JSON nhãn), nhóm **tách riêng tệp ảnh (`public_pool`)** khỏi **tệp nhãn đối chứng (`private_gt`)**.
   - Toàn bộ script khai thác và chấm điểm xếp hạng của `proposed` lẫn `baseline` **chỉ được phép đọc pixel từ `public_pool`**, tuyệt đối không import, không lọc kích thước box từ `private_gt`.
3. **Đóng băng giao thức trước khi mở nhãn (Protocol Freeze):**
   - Toàn bộ tham số (`seed` của `baseline`, cấu hình SAHI của `proposed`, `K`, định nghĩa `target_failure`, ngưỡng `IoU` và `conf`) phải được chốt cứng trong `submission.json` **trước khi** chạy đánh giá cuối trên `POOL`.
   - Chỉ sau khi đã xuất xong danh sách xếp hạng `1..K` của cả hai phương pháp mới được phép mở `private_gt` một lần để gán cột `verified = true/false` trong `evidence/selected.csv`. Nghiêm cấm chỉnh sửa lại thuật toán sau khi đã nhìn thấy nhãn `private_gt`.

---

## 5. Khử trùng lặp ảnh (Image Deduplication: SHA-256 & pHash)

Nếu kho dữ liệu có các ảnh trùng lặp hoặc gần trùng (chụp cùng một cảnh ở hai góc lệch nhẹ, ảnh resize lại, hoặc sao chép tệp), việc đo lường và chia tập sẽ bị sai lệch nghiêm trọng:
- Nếu `DEV` và `POOL` có ảnh gần giống nhau → **rò rỉ dữ liệu gián tiếp**.
- Nếu top-`K` chọn toàn ảnh na ná nhau → **lãng phí ngân sách gán nhãn**, đánh giá độ phủ sai lệch.

Nhóm kết hợp 2 tầng hash bổ trợ lẫn nhau:

| Phương pháp | Bản chất kỹ thuật | Phát hiện được gì? | Giới hạn |
| :--- | :--- | :--- | :--- |
| **SHA-256** (Cryptographic Hash) | Băm toàn bộ chuỗi byte của tệp nhị phân thành chuỗi 256-bit cố định. | **Trùng chính xác 100%** (cùng tệp, dù đổi tên file). | Chỉ cần thay đổi 1 pixel, lưu lại JPEG ở chất lượng khác hoặc đổi kích thước → SHA-256 thay đổi hoàn toàn. |
| **pHash** (Perceptual Hash) | Thu nhỏ ảnh về xám (thường `32×32`), biến đổi **DCT** (Discrete Cosine Transform) lấy vùng tần số thấp (`8×8`), so sánh với trung vị để tạo chuỗi 64-bit. | **Ảnh gần trùng** (resize, nén lại JPEG, chỉnh sáng nhẹ, lệch khung nhỏ) thông qua **khoảng cách Hamming** (số bit khác nhau, thường ngưỡng $\le 5\text{–}8$). | Không hiểu ngữ nghĩa sâu (hai ảnh khác người nhưng bố cục nền tương tự đôi khi có pHash gần nhau → cần kiểm tra lại bằng mắt các cặp có khoảng cách nhỏ). |

**Quy trình áp dụng:** Kiểm tra `SHA-256` trước để loại bản sao tệp tuyệt đối (và dùng `checksum` làm dấu vết toàn vẹn trong `data_manifest.csv`), sau đó tính `pHash` để loại các cặp ảnh gần trùng trong `POOL` và kiểm tra chéo không để trùng cảnh giữa `DEV` và `POOL`.

---

## 6. Tương quan Pearson vs Spearman trên tập DEV nhỏ (`N = 40`)

Khi kiểm chứng giả thuyết trên tập `DEV` (`N = 40` ảnh), nhóm cần đo xem: *"Điểm bất đồng (disagreement score) của thuật toán có thực sự tương quan với số lượng người nhỏ bị bỏ sót (ground-truth FN count) trong ảnh hay không?"*

Có hai chỉ số phổ biến là **Pearson ($r$)** và **Spearman ($\rho$)**, nhưng với bài toán này, **Spearman vượt trội hơn rõ rệt**:

| Khía cạnh so sánh | Tương quan Pearson ($r$) | Tương quan Spearman ($\rho$) |
| :--- | :--- | :--- |
| **Cách đo** | Đo mối quan hệ **tuyến tính** trực tiếp trên giá trị thô $(X, Y)$. | Chuyển $(X, Y)$ sang **thứ hạng (rank)** rồi mới tính Pearson — đo mối quan hệ **đơn điệu (monotonic)**. |
| **Yêu cầu phân phối** | Nhạy cảm với phân phối lệch (skewed) và các giá trị ngoại lai (outliers). | Phi tham số (non-parametric), **không đòi hỏi phân phối chuẩn**, rất bền vững trước outliers. |
| **Phù hợp với biến đếm rời rạc (`0, 1, 2...`)** | Kém: Nhiều ảnh có `0` FN, một ảnh quảng trường có `12` FN sẽ kéo lệch đường hồi quy tuyến tính. | Tốt: Chỉ cần ảnh có nhiều FN thật được xếp thứ hạng cao hơn ảnh có `0` FN. |
| **Phù hợp với mục tiêu Top-`K` Mining (`N = 40`)** | Không sát mục tiêu: Ta không cần `score = 0.8` phải có đúng gấp đôi số FN của `score = 0.4`. | **Đúng bản chất bài toán xếp hạng:** Top-`K` chỉ quan tâm *thứ tự xếp hạng* ảnh nào nên chọn trước! |

> **Kết luận thực nghiệm:** Với `N = 40` ảnh trên `DEV` (cỡ mẫu nhỏ, biến mục tiêu là số nguyên rời rạc chứa nhiều số `0` và quan hệ với điểm số detector thường phi tuyến), dùng **Spearman $\rho$** (kèm `p-value`) giúp phản ánh trung thực khả năng **xếp hạng đúng ảnh chứa lỗi** của phương pháp đề xuất.

---

## 7. Định dạng nhãn CVAT: `COCO xywh` vs `CVAT xyxy XML 1.1`

Trong quy trình của nhóm T048, dữ liệu đi qua hai môi trường: **Code Python/COCO** (để đánh giá tự động) và **CVAT** (để thành viên kiểm tra trực quan FN, đối chiếu ca đúng/sai và xuất ảnh minh họa). Hai định dạng sử dụng quy ước tọa độ khác nhau nên rất dễ gây lệch box nếu không nắm rõ:

| Thuộc tính | Định dạng `COCO JSON` (`xywh`) | Định dạng `CVAT for images 1.1` (`xyxy` XML) |
| :--- | :--- | :--- |
| **Cấu trúc tệp** | JSON (`images`, `annotations`, `categories`) | XML (`<meta>`, `<image>`, `<box>`) |
| **Quy ước tọa độ** | `[x_min, y_min, width, height]` — góc trên-trái + chiều rộng, chiều cao. | `xtl, ytl, xbr, ybr` — góc trên-trái `(x_min, y_min)` và góc dưới-phải `(x_max, y_max)`. |
| **Ví dụ cùng 1 box** | `[100, 50, 20, 30]` *(rộng 20, cao 30)* | `xtl="100" ytl="50" xbr="120" ybr="80"` |
| **Thông tin bổ sung** | `area`, `iscrowd`, `category_id` | Thuộc tính `occluded`, `z_order`, và các `<attribute>` tùy biến (ví dụ `small_person`, `fn_verified`). |

### Công thức chuyển đổi & Kiểm tra 4 lớp khi đưa vào CVAT
- **Từ `COCO xywh` $\rightarrow$ `CVAT xyxy`:**
  $$x_{\text{tl}} = x, \quad y_{\text{tl}} = y, \quad x_{\text{br}} = x + w, \quad y_{\text{br}} = y + h$$
- **Từ `CVAT xyxy` $\rightarrow$ `COCO xywh`:**
  $$x = x_{\text{tl}}, \quad y = y_{\text{tl}}, \quad w = x_{\text{br}} - x_{\text{tl}}, \quad h = y_{\text{br}} - y_{\text{tl}}$$
- **Lưu ý tránh lỗi (theo Day 16 Phần 05):**
  1. **Kiểm tra biên ảnh:** Cắt (clip) tọa độ trong khoảng `[0, width]` và `[0, height]`, đảm bảo `w > 0` và `h > 0` trước khi tính chiều cao `< 32 px`.
  2. **Giữ nguyên ngữ nghĩa nhãn:** Không biến vùng `iscrowd = 1` thành nền (background) hay xóa thầm lặng.
  3. **Kiểm tra bằng mắt (Round-trip Visual Check):** Sau khi nạp nhãn dự đoán/GT lên CVAT (`XML 1.1` hoặc `COCO 1.0`), luôn bật lớp hiển thị kiểm tra ngẫu nhiên một số ảnh để chắc chắn khung bao ôm đúng thân người, không bị lệch trục hay hoán đổi `width/height`.

---

## Tóm tắt liên kết với hành động của Nhóm T048

- **Bùi Văn Thịnh (Data & Manifest):** Áp dụng quy tắc **R01** (kiểm tra `license` Flickr từng ảnh), **Mục 4** (tách `DEV` vs `POOL`, tách `public_pool` vs `private_gt`), **Mục 5** (`SHA-256` & `pHash`), và **Mục 6** (`Spearman` trên `DEV` `N=40`).
- **Phạm Phú Nguyễn Hưng (Protocol & Method):** Áp dụng **R02–R04** & **Mục 2–3** để chốt công thức `yolo26n-seg` (`imgsz=640`) vs SAHI Disagreement, đóng băng `submission.json` trước khi mở `private_gt`.
- **Bảo (CVAT & Visual Verification):** Áp dụng **Mục 7** để nạp nhãn vào CVAT đúng hệ tọa độ (`xyxy` XML 1.1 / `COCO xywh`), kiểm tra trực quan tối thiểu 3 ca đúng/sai và phân tích lỗi cho báo cáo cuối.

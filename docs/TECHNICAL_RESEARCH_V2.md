---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# NGHIÊN CỨU KỸ THUẬT PROTOCOL V2 (TECHNICAL RESEARCH V2) — TEAM T048 · DAY 16 LAB A

> **Mục tiêu tài liệu:** Tổng hợp có kiểm chứng **6 nguồn tài liệu kỹ thuật cốt lõi** phục vụ thiết kế **Protocol V2** (nhánh `research/protocol-v2`), phân biệt rạch ròi giữa **công trình đã qua bình duyệt (peer-reviewed)** và **bản thảo tiền ấn phẩm (preprint)**, đồng thời chỉ rõ phần nào nhóm T048 có thể tự kiểm chứng thực nghiệm trên tập **DEV (40 ảnh)** và phần nào **tuyệt đối không được mặc định chuyển giao tự động sang COCO**.

---

## Nguyên tắc Thẩm định Nguồn & Chống Ngộ nhận Chuyển giao (Domain Transfer Warning)

> [!WARNING]
> **Cảnh báo về tính chuyển giao sang COCO `val2017`:**
> Phần lớn các công trình cải tiến SAHI (như ASAHI, SCAHI) được thiết kế và chứng minh trên **ảnh vệ tinh / UAV độ phân giải rất cao** (VisDrone, xView, DOTA — ảnh rộng `1.000–4.000+ px`, đối tượng dày đặc hàng trăm mục tiêu). Trong khi đó, ảnh **COCO `val2017`** thường có cạnh dài chỉ khoảng **`~640 px`** (tối đa `640×480` hoặc tương đương).
> - Khi cạnh ảnh gốc chỉ `~640 px`, các giả định về "tỷ lệ phóng đại khổng lồ nhờ cắt lát" hay "tiết kiệm thời gian nhờ bỏ qua hàng chục ô nền trống" **có thể không còn đúng** (thậm chí gating tĩnh có thể chạy **chậm hơn** Full SAHI như chính bài ROI-Gated SAHI đã ghi nhận trên COCO128!).
> - Vì vậy, **mọi kết quả ngoại suy từ các bài báo bên ngoài chỉ được xem là giả thuyết**, bắt buộc phải kiểm chứng lại bằng số liệu thực nghiệm trên **40 ảnh DEV** của nhóm T048.

---

## Bảng Tổng hợp Trạng thái Công bố (Peer-Reviewed vs Preprint)

| STT | Tài liệu | Tác giả & Năm | Nơi công bố | Trạng thái công bố | Mức độ tin cậy tham chiếu |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | *Microsoft COCO: Common Objects in Context* | Lin et al. (2014) | ECCV 2014 | **Peer-reviewed** (Hội nghị hạng A) | Chuẩn mực nền tảng |
| **2** | *Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection* | Akyon et al. (2022) | IEEE ICIP 2022 | **Peer-reviewed** (Hội nghị IEEE) | Chuẩn mực phương pháp cắt lát |
| **3** | *Adaptive Slicing-Aided Hyper Inference for Small Object Detection in High-Resolution Remote Sensing Images* | Zhang et al. (2023) *(cùng bản preprint 2026 arXiv:2604.19233)* | *Remote Sensing* (MDPI), 15(5), 1249 | **Peer-reviewed** (Tạp chí Q1/Q2 MDPI; *lưu ý tách riêng bản arXiv 2604.19233 là preprint*) | Cao (nhưng thuộc miền ảnh viễn thám) |
| **4** | *ROI-Gated SAHI: Content-Adaptive Slicing-Based Inference for Efficient Object Detection* | Riyadh et al. (08/2026) | arXiv (`2608.23923`) | **Preprint** (Chưa qua bình duyệt) | Tham khảo ý tưởng gating & cảnh báo thất bại trên COCO128 |
| **5** | *When Does Sliced Inference Pay Off? Resolution, Tiling and Dense Fusion for Small Object Detection* | Becker et al. (11/2026) | arXiv (`2611.12657`) | **Preprint** (Chưa qua bình duyệt) | Tham khảo phân tích bản chất resolution vs tiling |
| **6** | *The Road to Safety: A Review of Uncertainty and Applications to Autonomous Driving Perception* | Araújo et al. (07/2024) | *Entropy* (MDPI), 26(8), 634 | **Peer-reviewed** (Tạp chí MDPI) | Chuẩn mực tổng quan bất định & active learning cho AD |

---

## Chi tiết 6 Nguồn Tài liệu Kỹ thuật

---

### Nguồn 1: *Microsoft COCO: Common Objects in Context* (COCO Dataset & Detection Evaluation)

- **Publication status:** **Peer-reviewed** — Công bố tại *European Conference on Computer Vision (ECCV) 2014* (LNCS 8693, tr. 740–755).
- **Link nguồn:**
  - arXiv: [https://arxiv.org/abs/1405.0312](https://arxiv.org/abs/1405.0312)
  - Cổng bộ dữ liệu & quy chuẩn đánh giá: [https://cocodataset.org/](https://cocodataset.org/)
- **Research question (Câu hỏi nghiên cứu):** Làm thế nào để xây dựng một bộ dữ liệu và hệ thống thước đo đánh giá (benchmark) phản ánh đúng khả năng nhận diện đối tượng trong ngữ cảnh đời thực tự nhiên (*non-iconic scenes*), nơi vật thể nhỏ, bị che khuất một phần và cùng xuất hiện với nhiều ngữ cảnh phức tạp thay vì chỉ nằm chính giữa khung hình?
- **Proposed technique (Kỹ thuật đề xuất):**
  - Thu thập ảnh từ Flickr theo hướng ngữ cảnh tự nhiên (*non-iconic*), gán nhãn đa giai đoạn (phát hiện lớp, gắn điểm cá thể, vẽ polygon phân vùng thực thể và cờ `iscrowd` cho đám đông).
  - Đưa ra chuẩn đánh giá `AP@[0.50:0.95]` và **đánh giá phân tầng theo diện tích đối tượng**: `AP_small` ($\text{area} < 32^2 = 1.024\text{ px}^2$), `AP_medium` ($32^2 \le \text{area} < 96^2$), `AP_large` ($\text{area} \ge 96^2$).
- **Experimental evidence (Bằng chứng thực nghiệm):** Bài báo chứng minh các detector hàng đầu năm 2014 (như DPM, R-CNN) tụt giảm mạnh hiệu năng trên COCO so với PASCAL VOC do mật độ đối tượng nhỏ và non-iconic cao; riêng nhóm kích thước nhỏ luôn có `AP_small` thấp hơn rất nhiều so với nhóm trung bình và lớn.
- **Dataset (Bộ dữ liệu):** Bộ ảnh **MS COCO** (gồm hàng trăm nghìn ảnh đời thực thuộc 80 lớp đối tượng phát hiện, 91 lớp ngữ cảnh; nhóm T048 dùng nhánh **COCO 2017 `val2017`**).
- **Limitation (Giới hạn):**
  - Ngưỡng `area < 32²` tính theo **pixel tuyệt đối**, chưa chuẩn hóa theo độ phân giải gốc của từng ảnh.
  - Định nghĩa `small` theo diện tích khác với chiều cao `< 32 px` (một người đứng gầy `16×60 px` có `area = 960 < 1.024` nhưng chiều cao `60 px`).
  - Nhãn người siêu nhỏ ở hậu cảnh vẫn có xác suất thiếu gán nhãn hoặc gộp thành `iscrowd = 1`; ảnh Flickr mang nhiều loại giấy phép khác nhau (không phải toàn bộ đều là CC BY 4.0).
- **Phần nhóm T048 có thể kiểm chứng:**
  - Trực tiếp kiểm chứng tỷ lệ bỏ sót theo lát kích thước `0 < height < 32 px` và `iscrowd == 0` trên **40 ảnh DEV** bằng `pycocotools` và quy tắc khớp 1-1 (`IoU >= 0.50`).
  - Kiểm chứng tương quan giữa kích thước `median_person_height_px` và số lượng lỗi FN nhỏ trên DEV (`n = 20`, Spearman $\rho = -0.7563$, $p = 1.14 \times 10^{-4}$).

---

### Nguồn 2: *Slicing Aided Hyper Inference and Fine-Tuning for Small Object Detection* (SAHI)

- **Publication status:** **Peer-reviewed** — Công bố tại *IEEE International Conference on Image Processing (ICIP) 2022*.
- **Link nguồn:**
  - IEEE DOI: [https://doi.org/10.1109/ICIP46576.2022.9897990](https://doi.org/10.1109/ICIP46576.2022.9897990)
  - arXiv: [https://arxiv.org/abs/2202.06934](https://arxiv.org/abs/2202.06934)
  - Mã nguồn chính thức: [https://github.com/obss/sahi](https://github.com/obss/sahi)
- **Research question (Câu hỏi nghiên cứu):** Làm sao nâng cao đáng kể khả năng phát hiện đối tượng nhỏ cho các mô hình detector có sẵn (như YOLO, Faster R-CNN, FCOS) **mà không phải thiết kế lại kiến trúc mạng** và không bị mất chi tiết khi ép toàn bộ ảnh lớn về kích thước đầu vào cố định?
- **Proposed technique (Kỹ thuật đề xuất):**
  - **Slicing Aided Inference (SAI):** Chia ảnh đầu vào thành các lát cắt chồng lấn (*overlapping patches*), chạy suy luận trên từng lát cắt (có thể kèm lượt suy luận toàn ảnh), sau đó quy đổi tọa độ về ảnh gốc và gộp hộp bằng **NMS / NMM** (dựa trên IoU hoặc IoS).
  - **Slicing Aided Fine-tuning (SF):** Cắt lát ảnh trong lúc tinh chỉnh huấn luyện để cân bằng phân bố kích thước vật thể nhỏ.
- **Experimental evidence (Bằng chứng thực nghiệm):** Khi kết hợp SAI + SF trên các mô hình FCOS, VFNet, TOOD, tác giả ghi nhận mức tăng **`+5.7%` đến `+6.8%` `AP`**, và riêng chỉ số đối tượng nhỏ tăng mạnh (ví dụ `+5.1%` đến `+6.8%` trên bộ dữ liệu thử nghiệm VisDrone/xView tùy cấu hình mô hình).
- **Dataset (Bộ dữ liệu):** **VisDrone2019-Det** (ảnh flycam/UAV) và **xView** (ảnh vệ tinh độ phân giải cao).
- **Limitation (Giới hạn):**
  - **Tăng chi phí suy luận tuyến tính theo số lát cắt:** Nếu cắt thành 4–9 lát chồng lấn, latency tăng 4–9 lần.
  - **Nhạy cảm với kích thước lát cắt & dễ sinh FP:** Phóng to vùng nền dễ làm mô hình nhận nhầm chi tiết nền thành vật thể; vật thể lớn nằm vắt qua ranh giới lát cắt có nguy cơ bị tách vỡ khung nếu NMM/NMS không khéo.
  - *Cảnh báo chuyển giao:* Trên VisDrone/xView (ảnh rất lớn), hiệu quả cắt lát rất rõ; sang COCO (`~640 px`), tỷ lệ phóng đại giảm mạnh nên không thể mặc định mức tăng `AP` tương đương.
- **Phần nhóm T048 có thể kiểm chứng:**
  - Nhóm T048 kiểm chứng trực tiếp **nhánh SAI (không fine-tune)** làm **tín hiệu khai thác bất đồng (disagreement mining)** trên `yolo26n-seg.pt` trên **40 ảnh DEV**:
    - So sánh `SAHI-320` (`F1 = 0.7273`, `Precision = 0.80`, Spearman $\rho = +0.7284$) với `SAHI-480` (`F1 = 0.8000`, `Precision = 1.00`, Spearman $\rho = +0.8260$).
    - Đo chính xác latency thực tế, số tile/ảnh và ngưỡng đánh đổi `aux_conf` trên DEV (không tự suy diễn từ VisDrone).

---

### Nguồn 3: *Adaptive Slicing-Aided Hyper Inference for Small Object Detection in High-Resolution Remote Sensing Images* (ASAHI)

- **Publication status:** **Peer-reviewed** — Bài báo tạp chí bình duyệt trên *Remote Sensing* (MDPI), Tập 15, Số 5, Bài 1249 (tháng 02/2023).
  - *(Ghi chú phân biệt: Tồn tại thêm một bản tiền ấn phẩm trùng hướng tên là "Adaptive Slicing-Assisted Hyper Inference..." của Moretti et al. trên arXiv:2604.19233 — tháng 04/2026 — đây là **preprint**, không gộp nhầm với bài báo MDPI 2023 đã bình duyệt).*
- **Link nguồn:**
  - Peer-reviewed (MDPI *Remote Sensing*, Zhang et al., 2023): [https://doi.org/10.3390/rs15051249](https://doi.org/10.3390/rs15051249)
  - Preprint tham khảo thêm (Moretti et al., 2026): [https://arxiv.org/abs/2604.19233](https://arxiv.org/abs/2604.19233)
- **Research question (Câu hỏi nghiên cứu):** Việc cắt lát kích thước cố định của SAHI chuẩn gây **dư thừa tính toán nghiêm trọng** và không tối ưu khi độ phân giải ảnh đầu vào biến thiên mạnh; làm thế nào điều chỉnh số lượng/kích thước lát cắt một cách thích ứng theo độ phân giải và gộp khung nhanh hơn trong cảnh đông đúc?
- **Proposed technique (Kỹ thuật đề xuất):**
  - **Adaptive Resolution-Aware Slicing:** Tự động tính kích thước/số lượng lát cắt (ví dụ phân nhánh 6 hoặc 12 lát tùy ngưỡng độ phân giải ảnh) thay vì cắt cứng một kích thước cố định.
  - **Cluster-DIoU-NMS (CDN):** Thay NMS truyền thống bằng biến thể kết hợp gom cụm và khoảng cách tâm (DIoU) để giữ các vật thể nhỏ đứng sát nhau và tăng tốc hậu xử lý.
  - Kết hợp Slicing-Assisted Fine-tuning (SAF) trong nhánh huấn luyện.
- **Experimental evidence (Bằng chứng thực nghiệm):** Trên VisDrone2019 và xView, phương pháp ASAHI báo cáo tăng **`+0.9%` đến `+1.7%` mAP** tổng thể (tăng `+4.0%` $\text{mAP}_{50\_s}$ trên VisDrone và `+2.4%` $\text{mAP}_{50\_s}$ trên xView, đạt ~`56.8%` $\text{mAP}_{50}$ trên VisDrone2019-DET-val và `22.7%` trên xView-test) đồng thời **giảm `20%–25%` thời gian suy luận** so với SAHI chuẩn.
- **Dataset (Bộ dữ liệu):** **VisDrone2019** (UAV) và **xView** (vệ tinh).
- **Limitation (Giới hạn):**
  - Thiết kế tối ưu cho ảnh viễn thám/UAV siêu phân giải (nhiều nghìn pixel), nơi việc giảm từ 12 xuống 6 lát mới tạo tiết kiệm `20%–25%`.
  - *Cảnh báo chuyển giao:* Trên ảnh COCO (`~640 px`), số lát cắt của SAHI-480 vốn đã ít (thường ~4 lát), nên cơ chế điều chỉnh theo ngưỡng độ phân giải cao gần như **không tự động chuyển hóa** thành mức giảm `20–25%` latency trên COCO; phần SAF cũng nằm ngoài phạm vi không retrain của Lab A.
- **Phần nhóm T048 có thể kiểm chứng:**
  - Kiểm chứng trên **40 ảnh DEV** xem hàm chọn kích thước lát cắt thích ứng theo kích thước ảnh gốc (hoặc bỏ qua slicing nếu ảnh vốn nhỏ hơn ngưỡng) và hậu xử lý gộp khung (`NMS` vs `NMM` vs `DIoU-aware`) có giảm được số tile trung bình/ảnh mà vẫn giữ `Image-level Recall >= 4/6` và `FN Box Yield >= 16/18` hay không.

---

### Nguồn 4: *ROI-Gated SAHI: Content-Adaptive Slicing-Based Inference for Efficient Object Detection*

- **Publication status:** **Preprint** (chưa qua bình duyệt) — Đăng trên arXiv tháng 08/2026.
- **Link nguồn:**
  - arXiv: [https://arxiv.org/abs/2608.23923](https://arxiv.org/abs/2608.23923)
- **Research question (Câu hỏi nghiên cứu):** Có thể loại bỏ chi phí cắt lát lãng phí trên các vùng nền trống bằng cách dùng một bộ đề xuất vùng quan tâm (ROI proposer) nhẹ để **chỉ cắt lát những vùng ảnh chứa tiền cảnh tiềm năng** hay không, và khi nào chiến lược gating này thực sự hiệu quả?
- **Proposed technique (Kỹ thuật đề xuất):**
  - Sử dụng bộ đề xuất ROI nhẹ (từ lượt suy luận toàn ảnh / mật độ tiền cảnh) để xác định các vùng cần tinh chỉnh, chỉ áp dụng SAHI lên các lát chứa ROI.
  - Bổ sung cơ chế định tuyến thích ứng theo mật độ cảnh (**content-adaptive routing policy**, ngưỡng $\tau = 0.4$) và fallback về Full SAHI khi cảnh quá dày đặc (tránh chi phí overhead vượt quá lợi ích).
- **Experimental evidence (Bằng chứng thực nghiệm):**
  - **Trên COCO128 (toàn tập 128 ảnh):** **Static ROI-Gating bị CHẬM HƠN Full SAHI (`0.88×` tốc độ)** và **giảm độ chính xác** (`mAP@0.5 = 0.6602` so với `0.7569` của Full SAHI)! Khi bật **Adaptive Routing ($\tau = 0.4$)**, tốc độ trung bình chỉ đạt **`1.02×`** so với Full SAHI.
  - **Trên nghiên cứu tình huống 3 ảnh thưa-đến-dày (Sparse-to-Dense 3-image case study):** Tốc độ đạt từ **`0.96×` đến `6.90×`**, trung bình **`3.41×`** ở ảnh rất thưa nền trống lớn.
- **Dataset (Bộ dữ liệu):** **COCO128** (128 ảnh hỗn hợp giống COCO) và tập minh họa 3 ảnh *Sparse-to-Dense*.
- **Limitation (Giới hạn):**
  - **Chưa qua bình duyệt (Preprint)** và tập minh họa tăng tốc `3.41×` chỉ gồm **3 ảnh**.
  - **Bằng chứng phản tác dụng trên COCO:** Chính tác giả chứng minh trên COCO128, nếu gating tĩnh mà đề xuất vùng sai hoặc chi phí điều phối lớn, **hệ thống vừa chậm hơn (`0.88×`) vừa tụt mAP (`-9.67 pp`)**.
  - **Rủi ro nghịch lý với bài toán FN Mining:** Nếu dùng chính lượt YOLO toàn ảnh (`imgsz=640`) để làm ROI gate thì nơi mô hình đã **bỏ sót hoàn toàn người nhỏ** lại dễ bị xem là "vùng nền trống" và **bị cổng ROI bỏ qua**, làm mất đúng mục tiêu tìm lỗi FN!
- **Phần nhóm T048 có thể kiểm chứng:**
  - Trên **40 ảnh DEV**, nhóm T048 có thể kiểm chứng thực nghiệm:
    1. Nếu dùng một cổng lọc rẻ (cascade gating — ví dụ chỉ chạy SAHI khi tầng toàn ảnh có người/mật độ hoặc tín hiệu confidence cận ngưỡng `[0.15, 0.30)`), bao nhiêu trong số `40` ảnh DEV được bỏ qua slicing, latency thay đổi thế nào (so với `0.88×` / `1.02×`), và liệu có làm rơi 4 ảnh dương tính (`44590`, `74646`, `252716`, `374545`) hay không.

---

### Nguồn 5: *When Does Sliced Inference Pay Off? Resolution, Tiling and Dense Fusion for Small Object Detection* (SCAHI)

- **Publication status:** **Preprint** (chưa qua bình duyệt) — Đăng trên arXiv tháng 11/2026 (Becker, Bayer, Münch, & Hübner).
- **Link nguồn:**
  - arXiv: [https://arxiv.org/abs/2611.12657](https://arxiv.org/abs/2611.12657)
- **Research question (Câu hỏi nghiên cứu):** Lợi ích của suy luận cắt lát (như SAHI) đến từ bản thân việc **cắt lát + gộp hộp** hay thực chất đến từ việc **tăng độ phân giải hiệu dụng** so với baseline bị thu nhỏ quá mức? Và việc gộp hộp hậu xử lý (box fusion như NMS/NMM) có làm mất thông tin bổ sung giữa các lát cắt không?
- **Proposed technique (Kỹ thuật đề xuất):**
  - Thực nghiệm đối chứng có kiểm soát theo biến **độ phân giải (`resolution`)** như một trục tường minh, so sánh trực tiếp **single-pass độ phân giải cao** với **tiling + box fusion** ở cùng ngân sách tính toán.
  - Đề xuất **SCAHI (Slicing with Coverage-Aware Hyper Inference)**: thay vì giải mã hộp riêng lẻ rồi gộp bằng NMS/NMM, SCAHI thực hiện **trộn đặc trưng/đầu ra dày đặc (dense fusion) trong không gian tỷ lệ** với trọng số phủ cạnh (raised-cosine taper ở biên tile) trước khi trích xuất đỉnh trên lưới mịn.
- **Experimental evidence (Bằng chứng thực nghiệm):**
  - **Hiệu ứng độ phân giải (Resolution Effect):** Trên tập VisDrone (nơi một lần chạy đơn ở độ phân giải cao khả thi), **single-pass độ phân giải cao vượt trội tiling + box fusion truyền thống**; và với cùng ngân sách tính toán, **tăng độ phân giải đầu vào đem lại lợi ích lớn hơn tăng kích thước mô hình**.
  - **Ưu thế của Dense Fusion (SCAHI):** Trên cùng tập lát cắt ở VisDrone và DOTA, SCAHI vượt trội box fusion trên mọi thế hệ YOLO được thử nghiệm (và trên DOTA — nơi ảnh vượt xa độ phân giải train đơn pass — tiling + SCAHI vượt mọi cấu hình single-pass).
- **Dataset (Bộ dữ liệu):** **VisDrone** (UAV) và **DOTA** (ảnh hàng không/vệ tinh kích thước rất lớn).
- **Limitation (Giới hạn):**
  - **Chưa qua bình duyệt (Preprint)**; thử nghiệm trên VisDrone và DOTA (ảnh rất lớn, đối tượng dày đặc), không thử nghiệm trên bài toán *unlabeled FN mining* trên COCO.
  - SCAHI can thiệp vào đầu ra dense tensor trước decode/NMS — phức tạp hơn khi tích hợp với wrapper đóng hộp của từng phiên bản YOLO/Ultralytics và đòi hỏi cân nhắc tương thích mô hình `yolo26n-seg.pt`.
  - *Cảnh báo chuyển giao:* Trên COCO (`~640 px`), chính nhận định "hiệu ứng độ phân giải" gợi ý một câu hỏi thực nghiệm rất sắc bén cho Protocol V2: **chạy `yolo26n-seg` 1-pass ở `imgsz=960` hoặc `imgsz=1280` có rẻ hơn và bắt được nhiều lỗi FN nhỏ hơn `SAHI-480` hay không?** (Không được đoán trước khi đo trên DEV!).
- **Phần nhóm T048 có thể kiểm chứng:**
  - Trực tiếp lập **đấu trường thực nghiệm (DEV Tournament)** trên **40 ảnh DEV** để so sánh đối đầu trên cùng `yolo26n-seg.pt`:
    - `Baseline 1-pass (imgsz=640)` vs `High-Res 1-pass (ví dụ imgsz=960 / 1280)` vs `SAHI-480` vs `Cascade / Hybrid` về cả **4 trục**: Image-level F1/Recall, Object-level FN Box Recovery (`18` boxes), Spearman $\rho$, và **Latency + VRAM thực đo**.

---

### Nguồn 6: *The Road to Safety: A Review of Uncertainty and Applications to Autonomous Driving Perception*

- **Publication status:** **Peer-reviewed** — Bài báo tổng quan (Review) trên tạp chí *Entropy* (MDPI), Tập 26, Số 8, Bài 634 (ngày 26/07/2024).
- **Link nguồn:**
  - MDPI / DOI: [https://doi.org/10.3390/e26080634](https://doi.org/10.3390/e26080634)
  - Open Access MDPI: [https://www.mdpi.com/1099-4300/26/8/634](https://www.mdpi.com/1099-4300/26/8/634)
  - PubMed Central: [https://pmc.ncbi.nlm.nih.gov/articles/PMC11353542/](https://pmc.ncbi.nlm.nih.gov/articles/PMC11353542/)
- **Research question (Câu hỏi nghiên cứu):** Các mạng học sâu trong nhận thức xe tự lái thường **tự tin thái quá (overconfident)** ngay cả khi dự đoán sai; làm thế nào định lượng độ bất định (Uncertainty Quantification — UQ), hiệu chỉnh độ tin cậy (calibration), phát hiện ngoài phân phối (OOD) và học chủ động (Active Learning) để tăng độ tin cậy dữ liệu và hệ thống trong môi trường lái xe tự hành?
- **Proposed technique (Kỹ thuật đề xuất):**
  - Tổng hợp hệ thống hóa hai bản chất bất định: **Aleatoric uncertainty** (nhiễu nội tại của dữ liệu/cảm biến — ví dụ người quá nhỏ/mờ pixel) và **Epistemic uncertainty** (sự thiếu hiểu biết của mô hình do thiếu dữ liệu huấn luyện).
  - Phân tích các họ kỹ thuật UQ & Active Learning: MC-Dropout, Deep Ensembles, Evidential Deep Learning, hiệu chỉnh nhiệt độ (calibration), phát hiện OOD, và dùng bất định/bất đồng để **chọn lọc mẫu giàu thông tin nhất (query strategy)** nhằm tối ưu chi phí gán nhãn.
- **Experimental evidence (Bằng chứng thực nghiệm):** Là bài tổng quan (survey), không đề xuất một thuật toán thực nghiệm đơn lẻ mới; tác giả tổng hợp kết quả từ hàng trăm nghiên cứu về nhận thức xe tự lái (object detection, semantic segmentation, tracking), chỉ ra rằng **bất đồng giữa nhiều góc nhìn/mô hình (ensemble/view disagreement)** và **tín hiệu bất định được hiệu chỉnh** giúp giảm chi phí gán nhãn trong Active Learning và phát hiện tình huống hiếm (long-tail).
- **Dataset (Bộ dữ liệu):** Tổng hợp các benchmark chuẩn trong ngành xe tự lái được nhắc đến xuyên suốt y văn (như **KITTI**, **nuScenes**, **Waymo Open Dataset**, **BDD100K**, **Cityscapes**).
- **Limitation (Giới hạn):**
  - **Không có số liệu thực nghiệm thống nhất trên COCO** hoặc cho bài toán cụ thể `yolo26n-seg < 32 px`.
  - Nhiều phương pháp UQ (như Deep Ensembles hoặc MC-Dropout chạy nhiều lần) đòi hỏi chi phí tính toán gấp $M$ lần — khó đạt thời gian thực nếu không thiết kế cascade hợp lý.
  - Khoảng cách rất lớn giữa các chỉ số Active Learning / UQ trong phòng thí nghiệm với chứng nhận an toàn xe tự lái thực tế (ISO 26262 / SOTIF).
- **Phần nhóm T048 có thể kiểm chứng:**
  - Dùng khung lý thuyết **Aleatoric vs Epistemic & Disagreement-based Active Querying** để giải thích bản chất phương pháp PedMine trong Protocol V2:
    - Tín hiệu bất đồng giữa `yolo26n-seg` toàn ảnh và góc nhìn phóng đại/cắt lát hoạt động như một **xấp xỉ bất định nhạy tỷ lệ (scale-sensitivity disagreement proxy)** với chi phí thấp hơn việc train cả một Deep Ensemble nhiều kiến trúc khác nhau.
    - Nhóm có thể kiểm chứng trên **40 ảnh DEV** xem các tín hiệu phụ trợ cận ngưỡng (như các dự đoán `yolo26n-seg` ở dải tin cậy thấp `0.10 <= conf < 0.30` — biểu hiện vùng mô hình đang "do dự") có giúp dự đoán ảnh chứa FN nhỏ hoặc làm cổng kích hoạt cascade tiết kiệm chi phí hơn không.

---

## 3. Tóm tắt Đóng góp Trực tiếp cho Thiết kế Tournament V2 trên DEV (`N = 40`)

Từ 6 nguồn trên, **Protocol V2** rút ra 4 câu hỏi thực nghiệm cụ thể để kiểm định ngay trên **40 ảnh DEV** (tuyệt đối không chạm V1 POOL):

1. **Resolution vs Slicing (từ Nguồn 2 & 5):** Trên ảnh COCO (`~640 px`), chạy `yolo26n-seg` **1-pass độ phân giải cao** (`imgsz=960` / `1280`) có đạt tỷ lệ tìm FN nhỏ và Spearman $\rho$ tốt hơn hoặc rẻ hơn `SAHI-480` không?
2. **Low-Confidence / Boundary Proxy (từ Nguồn 6):** Dải dự đoán yếu `0.10 <= conf < 0.30` của lượt `imgsz=640` (vốn sẵn có từ lần chạy Baseline, gần như **0 chi phí thêm**) có báo hiệu được ảnh cần kích hoạt cắt lát hay không?
3. **Cost-Controlled Cascade / Gating (từ Nguồn 3 & 4):** Rút bài học thất bại của Static ROI-Gating trên COCO128 (`0.88×` tốc độ), mọi cơ chế gating/cascade của V2 phải **đo thời gian thực tế end-to-end** trên 40 ảnh DEV và chứng minh không làm rơi các ca FN nhỏ vì cổng lọc quá chặt.
4. **Kỷ luật Báo cáo Hai Đơn vị (từ Nguồn 1 & Lịch sử V1):** Mọi ứng viên V2 trên DEV phải báo cáo song song **Image-level (`Precision / Recall / F1` trên `6` ảnh dương tính)** và **Object-level (`FN Box Recovery` trên `18` hộp FN nhỏ)** cùng chi phí latency/VRAM trước khi đóng băng cho bộ dữ liệu mới của Thịnh.

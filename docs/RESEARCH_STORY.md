---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# PedMine — Cost-Efficient False Negative Mining for Small Person Detection

> **Tóm tắt một câu:** **PedMine** là hệ thống khai thác thông minh các bức ảnh chứa **người kích thước nhỏ bị AI bỏ sót (False Negative — FN)** từ kho ảnh chưa có nhãn, giúp đội ngũ gán nhãn (như trên CVAT) tập trung đúng vào những ca lỗi nguy hiểm nhất với **chi phí tính toán và nhân lực kiểm duyệt tối ưu**.

---

## 1. Tại sao lỗi FN khó phát hiện hơn FP trong AI pre-labeling?

Trong quy trình **AI pre-labeling** (dùng mô hình AI dự đoán sẵn khung bao để con người kiểm tra và sửa lại), hai loại lỗi đối xử với người kiểm duyệt hoàn toàn khác nhau:

- **Lỗi Dương tính giả (False Positive — FP):** AI vẽ ra một khung bao ở chỗ **không có người** (ví dụ nhận nhầm cột đèn, ma-nơ-canh, bóng người). Khi mở ảnh lên, khung bao đã hiện sẵn ngay trước mắt: người kiểm duyệt chỉ mất vài giây để nhận ra "cái khung này sai" và bấm xóa.
- **Lỗi Âm tính giả (False Negative — FN):** AI **không vẽ bất kỳ khung bao nào** ở nơi thực sự có người (đặc biệt là người đứng xa, nhỏ dưới `32 px`). Trong giao diện kiểm duyệt, **vùng đó hoàn toàn trống trơn**. Nếu người kiểm duyệt chỉ nhìn lướt theo các khung có sẵn hoặc tin tưởng vào điểm tin cậy của mô hình, lỗi FN sẽ **trượt qua quy trình kiểm tra mà không để lại dấu vết**. Muốn phát hiện FN, con người phải tự quét mắt toàn bộ từng góc nền ảnh có độ phân giải lớn — cực kỳ tốn sức và dễ bỏ sót.

---

## 2. Tại sao không kiểm tra ngẫu nhiên toàn bộ ảnh?

Khi kho dữ liệu thực tế có hàng nghìn đến hàng trăm nghìn khung hình chưa gán nhãn, hai phương án "ngây thơ" đều thất bại về mặt chi phí:

1. **Kiểm tra toàn bộ 100% ảnh:** Chi phí nhân lực tăng tuyến tính theo quy mô kho ảnh, làm mất hoàn toàn ý nghĩa tiết kiệm công sức của AI pre-labeling.
2. **Lấy mẫu ngẫu nhiên (Random Sampling):** Lỗi bỏ sót người nhỏ là **sự kiện thưa (sparse failure)**. Ví dụ trong thực nghiệm Protocol V1 của nhóm T048 trên 160 ảnh COCO `val2017`, chọn ngẫu nhiên `30` ảnh chỉ thu được **4/30 ảnh (`13.33%`)** thực sự chứa người nhỏ bị bỏ sót — nghĩa là **86.67% công sức kiểm duyệt bị lãng phí** vào những ảnh không mang lại thông tin sửa lỗi mục tiêu.

Do đó, ta cần một cơ chế **chọn lọc có trọng tâm**: cùng một ngân sách kiểm tra `K` ảnh, làm sao tăng tối đa tỷ lệ ảnh thực sự chứa lỗi bỏ sót (`yield`).

---

## 3. Tại sao người nhỏ (`< 32 px`) là một lát dữ liệu (data slice) quan trọng?

Nếu chỉ nhìn chỉ số trung bình toàn cục (như `mAP` hay `Recall` chung trên mọi kích thước), mô hình trông có vẻ hoạt động tốt vì người đứng gần (`>= 64 px`) chiếm đa số điểm tin cậy cao và rất dễ nhận diện. Tuy nhiên, nếu cắt dữ liệu theo **lát kích thước (data slice)** `0 < height < 32 px`:

- **Tỷ lệ bỏ sót cực cao:** Trên tập DEV (`N=40`) của nhóm, mô hình `yolo26n-seg.pt` (`imgsz=640`, `conf >= 0.30`) bỏ sót tới **18 / 23 người nhỏ (`78.26%`)** — nghĩa là cứ 10 người nhỏ thì mô hình bỏ sót gần 8 người.
- **Ý nghĩa thời gian phản ứng sớm:** Trong bài toán nhận thức đường phố và xe tự lái, "người nhỏ" thường chính là **người đi bộ ở khoảng cách xa** (đang chuẩn bị băng qua đường hoặc đi sát lề đường), hoặc trẻ em ở xa. Nhận diện sớm từ lúc đối tượng còn nhỏ (`< 32 px`) tạo ra **biên an toàn thời gian** trước khi đối tượng tiến gần vào vùng nguy hiểm.
- **Bị che khuất bởi chỉ số trung bình:** Đánh giá theo lát dữ liệu (`slice-based evaluation`) giúp không bị "ảo giác an toàn" từ điểm trung bình cao.

---

## 4. Tại sao dùng Data Mining để xếp hạng ưu tiên khi chưa có GT?

Ở môi trường triển khai thật, kho ảnh mới thu thập (**POOL**) **chưa hề có nhãn thật (Ground Truth — GT)**. Nếu đã có GT thì ta đã biết ngay AI sai ở đâu và không cần đi tìm lỗi nữa.

Bài toán của **PedMine** là **xếp hạng ưu tiên không cần GT (unsupervised / label-free failure mining)**:
- Dùng một **tín hiệu bất đồng (disagreement signal)** giữa mô hình mục tiêu ở cấu hình chuẩn (`yolo26n-seg` toàn ảnh `imgsz=640`) và một góc nhìn có độ nhạy cao hơn với chi tiết nhỏ (ví dụ suy luận cắt lát kiểu **SAHI**, phóng đại cục bộ các vùng ảnh để mô hình soi lại).
- Khi góc nhìn cắt lát phát hiện ra một ứng viên `person` ở vùng mà mô hình chuẩn toàn ảnh không thấy, sự bất đồng đó trở thành **bằng chứng gián tiếp** cho thấy bức ảnh nhiều khả năng đang ẩn chứa lỗi FN.
- Kết hợp thêm tín hiệu phụ trợ không cần GT (như mật độ người phát hiện được `yolo_person_count`) để **xếp hạng (rank)** toàn bộ kho ảnh từ cao xuống thấp, rồi chỉ gửi Top-`K` ảnh đứng đầu đi kiểm duyệt.

> Trong Protocol V1, chỉ với cách xếp hạng không cần GT này, tỷ lệ tìm trúng ảnh lỗi tăng từ **13.33% (Baseline)** lên **43.33% (Proposed)** (+30.00 điểm phần trăm, gấp **3.25×**).

---

## 5. Tại sao cần kiểm soát chi phí tính toán (latency / VRAM / cascade)?

Chạy cắt lát SAHI trên **mọi bức ảnh** của một kho dữ liệu lớn rất tốn kém:
- **Bùng nổ số lần suy luận:** Nếu mỗi ảnh bị chia thành 4–9 lát cắt chồng lấn, thời gian chạy (latency) và số phép tính FLOPs tăng gấp 4–9 lần so với chạy 1 lần toàn ảnh.
- **Trần bộ nhớ VRAM & thông lượng batch:** Trên phần cứng thực tế (GPU tầm trung hoặc edge workstation), chạy batch lớn cho hàng loạt tile dễ đụng trần VRAM hoặc làm nghẽn pipeline tiền xử lý dữ liệu.
- **Lãng phí ở các ảnh dễ / ảnh nền trống:** Nhiều bức ảnh hoàn toàn không có người hoặc chỉ có người lớn rất rõ ràng — việc băm nhỏ mọi ảnh để chạy SAHI mù quáng là không cần thiết.

Đây là lý do **Protocol V2** hướng tới thiết kế **cost-efficient (tiết kiệm chi phí)**: dùng **cascade / gating / adaptive slicing** (ví dụ chỉ kích hoạt cắt lát khi tín hiệu tầng rẻ báo nghi ngờ, hoặc chọn cấu hình tile tối ưu tỷ lệ lợi ích/chi phí) để giữ phần lớn khả năng thu hồi người nhỏ bị bỏ sót trong khi giảm mạnh latency và VRAM trên toàn kho ảnh.

---

## 6. Tại sao cần CVAT để kiểm chứng bằng mắt?

Các phép đo tự động (như `sahi_score` hay thậm chí đối chiếu IoU với nhãn tự động/có sẵn) vẫn tồn tại những điểm mù mà **chỉ mắt người trên công cụ gán nhãn như CVAT mới phân xử được**:

1. **Phân biệt FN thật vs FP của chính bộ khai thác:** Bộ cắt lát (ví dụ dùng `aux_conf = 0.25`) đôi khi tự sinh ra dương tính giả (nhận nhầm áp phích, tượng, cột biển báo thành người — như ca lỗi `image_id=225670` đã ghi nhận trong V1). Nếu không kiểm chứng trên CVAT, ta có thể đưa nhãn rác vào dữ liệu huấn luyện lại.
2. **Kiểm tra chất lượng nhãn gốc & ranh giới `iscrowd`:** Nhãn COCO hoặc nhãn pre-label vẫn có thể bị thiếu người ở hậu cảnh xa hoặc gộp đám đông không nhất quán.
3. **Đảm bảo tính nhất quán tọa độ (`COCO xywh` ↔ `CVAT xyxy XML 1.1`):** Hiển thị chồng lớp `YOLO_PRED`, `SAHI_CANDIDATE` và `MISSED_SMALL_PERSON` trực tiếp lên ảnh trên CVAT giúp kiểm tra chắc chắn khung bao không bị lệch trục, sai tỷ lệ hay sai quy ước chiều cao `< 32 px` trước khi đưa vào vòng đời dữ liệu chính thức.

---

## 7. Lab ứng dụng ở đâu trong quy trình ADAS / xe tự lái annotation (và Tuyên bố Giới hạn)

### 7.1. Vị trí trong quy trình dữ liệu ADAS / Xe tự lái (Data Engine Loop)
Trong một hệ thống vòng lặp dữ liệu (Data Engine / Active Failure Mining) cho nhận thức xe tự lái:

```
[Kho video/ảnh đường phố thô chưa gán nhãn]
        │
        ▼
(1) AI Pre-labeling chuẩn (Model hiện hành chạy 1-pass nhanh)
        │
        ▼
(2) PedMine Failure Mining & Xếp hạng ưu tiên  ◄── VỊ TRÍ CỦA LAB A
    (Tín hiệu bất đồng chi phí thấp / Cascade → chọn Top-K ảnh nghi có FN người nhỏ)
        │
        ▼
(3) Kiểm chứng & Sửa nhãn trên CVAT (Human-in-the-loop)
    (Gắn/sửa khung người nhỏ bị sót, loại bỏ FP của miner)
        │
        ▼
(4) Kho dữ liệu sửa lỗi → Huấn luyện lại (Retrain / Fine-tune) & Kiểm định an toàn
```

**PedMine** nằm ở **Bước (2) — Cổng lọc ưu tiên (Triage / Prioritized Mining Gate)** ngay giữa AI pre-labeling và đội ngũ kiểm duyệt CVAT, giúp tối ưu hiệu suất đồng tiền gán nhãn cho các ca người đi bộ nhỏ ở xa.

### 7.2. Tuyên bố Giới hạn Trung thực (Explicit Scope & Limitations)
Nhóm T048 khẳng định rõ ranh giới khoa học của bài lab để tránh suy diễn quá mức:

1. **COCO `val2017` là benchmark chứng minh ý tưởng (Proof-of-Concept — PoC), KHÔNG phải dữ liệu ADAS thực địa:** Ảnh COCO là ảnh Flickr đa ngữ cảnh (du lịch, thể thao, đời sống), khác biệt đáng kể về góc camera, phân bố khoảng cách, thời tiết, chuyển động mờ và dải tương phản so với camera gắn cố định trên xe tự lái (như BDD100K, nuScenes, Waymo, KITTI).
2. **Chưa chứng minh cải thiện mô hình sau khi huấn luyện lại (Retrain Gain):** Lab A dừng ở bước chứng minh khả năng **tìm đúng ảnh chứa lỗi FN (`mining yield`)** và chuẩn bị gói kiểm chứng CVAT; nhóm **chưa** thực hiện vòng retrain `yolo26n-seg` bằng dữ liệu đã sửa nhãn để đo mức tăng `AP_small` sau retrain.
3. **Không khẳng định đảm bảo an toàn xe tự lái:** Việc tăng tỷ lệ tìm ảnh lỗi từ `13.33%` lên `43.33%` trên một mẫu nhỏ (`N=160` ở V1, `N=40` DEV ở V2) **không chứng minh** mô hình đạt chuẩn an toàn giao thông hay đủ điều kiện triển khai trên phương tiện thật. An toàn hệ thống đòi hỏi kiểm định theo chuẩn công nghiệp (ODD, kịch bản biên, cảm biến đa nguồn, xác nhận ngoài phân phối).

---
status: ACTIVE_SSOT
ttl: permanent
owner: A09
created: 2026-11-30
expires: never
---

# GIẢI THÍCH DỄ HIỂU CHO NGƯỜI MỚI & 5 TRỤ CỘT BẢO VỆ — PROTOCOL V2 (`PedMine`)

> **Dành cho cả 3 thành viên (Thịnh · Hưng · Bảo):** Không cần nhớ công thức phức tạp, chỉ cần hiểu đúng **5 câu chuyện cốt lõi** dưới đây là bất kỳ ai trong nhóm cũng có thể giải thích trôi chảy trước hội đồng.

---

## Trụ cột 1: Nỗi đau dữ liệu Âm tính giả (FN) — "Cái gì không vẽ ra thì mắt người rất dễ bỏ qua"

Khi dùng AI gắn nhãn sẵn (**AI pre-labeling**) trên công cụ như CVAT, có 2 loại lỗi hoàn toàn trái ngược nhau:
- **AI vẽ nhầm (Dương tính giả — FP):** Ví dụ AI vẽ khung lên một cái cột đèn rồi bảo "đây là người". Khi Bảo mở ảnh lên, khung hình đã hiện lù lù trước mặt → **mất 2 giây là nhìn ra sai và bấm xóa**.
- **AI bỏ sót (Âm tính giả — FN):** Ví dụ ở tít đằng xa có một người đi bộ nhỏ xíu (`cao dưới 32 pixel`), nhưng AI không nhìn thấy nên **không vẽ khung nào cả**. Trên màn hình CVAT, chỗ đó trống trơn. Nếu người kiểm duyệt chỉ nhìn vào các khung có sẵn, ca người đi bộ đó sẽ **lọt lưới hoàn toàn**.

**Thực tế nghiêm trọng thế nào?**
Khi nhóm chạy thử mô hình mục tiêu `yolo26n-seg.pt` trên 40 ảnh DEV:
- Ở người đứng gần (`>= 64 px`): mô hình chỉ bỏ sót `17.50%` (`7/40`).
- Nhưng ở **người nhỏ (`< 32 px`)**: mô hình bỏ sót tới **`18 / 23` người (`78.26%`)** — tức cứ 10 người nhỏ thì AI "mù" gần 8 người! Riêng nhóm siêu nhỏ `< 8 px` (`ultra_tiny`) bị bỏ sót **`100%` (`3/3`)**.

---

## Trụ cột 2: Cách lấy dữ liệu sạch, hợp pháp và tuyệt đối không "gian lận đề thi" (No Data Leakage)

Trong nghiên cứu AI, nếu ta lỡ dùng đáp án của tập kiểm tra (POOL) để chỉnh thuật toán, kết quả đẹp mấy cũng vô nghĩa. Nhóm T048 khóa chặt quy trình 4 lớp để giữ dữ liệu sạch:

1. **Sạch bản quyền (`data_manifest.csv`):** 100% ảnh (`200/200` mẫu V1) được Thịnh kiểm tra giấy phép từng ảnh (`rights_status = allowed`, `share_allowed = yes`).
2. **Không ảnh trùng (`SHA-256` & `pHash`):** Kiểm tra từng byte (`SHA-256`) và độ giống thị giác (`pHash`) để chắc chắn **0 ảnh trùng lặp** giữa tập làm nháp (`DEV`) và tập thi (`POOL`).
3. **Cách ly đáp án & Khóa dấu vân tay (SHA-256 Lock):**
   - Trong V1, 40 ảnh `DEV` được mở nhãn để tìm phương pháp, còn 160 ảnh `POOL` bị tách nhãn thật vào thư mục bí mật `private_gt/` (đưa vào `.gitignore`).
   - Trước khi mở đáp án V1 POOL, nhóm đóng băng danh sách Top-30 và băm mã `SHA-256` tại commit `783aabb`.
4. **Kỷ luật sắt sang V2 (`research/protocol-v2`):**
   - Vì đáp án V1 POOL đã mở ở cuối V1, **Protocol V2 CẤM tuyệt đối dùng lại V1 POOL** để chọn thuật toán hay khoe điểm mới.
   - Mọi thử nghiệm V2 chỉ chạy trên **40 ảnh DEV** (có hàm `assert_dev_only()` trong code tự báo lỗi nếu chạm vào `public_pool` hay `private_gt`).
   - Bộ dữ liệu mới mà **Thịnh** chuẩn bị cho V2 phải vượt qua **9/9 cổng kiểm tra tự động** (`src/protocol/dataset_contract.py`), trong đó có cổng tự động chặn sạch 100% nếu lỡ dính bất kỳ ảnh nào từ V1!

---

## Trụ cột 3: Lý do chọn `yolo26n-seg` làm Mô hình Mục tiêu

Nhiều người hỏi: *"Tại sao biết `yolo26n-seg` hay bỏ sót người nhỏ mà nhóm không đổi sang mô hình to hơn?"*

Câu trả lời rất rõ ràng: **Trong bài toán này, `yolo26n-seg.pt` chính là "đối tượng cần kiểm tra sức khỏe" (Target Detector), không phải thứ để thay thế:**
1. **Mô hình nhẹ chuẩn triển khai thực tế:** `yolo26n-seg.pt` là dòng nano chạy rất nhanh trên GPU tầm trung (trên card Quadro P1000 chỉ mất **`24,0 ms/ảnh`**, tức ~`28,3 ảnh/giây`, tốn vỏn vẹn **`122,9 MB` VRAM**).
2. **Tại sao nó hay sót người `< 32 px`?** Khi đưa ảnh vào mạng ở kích thước chuẩn `imgsz=640`, một người cao `20 px` sau khi qua các lớp nén đặc trưng chỉ còn vỏn vẹn **1–2 ô pixel**, cộng thêm mô hình nano phải chia sẻ sức chứa cho cả nhánh vẽ mặt nạ (`seg-head`), nên điểm tin cậy rớt xuống dưới ngưỡng `0.30` và biến mất.
3. **Nhiệm vụ của PedMine:** Không phải vứt bỏ `yolo26n-seg`, mà là **dùng chính `yolo26n-seg` ở chế độ soi kỹ hơn** (phóng to độ phân giải hoặc cắt lát SAHI) để tự tìm ra những ảnh mà `yolo26n-seg` bản chuẩn đang bỏ sót, rồi gửi cho con người sửa nhãn trên CVAT!

---

## Trụ cột 4: Ưu điểm vượt trội của Protocol V2 so với V1

Nếu V1 giống như bản thử nghiệm đầu tiên chứng minh ý tưởng hoạt động, thì **Protocol V2 (`research/protocol-v2`)** nâng cấp thành một quy trình kỹ thuật chặt chẽ với 4 điểm hơn hẳn:

1. **Có "Cổng Hải Quan Dữ Liệu" tự động (`Data Quality Gate` 9 bước):**
   - Khi chạy thử cổng V2 lên chính tập dữ liệu V1 (`reports/DATASET_ACCEPTANCE_V2.md`), cổng này đã vạch ra ngay điểm yếu của V1 DEV: chỉ có `15%` (`6/40`) ảnh DEV chứa người nhỏ (thấp hơn chuẩn tối thiểu `20%` của V2) và 1 ảnh chiếm tới `39.1%` số người nhỏ (vượt trần `35%`). Nhờ vậy, bộ dữ liệu mới của Thịnh sẽ cân bằng và đáng tin cậy hơn hẳn.
2. **Đo lường lỗi tinh tế theo 6 nấc chiều cao & Kiểm chứng 2 thuật toán ghép khung:**
   - Thay vì gộp chung "người `< 32 px`", V2 chia làm **6 thang đo** (`[0,8)`, `[8,16)`, `[16,24)`, `[24,32)`, `[32,64)`, `[64,∞)`), và luôn ghép 1-1 trên **tất cả** mọi người trước khi lọc người nhỏ — tránh gian lận ghép nhầm khung. V2 kiểm tra song song cả **Greedy** và **Hungarian** (`evidence/charts/matching_cases/`).
3. **Không đánh đổi mù quáng bằng Khung Đa chiều M38 (Chất lượng + GPU + Giờ công người):**
   - V1 chỉ nhìn điểm tìm trúng ảnh lỗi (`Yield@30`), chưa đo tốc độ GPU. V2 đo thực tế trên Quadro P1000 cho thấy: chạy ảnh toàn phần ở `imgsz=1280` chỉ mất **`65,1 ms/ảnh`** (`1` lần chạy, `0` ảnh báo động giả trên DEV, tương quan Spearman **`0.9148`**), trong khi cắt lát siêu nhỏ `SAHI-160` mất tới **`485,4 ms/ảnh`** (gấp `20×` baseline) và sinh nhiều báo động giả.
4. **Kiến trúc Cascade + Exploration Quota (Thông minh & Không điểm mù):**
   - Dùng bước quét rẻ `~25 ms` lọc sơ bộ trước khi gọi bước soi đắt tiền (Cascade), đồng thời giữ lại một phần hạn mức nhỏ (Exploration Quota) để thỉnh thoảng kiểm tra các ảnh tưởng như bình thường, tránh bỏ lọt những ca lỗi "im lặng tuyệt đối".

---

## Trụ cột 5: PoC Cụ thể & Bài toán Mô phỏng 300 Ảnh (`3,75 giờ`)

Để thấy rõ giá trị kinh tế cho một đội gán nhãn thực tế, hãy xét **kịch bản mô phỏng 300 ảnh** với định mức chuẩn trong `configs/protocol_v2.yaml` là **`45 giây` để người kiểm duyệt soi kỹ 1 ảnh** (tìm người nhỏ bị sót ở mọi góc nền):

### So sánh trực tiếp trên bài toán 300 ảnh

| Phương án làm việc | Số ảnh phải soi kỹ | Tổng thời gian nhân lực (`45s/ảnh`) | Tiết kiệm thời gian | Hiệu quả phát hiện lỗi (tham chiếu từ PoC V1 thực nghiệm) |
| :--- | :---: | :---: | :---: | :--- |
| **Cách 1: Duyệt tay toàn bộ 100% kho ảnh** | `300` ảnh | `300 × 45 giây = 13.500 giây` = **`3,75 giờ`** (3 tiếng 45 phút) | `0%` | Tìm được hết nhưng **vắt kiệt sức người duyệt** vì phần lớn ảnh không có lỗi mục tiêu. |
| **Cách 2: Chọn ngẫu nhiên `K = 30` ảnh (`Baseline`)** | `30` ảnh | `30 × 45 giây = 1.350 giây` = **`0,375 giờ`** (`22,5 phút`) | `90%` | Theo V1 POOL (`13,33%`): chỉ trúng **`4 / 30` ảnh lỗi** (`10,67` ảnh lỗi/giờ duyệt; phải xem trung bình **`7,5` ảnh** mới trúng `1` ca). |
| **Cách 3: Dùng PedMine chọn Top-`30` ảnh (`Proposed V1`)** | `30` ảnh | `30 × 45 giây = 1.350 giây` = **`0,375 giờ`** (`22,5 phút`) | `90%` | Theo V1 POOL (`43,33%`): trúng **`13 / 30` ảnh lỗi** (**`34,67` ảnh lỗi/giờ duyệt** — gấp **`3,25×`** Baseline; chỉ cần xem **`2,31` ảnh** là trúng `1` ca, thu được **`54` người nhỏ bị sót** so với `22` của Baseline). |

> **Thông điệp chốt khi bảo vệ (30 giây):**
> *"Nếu đội ngũ phải tự soi 300 ảnh ở mức 45 giây/ảnh, họ mất **3,75 giờ** căng mắt. Với ngân sách chỉ **22,5 phút (`K=30`)**, nếu chọn bừa thì cứ **7,5 ảnh** mới gặp 1 lỗi (`10,67` ca/giờ); nhưng nhờ **PedMine**, cứ **2,31 ảnh** đã bắt trúng 1 ảnh lỗi (`34,67` ca/giờ — hiệu suất gấp **3,25 lần**). Sang **Protocol V2**, nhóm bổ sung Cổng chất lượng dữ liệu 9 bước và thước đo đa chiều M38 (kèm tốc độ GPU thực đo `24–65 ms/ảnh`) để chuẩn bị nghiệm thu trên bộ dữ liệu độc lập mới."*

---

## Bảng Phân vai Nhớ nhanh cho 3 Thành viên khi Hỏi đáp

| Thành viên | Phụ trách chính | Từ khóa cần nhớ khi trả lời hội đồng |
| :--- | :--- | :--- |
| **Bùi Văn Thịnh** *(Trưởng nhóm)* | Dữ liệu, bản quyền & Bộ dữ liệu V2 mới | `200` ảnh `allowed`, tách `40 DEV / 160 POOL`, `0` trùng SHA-256/pHash, bộ dữ liệu V2 mới phải pass **9/9 Data Quality Gate** (`coverage >= 0.20`, `concentration <= 0.35`, `0` trùng V1). |
| **Phạm Phú Nguyễn Hưng** | Giao thức V1/V2, Chống rò rỉ & Benchmark | Khóa SHA-256 (`783aabb`), V1 đạt `43.33%` vs `13.33%` (`+30 pp`, `3.25×`), V2 chạy **DEV-only** (`assert_dev_only`), khung M38 đo cả `p50_ms` (`24.0 ms` @640, `65.1 ms` @1280) và `FN Recovery`. |
| **Lê Duy Bảo** | Xuất CVAT XML 1.1, Kiểm chứng mù & Ca sai | Quy trình **kiểm duyệt mù** trên CVAT (`GT_PERSON`, `YOLO_PERSON`, `SAHI_PERSON`, `MISSED_SMALL_PERSON`), phân biệt FN thật vs FP của miner (`image_id=225670`), mô phỏng `300 ảnh = 3,75 giờ` vs `K=30 = 22,5 phút`. |

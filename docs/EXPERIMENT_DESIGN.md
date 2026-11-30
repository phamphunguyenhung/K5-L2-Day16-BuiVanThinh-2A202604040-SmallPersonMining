---
status: ACTIVE_SSOT
ttl: permanent
owner: A09
created: 2026-11-30
expires: never
---

# THIẾT KẾ THỰC NGHIỆM PROTOCOL V2 (`EXPERIMENT_DESIGN`) — TEAM T048

> **Câu hỏi trọng tâm:** Tại sao Protocol V2 chuyển từ cách đánh giá đơn lẻ của V1 sang **khung đa chiều kiểu M38**, siết kỷ luật **DEV-only**, và thiết kế kiến trúc **Cascade + Exploration Quota**?

---

## 1. Tại sao phải Đánh giá Đa chiều kiểu M38? (3 Trụ cột Cân bằng)

Ở Protocol V1, tiêu chí đánh giá chủ yếu nhìn vào **tỷ lệ tìm trúng ảnh lỗi ở `K=30`** (`Yield@30 = 43.33%`). Cách nhìn 1 chiều này có 2 điểm mù lớn khi đưa hệ thống vào thực tế:
1. Một thuật toán cắt ảnh thành 20 lát (`SAHI-160`) có thể tăng thêm ít điểm nhưng làm **thời gian chạy chậm gấp 20 lần**, gây nghẽn GPU khi kho ảnh lên tới hàng chục nghìn tấm.
2. Một thuật toán tìm được ảnh có lỗi nhưng toàn **lỗi giả (FP của miner)** hoặc chỉ nhặt được 1 ca lắt nhắt sẽ làm **người gán nhãn trên CVAT tốn hàng giờ kiểm duyệt vô ích**.

Do đó, **Protocol V2 áp dụng khung đánh giá M38 gồm 3 trục cân bằng** (`src/metrics/evaluator.py`, `docs/METRIC_DICTIONARY.md`):

| Trục đánh giá | Các thước đo đại diện | Trả lời câu hỏi thực tế nào? |
| :--- | :--- | :--- |
| **1. Chất lượng Mining (`Mining Quality`)** | • **Image-level:** `Yield@K` (`K=5,10,20,30`), `Delta Yield`, `Lift@K`, `AP Ranking`, `Spearman rho`<br>• **Object-level:** `FN Recovery Rate`, `Recovery Precision/F1`, `Per-height-bin FN Rate` (6 bin) | *"Bộ lọc có xếp đúng những ảnh chứa nhiều người nhỏ bị sót lên đầu danh sách không? Bắt lại được bao nhiêu % số người bị sót ở từng dải kích thước?"* |
| **2. Chi phí Tính toán (`Compute Cost`)** | `p50_ms`, `p95_ms`, `throughput_ips`, `peak_vram_mb`, `forward_passes`, `tiles` | *"Chạy trên GPU thực tế (Quadro P1000) tốn bao nhiêu mili-giây mỗi ảnh, cần bao nhiêu lượt forward và ngốn bao nhiêu MB VRAM?"* |
| **3. Chi phí Nhân lực Kiểm duyệt (`Human Review Cost`)** | `confirmed_fn_images_per_30`, `confirmed_fn_boxes_per_30`, `images_per_discovery`, `review_hours`, `verified_discoveries_per_hour` (chuẩn `45s/ảnh`) | *"Với 1 giờ ngồi soi ảnh trên CVAT, kỹ sư dữ liệu thu hoạch được bao nhiêu ca lỗi thật?"* |

### Bằng chứng Đối chiếu Thực nghiệm từ GPU Benchmark trên V1 DEV (`N = 40`, Quadro P1000)
Số liệu đo trực tiếp trong `artifacts/v2_dev_benchmark_timings.json` và đối chiếu khớp nhãn V1 DEV (`18` hộp FN nhỏ trên `6` ảnh dương tính) cho thấy sự đánh đổi rất rõ giữa 3 trục:

| Cấu hình thử nghiệm trên DEV (`N=40`) | `p50` (ms/ảnh) | Số tile / ảnh | `FN Recovery` (trên 18 FN) | Ảnh dương tính phát hiện (`TP/FP/FN` trên 6 ảnh) | Spearman $\rho$ | Nhận xét đánh đổi |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline `imgsz=640` (`conf=0.30`)** | `24.0 ms` | `1.00` | `0 / 18 (0.0%)` | — | `0.7084` | Nhanh nhất, dùng làm mốc chuẩn. |
| **Low-Conf Proxy (`640, conf=0.05`)** | `25.5 ms` | `1.00` | `8 / 18 (44.4%)` | `5 TP / 2 FP / 1 FN` | `0.7845` | **Gần như 0 chi phí thêm**, bắt được 5/6 ảnh lỗi làm tín hiệu sàng lọc tầng 1 rất tốt. |
| **High-Res 1-pass (`imgsz=960`)** | `41.2 ms` | `1.00` | `3 / 18 (16.7%)` | `4 TP / 1 FP / 2 FN` | `0.6999` | Nhanh (`1.7×` baseline) nhưng chưa đủ phóng đại để kéo hết người `< 16 px`. |
| **High-Res 1-pass (`imgsz=1280`)** | **`65.1 ms`** | **`1.00`** | `7 / 18 (38.9%)` | **`5 TP / 0 FP / 1 FN`** | **`0.9148`** | **Điểm ngọt nổi bật trên COCO:** Nhanh gấp **7.5×** `SAHI-t160`, `0` ảnh FP, tương quan xếp hạng cao nhất (`0.9148`). |
| **V1 Reference `SAHI-480` (`o=0.20, c=0.25`)** | `50.4 ms` | `2.12` | `5 / 18 (27.8%)` | `4 TP / 0 FP / 2 FN` | `0.8260` | Ổn định trên ảnh `~640 px`, nhưng bỏ sót 2 ảnh có 1 FN đơn lẻ. |
| **Tuned `SAHI-224` (`o=0.20, c=0.25`)** | `294.9 ms` | `10.53` | **`9 / 18 (50.0%)`** | `5 TP / 3 FP / 1 FN` | `0.6987` | Thu hồi tới 50% số hộp FN nhưng chậm hơn `640` khoảng `12.3×`. |
| **Fine `SAHI-160` (`o=0.20, c=0.15`)** | `489.5 ms` | `17.85` | **`10 / 18 (55.6%)`** | `6 TP / 10 FP / 0 FN` | `0.5363` | Bắt đủ `6/6` ảnh dương tính, nhưng dính `10` ảnh báo động giả và chậm gấp `20.4×`. |

> **Bài học thiết kế từ bảng trên:** Nếu không đo `p50_ms` và số ảnh `FP` cùng lúc với `FN Recovery`, người làm nghiên cứu dễ chọn nhầm `SAHI-160` rồi gánh gấp 20 lần chi phí GPU và hàng loạt ảnh nhiễu đưa lên CVAT.

---

## 2. Tại sao Chỉ được Tinh chỉnh trên Tập DEV (`DEV-Only Tuning`)?

1. **Bảo vệ tính độc lập của kiểm định cuối cùng (Zero Test Contamination):**
   - Trong Protocol V1 (`2caafa7`), nhãn của 160 ảnh V1 POOL đã bị mở để nghiệm thu. Một khi tập kiểm định đã mở, mọi tinh chỉnh tiếp theo trên tập đó đều bị coi là **học vẹt theo đề thi (test-set leakage)**.
   - Vì vậy, `research/protocol-v2` khóa chặt quy tắc: **toàn bộ quá trình đo tốc độ, phân tích tương quan, chọn tile size hay thiết kế ngưỡng Cascade chỉ chạy trên 40 ảnh DEV** (có hàm `assert_dev_only()` chặn ở tầng code).
2. **Kỷ luật chống Overfitting trên cỡ mẫu DEV nhỏ (`N = 40`, `6` ảnh dương tính):**
   - Vì V1 DEV chỉ có `6` ảnh dương tính và `18` hộp FN, **nghiêm cấm** việc tinh chỉnh hàng chục tham số kiểu "khớp vừa khít 6 ảnh này" (như tối ưu 5–6 trọng số ma trận hoặc chọn ngưỡng `0.237` thay vì `0.25`).
   - Mọi thiết kế đưa vào V2 phải giải thích được **về mặt nguyên lý**:
     - Tăng độ phân giải hiệu dụng (`1280` hoặc `tile 224`) giúp tăng số pixel cho đối tượng `8–24 px`.
     - Dùng dải tin cậy yếu (`conf ∈ [0.05, 0.30)`) làm tín hiệu bất định có cơ sở từ lý thuyết Active Learning.
     - Bộ dữ liệu V2 mới của **Bùi Văn Thịnh** sẽ khắc phục cỡ mẫu thưa này bằng cổng `coverage >= 0.20` và `concentration <= 0.35`.

---

## 3. Tại sao Chọn Kiến trúc Cascade + Exploration Quota?

### 3.1. Cơ chế Cascade 2 Tầng (Tránh bẫy Static ROI-Gating)
Trong `docs/TECHNICAL_RESEARCH_V2.md`, nghiên cứu *ROI-Gated SAHI* (`arXiv:2608.23923`) chỉ ra một bẫy kinh điển: nếu gating tĩnh quá rườm rà trên ảnh cỡ COCO (`~640 px`), tốc độ không những không nhanh hơn mà còn **chậm hơn Full SAHI (`0.88×`)** và tụt mAP; tệ hơn, nếu lấy đúng vùng `YOLO_640` đã thấy làm gate thì nơi YOLO **bỏ sót hoàn toàn người nhỏ** lại bị bỏ qua!

**Cách giải quyết của Cascade V2:**
- **Tầng 1 (Siêu nhẹ — ~24–25 ms/ảnh):** Tận dụng ngay lượt chạy `imgsz=640` ở ngưỡng thấp (`conf = 0.05` hoặc kết hợp mật độ người phát hiện) để chấm điểm nghi ngờ gần như **miễn phí**.
- **Tầng 2 (Suy luận sâu có chọn lọc):** Chỉ kích hoạt **`High-Res 1280` (`65.1 ms`)** hoặc **`SAHI-224` (`294.9 ms`)** lên nhóm ảnh vượt ngưỡng nghi ngờ của Tầng 1 (hoặc ảnh có mật độ người trung bình/cao dễ che khuất).
- **Lợi ích:** Giữ được khả năng thu hồi cao ở nhóm ảnh có tín hiệu yếu, trong khi cắt giảm mạnh `forward_passes` và `total_s` trên phần lớn ảnh nền trống hoặc ảnh ít rủi ro của một kho ảnh lớn (hàng nghìn ảnh).

### 3.2. Vai trò của Exploration Quota (Hạn mức Khám phá)
Ngay cả Tầng 1 `lowconf=0.05` vẫn có điểm mù: trên V1 DEV có **1 ảnh dương tính (`1/6`)** mà `lowconf=0.05` không phát hiện bất kỳ ứng viên nhỏ nào (trong V1 từng ghi nhận các ca 1 người siêu nhỏ đơn lẻ như `385190`, `411754` im lặng hoàn toàn).

Nếu dồn 100% ngân sách `K = 30` vào điểm số của Tầng 1/Cascade, hệ thống sẽ bị **thiên lệch xác nhận (confirmation bias)** — vĩnh viễn không bao giờ nhìn thấy những ca lỗi "im lặng tuyệt đối".
- **Giải pháp Exploration Quota:** Dành riêng một phần nhỏ ngân sách (ví dụ **10%–20% số slot trong Top-`K`**, tương đương `3–6` ảnh trong `K=30`, chọn tất định theo phân tầng độ phân giải/mật độ hoặc chỉ số giả ngẫu nhiên khóa seed từ phần ảnh chưa kích hoạt Cascade).
- **Tác dụng:**
  1. Giữ khả năng phát hiện các điểm mù mới khi chuyển sang miền dữ liệu khác (như bộ ảnh mới của Thịnh).
  2. Đóng vai trò "cảm biến cảnh báo sớm" trên CVAT để đội ngũ biết liệu Tầng 1 có đang bỏ lọt một dạng cảnh hoàn toàn mới hay không.

---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# Hướng Cải Tiến Tiếp Theo — PedMine (Tổng hợp từ 10 góc nghiên cứu R01–R10)

Tài liệu này tổng hợp 10 hướng nghiên cứu nâng cấp cho **PedMine (`Small Person False Negative Mining`)**, được rút ra trực tiếp từ các con số thực nghiệm trên COCO 2017 (`V1` & `Thịnh V2`), phân tích lỗi CVAT (`Task 72–77`), và đánh đổi Pareto theo chuẩn M38.

---

## 1. Bảng Lộ Trình Ưu Tiên (Priority Matrix)

| Mã | Hướng nghiên cứu | Vấn đề gốc đã đo được | Giải pháp đề xuất | Tác động kỳ vọng |
| :--- | :--- | :--- | :--- | :--- |
| **R03** | **WBF & Aspect-Ratio Sliver Filter** | `964` box SAHI thô gây cắt mảnh người lớn (`39405`); `IoA>=0.50` giảm còn `489` | Thay `ops.nms` bằng **Weighted Boxes Fusion (WBF)** + lọc mảnh dẹt ở rìa nội bộ tile | Giảm tiếp `51` `UNMATCHED_FP`, bảo toàn `height_px` chính xác |
| **R04** | **Cost-Aware Cascade + Calibration** | `SAHI-224` tốn `309 ms/ảnh` trong khi `M02_LowConf` tốn `25.49 ms` (`AP=0.869`) | `M07_Cascade_B50`: Stage 1 `lowconf_005` → Stage 2 `SAHI-224` cho `50%` ảnh + `20%` quota `0-pred` | Giảm `60.8%` compute, tối ưu `Verified FN/hour` |
| **R02** | **ROI-Gated & Horizon Adaptive Tiling** | `SAHI-224` quét mù `~10.5` tiles/ảnh (`~300 ms`) | Chỉ cắt `2–3` tiles quanh cụm `low-conf` + dải chân trời/điểm tụ mặt đường | Giảm độ trễ `309 ms → <120 ms` mà không rơi người `conf < 0.05` |
| **R05** | **Crowd-Mask / Ignore-Region Policy** | `242 / 293` (`82.6%`) aux FP là `CROWD_AMBIGUOUS` (`iscrowd=1`) | Tách `IGNORE_CROWD` trên CVAT + dùng `crowd_proxy_mask` giảm trọng số cụm dày đặc | Chống méo điểm ranking trên khán đài/phố đông |
| **R01** | **Auxiliary Detector P2 / Heterogeneity** | `yolo26n-seg` (`P3` stride-8) sót `93–100%` `[0,8)` và `82–87%` `[8,16)` | Dùng `P2` (stride-4) pure-detect hoặc `yolo11m/RT-DETR` làm auxiliary ở Stage 2 | Giảm FN `tiny [8,16)` xuống `~55–68%`, tăng `Rec Prec > 0.55` |
| **R06** | **Resolution Floor vs Native 1080p/4K** | Ảnh `320×240` (`5586`) sót `9/9`; `304812` (`2.96 px`) sót `4/5` | Không dùng SR đại trà (dễ ảo giác FP); dùng **ROI-guided native crop** trên 1080p/4K | Giữ thông tin quang học thật ở camera ADAS |
| **R07** | **Active Learning & Replay Fine-tuning** | Chưa kiểm chứng retrain có tăng Recall mà không quên lớp lớn | 4-arm ablation trên Held-out Test (`Arm 2`: 53 ảnh CVAT + COCO Replay `1:3–1:5`) | Tăng `Small Recall` ở 1-pass `24 ms` mà không tụt `mAP > 1 pp` |
| **R08** | **V3 Uncurated & Scene-Grouped Dataset** | Thịnh V2 bias (`base_rate=0.9733`) + `24` ảnh overlap với V1 | Thu mẫu thô không lọc GT, ép `cross_version_overlap=0`, chia theo `group_id` cảnh | Khôi phục `Lift@K` tự nhiên (`10–25%` base rate) |
| **R09** | **Blind A/B CVAT & Cohen's κ** | `292` dòng `bao_fn_review_checklist.csv` đang `PENDING` | Ẩn nguồn `Baseline/Proposed` (`CANDIDATE_A/B`), đo $\kappa \ge 0.80$ trên `25–30%` mẫu + timer | Chứng minh độ tin cậy người chấm & tốc độ review thực |
| **R10** | **ADAS Domain Shift Validation Slice** | COCO Flickr `640px` ≠ camera ADAS đêm/mưa/motion blur | Tạo lát kiểm định `40–60` frame BDD100K/nuScenes/Waymo chia theo `scene_id` | Đo đạc thực tế trên ODD xe tự lái |

---

## 2. Chi Tiết 10 Hướng Nghiên Cứu

### R01 — Detector & Backbone Upgrades
- **Nút thắt hiện tại:** Ở `imgsz=640`, `yolo26n-seg.pt` xuất phát từ tầng `P3` (stride-8) và phải chia sẻ tài nguyên cho nhánh mask (`seg`), khiến người `ultra_tiny [0,8)` px bị nén thành `< 1×1` feature cell (FN `93.8–100%`).
- **Đề xuất:** Giữ cố định target detector `yolo26n-seg.pt`, thay **auxiliary detector** ở Stage 2 bằng mô hình pure-detect có tầng `P2` (stride-4, tăng `4×` mật độ lưới đặc trưng) hoặc kiến trúc dị biệt dung lượng lớn hơn (`yolo11m` / `RT-DETR-l`).

### R02 — ROI-Gated & Horizon-Band Adaptive Tiling
- **Cơ chế:** Dùng lượt chạy `lowconf_005` (`25.49 ms`) làm bộ đề xuất vùng (`2–3` tiles `224×224` quanh cụm điểm tin cậy thấp), **kết hợp luôn `1–2` tile dọc đường chân trời / điểm tụ mặt đường** để tránh bẫy *Static ROI-Gating* (từng làm tụt `-9.67 pp mAP` trên COCO128 khi đối tượng `< 0.05` bị coi là nền trống).
- **Mục tiêu:** Đưa độ trễ `SAHI-224` từ `~309 ms` xuống **`< 120 ms/ảnh`**.

### R03 — Weighted Boxes Fusion (WBF) & Sliver Filtering
- **Cơ chế:** Ngoài bộ lọc `IoA >= 0.50` đã cài trong `src/mine.py` (giúp giảm `964 → 489` box SAHI), thay `torchvision.ops.nms` bằng **WBF** để ghép các nửa người nằm vắt qua mép tile, và loại các mảnh dẹt (`w/h > 1.5` hoặc `h/w > 5.5`) chạm biên nội bộ tile.

### R04 — Cost-Aware Cascade & Score Calibration
- **Cơ chế:** Triển khai `M07_Cascade_B50` (`lowconf_005` Stage 1 → `SAHI-224` trên `50%` ảnh rủi ro cao + `20%` quota exploration cho ảnh `0-pred`). Cần hiệu chuẩn (calibrate) điểm giữa 2 nhánh trước khi xếp hạng để tối ưu **`Verified FN/hour`**.

### R05 — Crowd-Mask & Ignore-Region Policy
- **Cơ chế:** Trong `53` ảnh CVAT, `242 / 293` (`82.6%`) auxiliary FP rơi vào `iscrowd=1` (`CROWD_AMBIGUOUS`). Cần tách nhóm này sang nhãn riêng `IGNORE_CROWD` (không tính vào hard-negative FP) và dùng `crowd_proxy_mask` (cụm mật độ không gian cao) để giảm trọng số cận tuyến tính khi mining mà không rò GT.

### R06 — Physical Resolution Floor vs Native Cropping
- **Giới hạn vật lý:** Trên `000000005586.jpg` (`320×240 px`), cả YOLO lẫn SAHI-224 đều sót `9/9` khán giả `< 15 px`. Không áp dụng Super-Resolution (SR) đại trà dưới `< 10 px` vì dễ sinh biên giả; khi chuyển sang camera ADAS `1080p/4K`, ưu tiên **ROI-guided native cropping** trực tiếp từ frame gốc.

### R07 — Active Learning & Hard-Negative Retraining Loop
- **Thiết kế 4 nhánh (Held-out Test độc lập):** So sánh `Arm 0` (zero-shot) vs `Arm 1` (chỉ fine-tune trên 53 ảnh CVAT — đo quên) vs `Arm 2` (`53` ảnh CVAT + **COCO Replay `1:3–1:5`**) vs `Arm 3` (`53` ảnh ngẫu nhiên + Replay). Cổng nghiệm thu: tăng `Small Recall` ở 1-pass `640` (`24 ms`) mà `mAP >= 32 px` không sụt quá `-1.0 pp`.

### R08 — V3 Uncurated & Scene-Grouped Dataset
- **Thiết kế:** Thu mẫu thô không đọc GT (tránh `base_rate = 0.9733`), kiểm tra `cross_version_overlap = 0` với cả V1 lẫn Thịnh V2, và gán `group_id` theo phiên quay / phân cụm `pHash` để chia `DEV/POOL` ở cấp cảnh (`group_id(DEV) ∩ group_id(POOL) = ∅`).

### R09 — Human-in-the-Loop CVAT Calibration
- **Thiết kế:** Chấm mù A/B (`CANDIDATE_A/B`, ẩn nguồn `Baseline/Proposed`), chấm chéo `25–30%` mẫu (`~75–90` boxes) giữa Bảo và 1 thành viên khác để đo **Cohen's $\kappa \ge 0.80$**, và log thời gian review thực tế từng frame.

### R10 — Domain Shift Validation Slice (COCO → ADAS ODD)
- **Thiết kế:** Xây lát kiểm định tối thiểu `40–60` frame từ **BDD100K / nuScenes / Waymo** (chia theo `scene_id`), phân tầng đều 4 trục ODD (**đêm thiếu sáng/lóa đèn, mưa/mặt đường ướt, motion blur, người ở rìa méo góc rộng**) để kiểm chứng độ bền của `IoA >= 0.50` và `Cascade` ngoài môi trường COCO.

---
status: ACTIVE_SSOT
ttl: permanent
owner: phamphunguyenhung
created: 2026-11-30
expires: never
---

# Báo Cáo Thực Nghiệm Cải Tiến (R02 + R03 + R04 + R05 — DEV-Only Benchmarks)

> **Nguyên tắc chống rò rỉ:** Toàn bộ thử nghiệm dưới đây chỉ chạy trên **tập DEV** (`V1 DEV = 40 ảnh`, `Thịnh V2 DEV = 50 ảnh`), tuyệt đối không chạm vào `POOL` hay `private_gt`.

---

## 1. Benchmark R02 + R04: ROI-Gated + Horizon-Band `224×224` Tiling (`Quadro P1000`)

Thay vì cắt mù toàn ảnh (`~10.5` tiles/ảnh), Stage 1 dùng `res_640` + `lowconf_005` để chọn tối đa `2` tile cụm rủi ro + `1–2` tile dọc đường chân trời (`<= 3` tiles/ảnh), sau đó khử trùng bằng `NMS (IoU=0.50)` + `IoA >= 0.50`.

### V1 DEV (`40` ảnh; `small_person_fn = 18`)
| Phương pháp | `p50_ms` | `total_s` | `Tiles` | `FN Recovery` | `Recovery Prec` | `Recovery F1` | `AP Ranking` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `SAHI-224` (`t224_o20_c25`) | 294.89 ms | 10.755 s | 421 | **50.00%** (9/18) | 37.50% (9/24) | **42.86%** | 0.6909 |
| **ROI-Gated `SAHI-224` (`R02`)** | **68.37 ms (4.31×)** | **3.247 s (3.31×)** | **88 (-79.1%)** | 33.33% (6/18) | **46.15% (6/13)** | 38.71% | **0.7309** |

### Thịnh V2 DEV (`50` ảnh; `small_person_fn = 234`)
| Phương pháp | `p50_ms` | `total_s` | `Tiles` | `FN Recovery` | `Recovery Prec` | `Recovery F1` | `AP Ranking` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `SAHI-224` (`t224_o20_c25`) | 309.40 ms | 14.085 s | 530 | **40.60%** (95/234) | 34.17% (95/278) | 37.11% | 0.9816 |
| **ROI-Gated `SAHI-224` (`R02`)** | **96.13 ms (3.22×)** | **4.923 s (2.86×)** | **142 (-73.2%)** | 30.34% (71/234) | **48.63% (71/146)** | **37.37%** | **0.9934** |

---

## 2. Ablation R03 + R05: `IoA >= 0.50`, WBF, Sliver Filter & Crowd-Proxy Damping

### V1 DEV (`40` ảnh, `small_person_fn = 18`)
| Cấu hình | Candidates | `FN Recovery` | `Recovery Prec` | `Recovery F1` | `AP Ranking` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Raw SAHI-224` | 24 | **50.00%** (9/18) | 37.50% | 42.86% | 0.6909 |
| **`+IoA >= 0.50` (Đề xuất chốt)** | **16** | 44.44% (8/18) | **50.00%** | **47.06%** | **0.7309** |
| `+WBF + IoA + Sliver` | 16 | 44.44% (8/18) | 50.00% | 47.06% | 0.7309 |
| `+Crowd Damping` | 16 | 44.44% (8/18) | 50.00% | 47.06% | 0.7309 |

### Thịnh V2 DEV (`50` ảnh, `small_person_fn = 234`)
| Cấu hình | Candidates | `FN Recovery` | `Recovery Prec` | `Recovery F1` | `AP Ranking` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Raw SAHI-224` | 278 | **40.60%** (95/234) | 34.17% | **37.11%** | 0.9816 |
| **`+IoA >= 0.50` (Đề xuất chốt)** | **177** | 31.62% (74/234) | **41.81%** | 36.01% | **0.9983** |
| `+WBF + IoA + Sliver` | 181 | 31.62% (74/234) | 40.88% | 35.66% | 0.9983 |
| `+Crowd Damping` | 181 | 31.62% (74/234) | 40.88% | 35.66% | 0.9983 |

---

## 3. Kết Luận Chốt Cho Kiến Trúc Tiếp Theo (V3 Ready)

1. **Chốt giữ `IoA >= 0.50` (R03 đơn giản):** Giảm `33–36%` ứng viên rác, nâng `Recovery Precision` thêm **`+7.64` đến `+12.50 pp`** và `AP Ranking` lên **`0.7309` (V1) / `0.9983` (Thịnh V2)** mà không cần thêm WBF/Sliver (vốn không cải thiện thêm trên box đã NMS).
2. **Chốt chọn `R02 ROI-Gated + Horizon-Band SAHI-224` cho triển khai tốc độ cao:** Giảm **`73–79%` số tile**, tăng tốc **`3.22×–4.31×`** (`p50 = 68.4–96.1 ms`), nâng `Recovery Precision` lên **`46.2–48.6%`** và `AP Ranking` lên **`0.7309` (V1) / `0.9934` (Thịnh V2)**; đánh đổi có kiểm soát `-10` đến `-16 pp` FN Recovery so với quét toàn ảnh.
3. **Bằng chứng kiểm thử:** `tests/test_v3_improvements.py` (`4/4` tests PASS) và toàn bộ `unittest discover -s tests -v` (`48/48` tests PASS).

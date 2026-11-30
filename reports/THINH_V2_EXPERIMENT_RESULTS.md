---
status: ACTIVE_SSOT
ttl: 30d
owner: A08-A09
created: 2026-11-30
expires: 2026-12-30
---

# Thinh V2 POOL Verification Results (`DeA_data_coco200_dongnguoi`)

## 1. Locked-List Integrity & Protocol
- **Dataset Root:** `C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi`
- **GT Source:** `C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi\labels_pool_LOCKED\instances_pool.json`
- **Matching Protocol:** `evaluate_image_matching(conf>=0.30, IoU>=0.50, 0 < h < 32 px, iscrowd=0, policy=greedy_conf)`
- **SHA-256 Verified (`artifacts/v2_thinh_baseline_locked.csv`):** `e3a86137a700869d0b2df6eb1098b76c3d17638524bf8020a7c06efa9335dad2`
- **SHA-256 Verified (`artifacts/v2_thinh_proposed_locked.csv`):** `52c8f1bcf687af6a2bef1c208f8727ec1f4e0fa2abc5ad6024d1c42bb647a104`
- **POOL Size:** `150` images | **Base Rate (`>=1 small FN`):** `0.9733` (`146/150`)
- **Union Reviewed (Baseline + Proposed):** `53` unique images (`7` overlap)

## 2. Explicit Disclosure: Thinh V2 Curation Bias (`>=5 persons <40px`)
- **Curation Rule:** Thinh V2 was curated from COCO 2017 val using GT filtering (>=5 non-crowd person boxes with height < 40 px per image).
- **Observed POOL GT Distribution:** `150/150` images have `>=5` non-crowd persons `<40 px` (min=5, median=8.0, max=13).
- **Small Persons (`<32 px`) on POOL:** `965` boxes across `149/150` images.
- **Methodological Impact:** Because images were pre-filtered on GT density (`>=5` persons `<40px`), the POOL `base_rate` (`0.973`) is substantially higher than uncurated wild imagery, which compresses the maximum achievable `Lift@30` ceiling (`1 / base_rate = 1.03x`).

## 3. Baseline Top-30 vs Proposed Top-30 Comparison
| Metric | Baseline Top-30 | Proposed Top-30 | Delta (Proposed - Baseline) |
| :--- | ---: | ---: | ---: |
| `Yield@5` | 0.8000 (80.00%) | 1.0000 (100.00%) | +20.00 pp |
| `Yield@10` | 0.8000 (80.00%) | 1.0000 (100.00%) | +20.00 pp |
| `Yield@20` | 0.9000 (90.00%) | 1.0000 (100.00%) | +10.00 pp |
| `Yield@30` | 0.9333 (93.33%) | 1.0000 (100.00%) | +6.67 pp |
| `Lift@30` | 0.959x | 1.027x | +0.068x |
| `FN Recovery Rate` | 52.87% | 59.56% | +6.70 pp |
| `total_missed_small_persons` | 157 | 183 | +26 |
| `verified_discoveries_per_hour` (45s/img) | 74.67 | 80.00 | +5.33 |

## 4. Height-Bin FN Breakdown
| Height Bin | Range (px) | Full POOL FN / Total (Rate) | Baseline Top-30 FN / Total (Rate) | Proposed Top-30 FN / Total (Rate) |
| :--- | :--- | ---: | ---: | ---: |
| `ultra_tiny` | `[0, 8)` | 96/97 (99.0%) | 15/16 (93.8%) | 1/1 (100.0%) |
| `tiny` | `[8, 16)` | 289/316 (91.5%) | 66/76 (86.8%) | 40/41 (97.6%) |
| `small` | `[16, 24)` | 231/276 (83.7%) | 34/44 (77.3%) | 71/79 (89.9%) |
| `upper_small` | `[24, 32)` | 207/276 (75.0%) | 42/58 (72.4%) | 71/86 (82.6%) |
| `medium` | `[32, 64)` | 277/470 (58.9%) | 54/93 (58.1%) | 72/116 (62.1%) |
| `large` | `[64, inf)` | 33/253 (13.0%) | 5/44 (11.4%) | 7/55 (12.7%) |

## 5. CVAT Export & ND-Safe Visual Evidence
- **CVAT 1.1 XML:** `artifacts/v2_thinh_cvat_export.xml` (`53` union images, `<= 60`)
- **Screenshot Policy:** Strictly filtered to `share_allowed=yes` in `artifacts/thinh_v2_manifest.csv` (`share_allowed=review` Flickr NoDerivs images excluded from box rendering).
- **Rendered Screenshots (`evidence/screenshots_v2_thinh/`):**
  - `evidence/screenshots_v2_thinh/01_proposed_tp_recovered_fn.png` (image_id=`432898`, `share_allowed=yes`)
  - `evidence/screenshots_v2_thinh/02_yolo_missed_small_person.png` (image_id=`421060`, `share_allowed=yes`)
  - `evidence/screenshots_v2_thinh/03_proposed_edge_or_fp_case.png` (image_id=`365521`, `share_allowed=yes`)
  - `evidence/screenshots_v2_thinh/04_dense_crowd_small_persons.png` (image_id=`509014`, `share_allowed=yes`)

## 6. Protocol Freeze Decision Note (`b494bb7` — `M04_SAHI_t224` vs `M04_SAHI_t320`)
- **Frozen POOL Configuration:** **`M04_SAHI_t224`** (`artifacts/v2_thinh_frozen_protocol.json`, locked at commit `b494bb7`).
- **Rationale:** While `M04_SAHI_t320_o20_c25` was the top DEV `AP Ranking` (`0.999`) / Pareto reference, Thinh V2's dense-crowd `base_rate` (`0.980` on DEV) saturates image-level `Yield@K`. Team T048 prioritized higher small-box **`FN Recovery Rate`** on DEV (**`40.6%`** for `t224` vs **`32.5%`** for `t320`) while keeping total POOL GPU runtime under the **`<= 45s` budget** (actual measured POOL runtime: **`44.259s`** across `150` images, `p50 = 314.37 ms`, `99.77 MB` peak VRAM). `M04_SAHI_t320` is retained as the top AP/Pareto reference in `reports/THINH_V2_DEV_TOURNAMENT.md`.

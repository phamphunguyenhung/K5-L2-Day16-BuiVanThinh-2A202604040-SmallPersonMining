---
status: ACTIVE_SSOT
ttl: 30d
owner: A03-A05-A06
created: 2026-11-30
expires: 2026-12-30
---

# Thinh V2 DEV Tournament Report (`M00–M07`)

## 1. Baseline (`res_640`, `conf=0.30`) on Thinh V2 DEV (50 images)
- **Small Persons (`0 < h < 32 px`):** `298` total | `64` TP | `234` FN
- **Small-Person Recall:** `0.2148` (21.48%)
- **Small-Person FN Rate:** `0.7852` (78.52%)
- **Images with >=1 Small-Person FN:** `49/50` (base_rate = `0.980`)
- **Reference Fixed SAHI (`v2_dev_sahi_t160_o20_c25`):** `23.530s` total wall time

### Per-Height-Bin Baseline FN Breakdown
| Bin | Height Range (px) | Total GT | FN | FN Rate |
| :--- | :--- | ---: | ---: | ---: |
| `ultra_tiny` | `[0, 8)` | 30 | 28 | 93.33% |
| `tiny` | `[8, 16)` | 86 | 71 | 82.56% |
| `small` | `[16, 24)` | 90 | 75 | 83.33% |
| `upper_small` | `[24, 32)` | 92 | 60 | 65.22% |
| `medium` | `[32, 64)` | 157 | 72 | 45.86% |
| `large` | `[64, inf)` | 67 | 10 | 14.93% |

## 2. Method Tournament (`M00–M07`, sorted by AP Ranking)
| Method | Family | Y@5 | Y@10 | Y@20 | Y@30 | AP Rank | FN Rec | Rec Prec | p50 (ms) | Total (s) | Compute Red. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M04_SAHI_t320_o20_c25` | Fixed-SAHI | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 32.5% | 45.5% | 163.3 | 7.77 | 67.0% |
| `M03_MultiRes_960` | Multi-Res | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 16.7% | 63.9% | 42.8 | 2.46 | 89.6% |
| `M03_MultiRes_1280` | Multi-Res | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 26.5% | 58.5% | 70.6 | 3.66 | 84.5% |
| `M04_SAHI_t480_o20_c25` | Fixed-SAHI | 1.000 | 1.000 | 1.000 | 1.000 | 0.997 | 14.5% | 52.3% | 53.6 | 3.08 | 86.9% |
| `M00_Random` | Baseline | 1.000 | 1.000 | 1.000 | 1.000 | 0.996 | 0.0% | 0.0% | 0.0 | 0.00 | 100.0% |
| `M02_LowConf_Small` | Single-Pass | 1.000 | 1.000 | 1.000 | 1.000 | 0.996 | 33.3% | 21.4% | 26.4 | 1.44 | 93.9% |
| `M02_LowConf_S04` | Single-Pass | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 | 33.3% | 21.4% | 26.4 | 1.44 | 93.9% |
| `M04_SAHI_t160_o20_c25` | Fixed-SAHI | 1.000 | 1.000 | 1.000 | 1.000 | 0.991 | 40.6% | 26.7% | 506.3 | 23.53 | 0.0% |
| `M05_Adaptive_SAHI` | Adaptive-SAHI | 1.000 | 1.000 | 1.000 | 0.967 | 0.990 | 41.0% | 35.7% | 314.6 | 15.53 | 34.0% |
| `M07_Cascade_B100` | Cascade | 1.000 | 1.000 | 1.000 | 0.967 | 0.990 | 41.0% | 35.7% | 343.2 | 16.94 | 28.0% |
| `M07_Cascade_B50` | Cascade | 1.000 | 1.000 | 1.000 | 0.967 | 0.987 | 33.3% | 29.2% | 114.0 | 9.14 | 61.2% |
| `M07_Cascade_B75` | Cascade | 1.000 | 1.000 | 1.000 | 0.967 | 0.986 | 35.9% | 31.8% | 339.0 | 13.26 | 43.7% |
| `M07_Cascade_B25` | Cascade | 1.000 | 1.000 | 1.000 | 0.967 | 0.985 | 34.2% | 26.3% | 26.8 | 5.22 | 77.8% |
| `M06_Hybrid_3Signal` | Hybrid | 1.000 | 1.000 | 1.000 | 0.967 | 0.984 | 41.0% | 35.7% | 380.5 | 19.49 | 17.2% |
| `M04_SAHI_t224_o20_c25` | Fixed-SAHI | 1.000 | 1.000 | 0.950 | 0.967 | 0.982 | 40.6% | 34.2% | 309.4 | 14.09 | 40.1% |
| `M06_Hybrid_Fusion` | Hybrid | 1.000 | 1.000 | 0.950 | 0.967 | 0.972 | 41.0% | 35.7% | 337.5 | 17.05 | 27.6% |
| `M01_PersonDensity` | Single-Pass | 1.000 | 0.900 | 0.950 | 0.967 | 0.958 | 0.0% | 0.0% | 22.6 | 1.53 | 93.5% |

## 3. Mining Scores (`S01–S07`)
| Signal | Y@5 | Y@10 | Y@20 | Y@30 | AP Ranking | Spearman rho |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `S01` | 1.000 | 1.000 | 1.000 | 1.000 | 0.993 | 0.477 |
| `S02` | 1.000 | 1.000 | 1.000 | 1.000 | 0.991 | 0.465 |
| `S03` | 0.800 | 0.900 | 0.950 | 0.967 | 0.955 | 0.190 |
| `S04` | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 | 0.033 |
| `S05` | 1.000 | 0.900 | 0.950 | 0.967 | 0.958 | -0.270 |
| `S06` | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 0.548 |
| `S07_s02_s05` | 1.000 | 1.000 | 0.950 | 0.967 | 0.975 | 0.146 |
| `S07_s02_s06` | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 | 0.555 |

## 4. Pareto Frontier & POOL Freeze Recommendation
- **Pareto (`p50_ms` vs `AP Ranking`):** `M00_Random, M03_MultiRes_960, M04_SAHI_t320_o20_c25`
- **Pareto (`p50_ms` vs `Yield@10`):** `M00_Random`
- **Recommended Method to Freeze for POOL:** **`M04_SAHI_t320_o20_c25`**
  - `Yield@5/10/20/30`: `1.000 / 1.000 / 1.000 / 1.000`
  - `AP Ranking`: `0.999`
  - `FN Recovery`: `32.5%` (`76/234` small FNs)
  - `p50_ms`: `163.3 ms` | `Compute Reduction`: `67.0%` vs `SAHI t160_o20_c25`

## 5. Protocol Freeze Decision Note (`b494bb7` — `M04_SAHI_t224` vs `M04_SAHI_t320`)
- **Frozen POOL Configuration:** **`M04_SAHI_t224`** (`artifacts/v2_thinh_frozen_protocol.json`, locked at commit `b494bb7` prior to opening `labels_pool_LOCKED/instances_pool.json`).
- **Rationale:** On Thinh V2 DEV, `M04_SAHI_t320_o20_c25` achieved the highest `AP Ranking` (`0.999`) and remains the **top AP/Pareto reference**. However, because `base_rate` on Thinh V2 DEV is `0.980` (`49/50`), image-level `Yield@K` saturates near `1.000`, making **box-level `FN Recovery Rate`** the decisive signal for finding missed `< 32 px` persons in dense crowds. `M04_SAHI_t224` improved DEV `FN Recovery Rate` from **`32.5%` to `40.6%`** (`+8.1 pp`) while staying within the **`<= 45s` POOL GPU budget** (`44.259s` actual total wall time across `150` POOL images, `p50 = 314.37 ms`, `99.77 MB` peak VRAM).

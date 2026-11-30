---
status: ACTIVE_SSOT
ttl: 30d
owner: A03-A05-A06
created: 2026-11-30
expires: 2026-12-30
---

# Dataset Acceptance Report — Thinh V2 (`DeA_data_coco200_dongnguoi`)

## 1. Ingestion & Anti-Leakage Summary
- **Source Dataset:** `C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi`
- **Local Manifest Copy:** `artifacts\thinh_v2_manifest.csv` (`rights_checked_by`: `<NGUOI-KIEM>` -> `Bui Van Thinh` on 200/200 rows; original folder untouched)
- **Anti-Leakage Guarantee:** `labels_pool_LOCKED/instances_pool.json` was **NEVER** opened or read. Pool checks used only `images/pool/` files and `data_manifest.csv`.
- **Overall Data Quality Gate:** **FAIL** (7/8 checks passed)

## 2. Data Quality Gate Results

| Check | Status | Message |
| :--- | :---: | :--- |
| `image_count` | **PASS** | OK (200 images) |
| `missing_files` | **PASS** | OK (0 missing) |
| `pil_integrity_and_dimensions` | **PASS** | OK |
| `rights_status` | **PASS** | OK |
| `duplicate_rate` | **PASS** | duplicate_rate=0.0000 (exact=0, near=0) |
| `cross_split_overlap` | **PASS** | cross_split_overlaps=0 |
| `cross_version_overlap` | **FAIL** | cross_version_overlaps=24 |
| `dev_small_person_coverage_and_concentration` | **PASS** | coverage=1.000 (min=0.2), concentration=0.044 (max=0.35) |

## 3. Cross-Version Overlap vs V1 (`data/selected_200_meta.json`)
- **Overlap Count:** `24`
- **ID Overlaps (sample):** `['374545', '60507', '209222', '28993', '74646', '268729', '475387', '95862', '7511', '282037', '136633', '369812']`
- **File Name Overlaps (sample):** `['000000374545.jpg', '000000060507.jpg', '000000209222.jpg', '000000028993.jpg', '000000074646.jpg', '000000268729.jpg', '000000475387.jpg', '000000095862.jpg', '000000007511.jpg', '000000282037.jpg', '000000136633.jpg', '000000369812.jpg']`
- **SHA-256 Overlaps (sample):** `['000000374545.jpg', '000000060507.jpg', '000000209222.jpg', '000000028993.jpg', '000000074646.jpg', '000000268729.jpg', '000000475387.jpg', '000000095862.jpg', '000000007511.jpg', '000000282037.jpg', '000000136633.jpg', '000000369812.jpg']`
- **pHash Overlaps (<=4 bits, sample):** `[{'v2': '000000374545.jpg', 'v1': '000000374545.jpg', 'hamming': 0}, {'v2': '000000060507.jpg', 'v1': '000000060507.jpg', 'hamming': 0}, {'v2': '000000209222.jpg', 'v1': '000000209222.jpg', 'hamming': 0}, {'v2': '000000028993.jpg', 'v1': '000000028993.jpg', 'hamming': 0}, {'v2': '000000074646.jpg', 'v1': '000000074646.jpg', 'hamming': 0}, {'v2': '000000268729.jpg', 'v1': '000000268729.jpg', 'hamming': 0}, {'v2': '000000475387.jpg', 'v1': '000000475387.jpg', 'hamming': 0}, {'v2': '000000095862.jpg', 'v1': '000000095862.jpg', 'hamming': 0}, {'v2': '000000007511.jpg', 'v1': '000000007511.jpg', 'hamming': 0}, {'v2': '000000282037.jpg', 'v1': '000000282037.jpg', 'hamming': 0}, {'v2': '000000136633.jpg', 'v1': '000000136633.jpg', 'hamming': 0}, {'v2': '000000369812.jpg', 'v1': '000000369812.jpg', 'hamming': 0}]`

## 4. License & Sharing Audit (`share_allowed=review` / ND)
- **Total `share_allowed=review` (NoDerivs) images:** `69` / 200 (34.5%)
- **DEV `share_allowed=review`:** `23` / 50
- **POOL `share_allowed=review`:** `46` / 150
- **Policy:** Allowed for `lab-noncommercial` evaluation; do not redistribute derived/modified image crops publicly.

## 5. Explicit Disclosure: GT-Based Curation Bias (`>=5 persons <40px`)
- **Curation Rule:** Thinh V2 was curated from COCO 2017 val using Ground Truth filtering (`>= 5` non-crowd person annotations with `height < 40 px` per image).
- **Observed DEV GT Stats (50 images):**
  - Total non-crowd person boxes: `522`
  - Images with `>=5` persons `<40 px`: `50/50` (min=5, median=7.0, max=13)
  - Small persons `<32 px`: `298` boxes across `50/50` images (coverage=1.000, concentration=0.044)
- **Methodological Implication:** Because nearly every image is pre-enriched with dense small persons, `base_rate` (fraction of images with >=1 FN) on DEV/POOL will be much higher than uncurated wild traffic/street imagery, compressing random-vs-mining lift ceilings. All Yield@K and Lift@K comparisons must be interpreted relative to this enriched base rate.

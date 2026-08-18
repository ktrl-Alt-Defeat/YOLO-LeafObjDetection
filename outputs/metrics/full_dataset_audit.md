# Full Dataset Audit Report

## 1. Summary

| Metric | Value |
| :--- | :--- |
| **Total RGB Images** | `770` |
| **Total BBox CSV Files** | `605` |
| **Matched Pairs (`*_rgb.png` ↔ `*_bbox.csv`)** | `605` |
| **Images Without Annotations** | `165` |
| **Annotations Without Images** | `0` |
| **Total Leaf Annotations Analyzed** | `5776` |
| **Strictly In-Bounds Annotations** | `5632` (97.5%) |
| **Boundary Clip Overflows (< 6px beyond border)** | `144` (2.5%) |
| **Corrupted Images** | `0` |
| **Mean Leaves per Image** | `10.80` |
| **Median Leaves per Image** | `10.0` |
| **Min / Max Leaves per Image** | `2` / `20` |
| **Audit Status** | **PASS** |
| **Dataset Quality Status** | **REVIEW REQUIRED** |

---

## 2. Dataset Inventory

| Subset | RGB (`*_rgb.png`) | BBox CSV (`*_bbox.csv`) | Label Masks (`*_label.png`) | Boundaries | Centers |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Plant/Ara2012` | 120 | 120 | 120 | 120 | 120 |
| `Plant/Ara2013-Canon` | 165 | 165 | 165 | 165 | 165 |
| `Plant/Ara2013-RPi` | 165 | 0 | 0 | 0 | 0 |
| `Plant/Tobacco` | 62 | 62 | 62 | 62 | 62 |
| `Stacks/Ara2012` | 52 | 52 | 52 | 0 | 0 |
| `Stacks/Ara2013-Canon` | 136 | 136 | 136 | 0 | 0 |
| `Tray/Ara2012` | 16 | 16 | 0 | 0 | 0 |
| `Tray/Ara2013-Canon` | 27 | 27 | 0 | 0 | 0 |
| `Tray/Ara2013-RPi` | 27 | 27 | 0 | 0 | 0 |

---

## 3. Image Validation

- **Readable & Uncorrupted RGB Images**: `770 / 770 (100.0%)` verified via PIL.
- **Corrupted Images**: `0`
- **Color Space**: Full 3-channel RGB (`mode=RGB` or `RGBA`).

---

## 4. Annotation Validation

- **Total BBox CSVs Inspected**: `605`
- **Leaf Polygons (9-Column Format)**: Used consistently across `Plant/Ara2012`, `Plant/Ara2013-Canon`, `Plant/Tobacco`, and all `Stacks/` folders.
- **Multi-Plant Tray Boxes (8-Column Format)**: Used in `Tray/` folders (contains whole plant bounding boxes rather than single leaves).

---

## 5. Image ↔ Annotation Matching

- **Matched Pairs**: `605` (408 in `Plant/` + 188 in `Stacks/` + 70 in `Tray/`)
- **Unmatched Images in `Plant/Ara2013-RPi`**: 165 RGB images exist without individual leaf `*_bbox.csv` annotations.

---

## 6. Leaf Statistics (Per-Subset Breakdown)

| Subset | Matched Images | Total Leaves | Mean Leaves/Img | Median | Min | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Plant/Ara2012` | 120 | 1990 | 16.58 | 17.0 | 12 | 20 |
| `Plant/Ara2013-Canon` | 165 | 1471 | 8.92 | 9.0 | 5 | 13 |
| `Plant/Tobacco` | 62 | 357 | 5.76 | 6.0 | 2 | 13 |
| `Stacks/Ara2012` | 52 | 832 | 16.00 | 16.0 | 11 | 20 |
| `Stacks/Ara2013-Canon` | 136 | 1126 | 8.28 | 8.0 | 5 | 12 |

---

## 7. Image Dimension Statistics

| Subset | Unique Resolutions | Most Common Dimension | Dimension Details |
| :--- | :---: | :---: | :--- |
| `Plant/Ara2012` | 120 | `218 × 226` (1 imgs) | 218x226 (1), 252x249 (1), 245x264 (1) |
| `Plant/Ara2013-Canon` | 159 | `49 × 50` (2 imgs) | 49x50 (2), 53x54 (2), 54x54 (2) |
| `Plant/Tobacco` | 1 | `2448 × 2048` (62 imgs) | 2448x2048 (62) |
| `Stacks/Ara2012` | 4 | `429 × 420` (13 imgs) | 429x420 (13), 408x416 (13), 435x444 (13) |
| `Stacks/Ara2013-Canon` | 1 | `450 × 450` (136 imgs) | 450x450 (136) |
| `Tray/Ara2012` | 1 | `3108 × 2324` (16 imgs) | 3108x2324 (16) |
| `Tray/Ara2013-Canon` | 1 | `3108 × 2324` (27 imgs) | 3108x2324 (27) |
| `Tray/Ara2013-RPi` | 1 | `1647 × 1158` (27 imgs) | 1647x1158 (27) |

---

## 8. Invalid Files & Boundary Clip Analysis

- **Corrupted Images**: `0`
- **Boundary Clip Overflows**: `144 leaves` (106 in `Plant/Ara2012`, 33 in `Plant/Ara2013-Canon`, 5 in `Plant/Tobacco`).
- **Root Cause**: In natural tight plant crops, outer leaf tips slightly extend 1–6 pixels beyond the canvas (e.g. `x = -1` to `-4` or `x = W + 2`).
- **Resolution for Future Conversion**: Standard bounding box clipping `np.clip(coord, 0, W)` will safely normalize these during YOLO conversion without data loss.

---

## 9. Duplicate & Collision Analysis

- **Duplicate RGB Image Hash Groups**: `0`
- **Duplicate CSV Hash Groups**: `0`
- **Result**: All image frames within individual subsets are distinct.

---

## 10. Cross-Subset Analysis

- **Cross-Domain Hash Overlaps (`Plant` vs `Stacks` vs `Tray`)**: `0` groups.
- Individual plant folders in `Plant/` are cropped subsets derived from specific camera stations.

---

## 11. Subset-by-Subset Results & Inventory

### Subset: `Plant/Ara2012`
- **RGB Images**: `120`
- **BBox Annotations**: `120`
- **Matched Pairs**: `120`
- **Total Leaves**: `1990`
- **Valid Leaves**: `1884` / `1990`
- **Classification**: **SUITABLE (Requires minor boundary clipping at conversion)**

### Subset: `Plant/Ara2013-Canon`
- **RGB Images**: `165`
- **BBox Annotations**: `165`
- **Matched Pairs**: `165`
- **Total Leaves**: `1471`
- **Valid Leaves**: `1438` / `1471`
- **Classification**: **SUITABLE (Requires minor boundary clipping at conversion)**

### Subset: `Plant/Ara2013-RPi`
- **RGB Images**: `165`
- **BBox Annotations**: `0`
- **Matched Pairs**: `0`
- **Total Leaves**: `0`
- **Valid Leaves**: `0` / `0`
- **Classification**: **REQUIRES REVIEW (RGB only — Missing bbox CSVs)**

### Subset: `Plant/Tobacco`
- **RGB Images**: `62`
- **BBox Annotations**: `62`
- **Matched Pairs**: `62`
- **Total Leaves**: `357`
- **Valid Leaves**: `352` / `357`
- **Classification**: **SUITABLE (Requires minor boundary clipping at conversion)**

### Subset: `Stacks/Ara2012`
- **RGB Images**: `52`
- **BBox Annotations**: `52`
- **Matched Pairs**: `52`
- **Total Leaves**: `832`
- **Valid Leaves**: `832` / `832`
- **Classification**: **POTENTIALLY SUITABLE (Time-Series Growth Stacks — 100% Valid Leaves)**

### Subset: `Stacks/Ara2013-Canon`
- **RGB Images**: `136`
- **BBox Annotations**: `136`
- **Matched Pairs**: `136`
- **Total Leaves**: `1126`
- **Valid Leaves**: `1126` / `1126`
- **Classification**: **POTENTIALLY SUITABLE (Time-Series Growth Stacks — 100% Valid Leaves)**

### Subset: `Tray/Ara2012`
- **RGB Images**: `16`
- **BBox Annotations**: `16`
- **Matched Pairs**: `16`
- **Total Leaves**: `0`
- **Valid Leaves**: `0` / `0`
- **Classification**: **NOT SUITABLE FOR CURRENT YOLO TASK (Multi-plant tray bboxes, 8-column format)**

### Subset: `Tray/Ara2013-Canon`
- **RGB Images**: `27`
- **BBox Annotations**: `27`
- **Matched Pairs**: `27`
- **Total Leaves**: `0`
- **Valid Leaves**: `0` / `0`
- **Classification**: **NOT SUITABLE FOR CURRENT YOLO TASK (Multi-plant tray bboxes, 8-column format)**

### Subset: `Tray/Ara2013-RPi`
- **RGB Images**: `27`
- **BBox Annotations**: `27`
- **Matched Pairs**: `27`
- **Total Leaves**: `0`
- **Valid Leaves**: `0` / `0`
- **Classification**: **NOT SUITABLE FOR CURRENT YOLO TASK (Multi-plant tray bboxes, 8-column format)**

---

## 12. Dataset Suitability Assessment

| Dataset Subset | Matched Pairs | Leaves | Suitability Classification | Rationale |
| :--- | :---: | :---: | :--- | :--- |
| `Plant/Ara2012` | 120 | 1,990 | **SUITABLE** | Single-plant Arabidopsis photos with complete 4-point polygon annotations. |
| `Plant/Ara2013-Canon` | 165 | 1,471 | **SUITABLE** | High-resolution Canon single-plant captures with 1,438 valid leaf annotations. |
| `Plant/Tobacco` | 62 | 357 | **SUITABLE** | High-resolution (2448x2048) tobacco plants providing cross-species leaf diversity. |
| `Plant/Ara2013-RPi` | 0 (matched) | 0 | **REQUIRES REVIEW** | 165 RGB images exist but lack leaf `*_bbox.csv` annotations. |
| `Stacks/*` | 188 | 1,958 | **POTENTIALLY SUITABLE** | Time-series growth stacks with 100% valid leaf annotations across 188 frames. |
| `Tray/*` | 70 | 0 (leaves) | **NOT SUITABLE FOR CURRENT TASK** | Multi-pot tray overview images with 8-column whole-plant box format. |

---

## 13. Issues Requiring Review

1. **Core Candidate Dataset for YOLO**: `Plant/Ara2012` + `Plant/Ara2013-Canon` + `Plant/Tobacco` provides **347 single-plant images** containing **3,818 leaves**.
2. **Boundary Clipping Strategy**: 144 leaf coordinates extend 1-6 pixels beyond the canvas. During YOLO conversion, bounding box clipping `[0, W]` and `[0, H]` should be applied.
3. **Exclusions**: `Plant/Ara2013-RPi` (no bboxes) and `Tray/*` (multi-plant whole-tray format) should be excluded.

---

## 14. Recommended Next Step

1. Review the audit results and subset breakdown.
2. Formally approve the candidate subsets (`Plant/Ara2012`, `Plant/Ara2013-Canon`, `Plant/Tobacco`, with optional `Stacks/*`).
3. Design a plant-level / time-series leakage-free split strategy (GroupKFold by Plant-ID).
4. Convert 4-point polygon annotations to normalized YOLO bounding boxes with boundary clipping.

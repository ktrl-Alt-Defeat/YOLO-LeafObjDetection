# YOLO Dataset Build Report

## 1. Source Dataset

The ground-truth dataset was constructed exclusively from the three verified single-plant subsets in `data/Plant_Phenotyping_Datasets/`:
- **`Plant/Ara2012`**: 120 images (1,990 leaves)
- **`Plant/Ara2013-Canon`**: 165 images (1,471 leaves)
- **`Plant/Tobacco`**: 62 images (357 leaves)
- **Total Universe**: **347 single-plant images, 3,818 leaf annotations**.

---

## 2. Split Manifest

- **Manifest Source**: [`outputs/metrics/proposed_split_manifest.json`](file:///c:/cts/yolo11n/outputs/metrics/proposed_split_manifest.json)
- **Random Seed**: `42` (Deterministic, zero resharding)
- **Manifest Integrity**: 100% verified (347 unique image records, zero group collisions).

---

## 3. Images Copied

| Split | Target Directory | Image Count | Image % |
| :--- | :--- | :---: | :---: |
| **Train** | `data/yolo_leaf_dataset/images/train/` | `243` | `70.03%` |
| **Validation** | `data/yolo_leaf_dataset/images/val/` | `52` | `14.99%` |
| **Test** | `data/yolo_leaf_dataset/images/test/` | `52` | `14.99%` |
| **Total** | `data/yolo_leaf_dataset/images/` | **`347`** | **`100.0%`** |

---

## 4. Labels Generated

| Split | Target Directory | Label File Count | Annotation Row Count | Leaf % |
| :--- | :--- | :---: | :---: | :---: |
| **Train** | `data/yolo_leaf_dataset/labels/train/` | `243` | `2653` | `69.49%` |
| **Validation** | `data/yolo_leaf_dataset/labels/val/` | `52` | `584` | `15.30%` |
| **Test** | `data/yolo_leaf_dataset/labels/test/` | `52` | `581` | `15.22%` |
| **Total** | `data/yolo_leaf_dataset/labels/` | **`347`** | **`3818`** | **`100.0%`** |

---

## 5. Annotation Conversion

- **Polygon to AABB**: Derived axis-aligned bounding boxes $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$ from 4-point polygon annotations.
- **Normalization**: Normalized $[x_{\text{center}}, y_{\text{center}}, w, h]$ to $[0, 1]$ relative to native image dimensions.
- **Class Indexing**: Single class `0: 'leaf'` with 6 decimal places of precision.

---

## 6. Clamping Statistics

- **Total Annotations Converted**: `3818`
- **Annotations Requiring Clamping**: **`165`** (4.32%)
- **Annotations Strictly In-Bounds**: `3653` (95.68%)

### Subset Breakdown:
| Subset | Total Leaves | Leaves Clamped | Clamped % |
| :--- | :---: | :---: | :---: |
| `Ara2012` | `1990` | `118` | `5.93%` |
| `Ara2013-Canon` | `1471` | `41` | `2.79%` |
| `Tobacco` | `357` | `6` | `1.68%` |

---

## 7. Train Distribution

- **Images**: `243` (70.03%)
- **Leaves**: `2653` (69.49%)
- **Subsets Represented**: Ara2012 (84 imgs, 1,403 leaves), Ara2013-Canon (115 imgs, 1,003 leaves), Tobacco (44 imgs, 247 leaves).

---

## 8. Validation Distribution

- **Images**: `52` (14.99%)
- **Leaves**: `584` (15.30%)
- **Subsets Represented**: Ara2012 (18 imgs, 294 leaves), Ara2013-Canon (25 imgs, 239 leaves), Tobacco (9 imgs, 51 leaves).

---

## 9. Test Distribution

- **Images**: `52` (14.99%) (Strict holdout)
- **Leaves**: `581` (15.22%)
- **Subsets Represented**: Ara2012 (18 imgs, 293 leaves), Ara2013-Canon (25 imgs, 229 leaves), Tobacco (9 imgs, 59 leaves).

---

## 10. Integrity Checks

| Check Item | Status | Verified Result |
| :--- | :---: | :--- |
| **Dataset Directory Structure** | **PASS** | `images/` and `labels/` subdirectories created |
| **Image Count Verification** | **PASS** | Exactly 347 / 347 images copied |
| **Label File Count Verification** | **PASS** | Exactly 347 / 347 label files written |
| **Annotation Row Count Verification**| **PASS** | Exactly 3818 / 3,818 bounding boxes verified |
| **1-to-1 Image-Label Pairing** | **PASS** | 100% matched stems across train, val, and test |
| **Orphan Images / Labels** | **PASS** | 0 orphan images, 0 orphan labels |
| **YOLO Coordinate Range** | **PASS** | All $x_c, y_c, w, h \in (0, 1]$ |
| **Source Data Immutability** | **PASS** | Original dataset completely unchanged |

---

## 11. YAML Validation

- **YAML Path**: [`data/yolo_leaf_dataset/data.yaml`](file:///c:/cts/yolo11n/data/yolo_leaf_dataset/data.yaml)
- **Dataset Root**: `c:/cts/yolo11n/data/yolo_leaf_dataset`
- **Class Definition**: `nc: 1`, `names: {0: 'leaf'}`
- **Subdirectory Resolution**: `images/train`, `images/val`, `images/test` verified existent.

---

## 12. Errors

- **Conversion Errors**: `0`
- **Corrupt Files**: `0`
- **Missing Files**: `0`

---

## 13. Final Status

### Status: **DATASET BUILD STATUS: PASS**

The ground-truth YOLO11 dataset is built, validated, and ready for baseline evaluation with `checkpoints/yolo11x_leaf.pt`.

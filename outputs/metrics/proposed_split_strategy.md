# Proposed YOLO Dataset Split Strategy

## 1. Dataset Scope

The proposed split covers the **347 core candidate images** containing **3,818 leaf annotations** across the three verified single-plant subsets:

- **`Plant/Ara2012`**: 120 images (1,990 leaves)
- **`Plant/Ara2013-Canon`**: 165 images (1,471 leaves)
- **`Plant/Tobacco`**: 62 images (357 leaves)

> [!NOTE]
> **Exclusions**: `Plant/Ara2013-RPi` (0 bbox annotations) and `Tray/*` (multi-pot overview boxes) are excluded. `Stacks/*` (time-series growth sequences from 12 plants) is reserved for separate future evaluations to avoid temporal leakage.

---

## 2. Grouping Analysis

- **Specimen Independence**: Each image across `Ara2012` (`ara2012_plant001` to `120`), `Ara2013-Canon` (`ara2013_plant001` to `165`), and `Tobacco` (`tobacco_plant001` to `062`) represents a unique biological plant specimen snapshot.
- **Single Image Per Group**: There are exactly 347 unique plant IDs across the 347 images.

---

## 3. Leakage Analysis

- **Zero Specimen Leakage**: Because each image corresponds to a distinct plant specimen ID, assigning images to splits guarantees that no biological plant appears in more than one split.
- **Cross-Subset Independence**: `Ara2012`, `Ara2013-Canon`, and `Tobacco` represent distinct experimental setups, camera configurations, and plant species.

---

## 4. Proposed Split

| Split | Target Ratio | Actual Image Count | Actual Leaf Count | Image % | Leaf % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TRAIN** | 70% | `243` | `2653` | `70.03%` | `69.49%` |
| **VAL** | 15% | `52` | `584` | `14.99%` | `15.3%` |
| **TEST** | 15% | `52` | `581` | `14.99%` | `15.22%` |
| **TOTAL** | **100%** | **`347`** | **`3818`** | **`100.0%`** | **`100.0%`** |

---

## 5. Image Distribution

- **Train Set**: `243 single-plant images` (70.03%)
- **Validation Set**: `52 single-plant images` (14.99%)
- **Test Set**: `52 single-plant images` (14.99%) (strict holdout)

---

## 6. Leaf Distribution

- **Train Set**: `2653 leaves` (69.49%)
- **Validation Set**: `584 leaves` (15.3%)
- **Test Set**: `581 leaves` (15.22%)

---

## 7. Subset Distribution (Stratification Balance)

| Subset | Total Images (Leaves) | Train Imgs (Leaves) | Val Imgs (Leaves) | Test Imgs (Leaves) |
| :--- | :---: | :---: | :---: | :---: |
| `Ara2012` | 120 (1990) | 84 (1403) [70.0%] | 18 (294) [15.0%] | 18 (293) [15.0%] |
| `Ara2013-Canon` | 165 (1471) | 115 (1003) [69.7%] | 25 (239) [15.15%] | 25 (229) [15.15%] |
| `Tobacco` | 62 (357) | 44 (247) [70.97%] | 9 (51) [14.52%] | 9 (59) [14.52%] |

---

## 8. Group Integrity

- **Train $\cap$ Val**: `0 overlapping groups` (PASS)
- **Train $\cap$ Test**: `0 overlapping groups` (PASS)
- **Val $\cap$ Test**: `0 overlapping groups` (PASS)

---

## 9. Random Seed

- **Seed**: `42` (Deterministic, fully reproducible)

---

## 10. Test Set Policy

- The **52 Test images (581 leaves)** form a strict, untouched holdout evaluation benchmark.
- No test set images will be used for training, hyperparameter tuning, loss weight selection, or augmentation decisions.

---

## 11. Validation Results

| Check | Status | Details |
| :--- | :---: | :--- |
| **Every Core Image Included** | **PASS** | Exactly 347 / 347 images mapped |
| **Every BBox CSV Matched** | **PASS** | Exactly 347 / 347 annotations mapped |
| **No Duplicate Assignments** | **PASS** | All 347 image paths appear exactly once |
| **Zero Group Leakage** | **PASS** | Mutually exclusive train, val, and test partitions |
| **Leaf Count Accuracy** | **PASS** | Exactly 3818 / 3,818 leaves accounted for |

---

## 12. Recommendation

### Status: **APPROVED FOR DATASET CONSTRUCTION**

The proposed split manifest [`outputs/metrics/proposed_split_manifest.json`](file:///c:/cts/yolo11n/outputs/metrics/proposed_split_manifest.json) is validated and ready for execution in Module 2C (dataset directory creation, polygon-to-YOLO bounding box conversion with boundary clamping, and verification).

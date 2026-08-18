# Final YOLO Dataset Review Report

## 1. Dataset Summary

| Metric | Train | Validation | Test (Holdout) | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Single-Plant Images** | `243` (70.03%) | `52` (14.99%) | `52` (14.99%) | **`347`** |
| **YOLO Label Files** | `243` | `52` | `52` | **`347`** |
| **Leaf Bounding Boxes** | `2653` (69.49%) | `584` (15.30%) | `581` (15.22%) | **`3818`** |
| **Clamped Annotations** | `118` (Ara2012) | `41` (Ara2013-Canon) | `6` (Tobacco) | **`165`** |
| **Class Distribution** | Class 0: `leaf` | Class 0: `leaf` | Class 0: `leaf` | **1 Class (`leaf`)** |

---

## 2. Manifest Consistency

- **Manifest File**: [`outputs/metrics/proposed_split_manifest.json`](file:///c:/cts/yolo11n/outputs/metrics/proposed_split_manifest.json)
- **Records Checked**: `347` / 347
- **Manifest Mismatches**: **`0`** (PASS)
- All 347 source images and annotations map 1-to-1 to their designated target split directories with zero alterations.

---

## 3. Image Hash Verification

- **SHA-256 Bitwise Hashes Checked**: `347` image pairs
- **Hash Mismatches**: **`0`** (PASS)
- Every target image in `data/yolo_leaf_dataset/images/` is a bitwise identical clone of its source counterpart.

---

## 4. Label Syntax Verification

- **Total Label Files Audited**: `347` files
- **Total Annotation Rows Audited**: `3818` rows
- **Invalid Syntax Lines**: **`0`** (PASS)
- **Out-of-Bounds Normalizations**: **`0`** (PASS)
- 100% of rows strictly conform to `0 <x_center> <y_center> <width> <height>` with coordinates $\in (0, 1]$.

---

## 5. Image-Label Pairing

- **Orphan Images**: `0`
- **Orphan Labels**: `0`
- **Status**: **PASS** (100% bijective stem correspondence across all splits).

---

## 6. Annotation Count Reconciliation

| Data Source | Train Rows | Val Rows | Test Rows | Total Rows | Agreement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Split Manifest** | `2,653` | `584` | `581` | `3,818` | **MATCH** |
| **Build Report** | `2,653` | `584` | `581` | `3,818` | **MATCH** |
| **Actual Generated Files** | `2653` | `584` | `581` | `3818` | **MATCH** |

---

## 7. Clamping Verification

- **Total Clamped Annotations**: **`165`**
- **Validation**: All 165 clamped annotations form valid, non-zero area bounding boxes strictly within $[0, 1]$ normalized range without negative values or edge overflow.

---

## 8. Reverse Geometry Verification

- **Boxes Evaluated**: `3818` / 3,818
- **Maximum Reconstruction Error**: **`0.001736 pixels`**
- **Tolerance**: $< 0.5$ pixels
- **Status**: **PASS** (Reconstructed pixel bounding boxes match source clamped bounding boxes with sub-millipixel floating-point fidelity).

---

## 9. Visual Ground-Truth Review

15 representative images rendered exclusively from generated YOLO labels to [`outputs/visualizations/final_yolo_dataset_review/`](file:///c:/cts/yolo11n/outputs/visualizations/final_yolo_dataset_review/):

| Sample | Split | Subset | Description | Leaves |
| :--- | :---: | :--- | :--- | :---: |
| `review_sample_01_train_ara2012.png` | `TRAIN` | `Ara2012` | Dense Multi-Leaf | `19` |
| `review_sample_02_train_ara2012.png` | `TRAIN` | `Ara2012` | Interior Leaves | `16` |
| `review_sample_03_train_ara2012.png` | `TRAIN` | `Ara2012` | Clamped Boundary Leaf | `14` |
| `review_sample_04_val_ara2012.png` | `VAL` | `Ara2012` | Validation Partition | `14` |
| `review_sample_05_test_ara2012.png` | `TEST` | `Ara2012` | Test Holdout Partition | `15` |
| `review_sample_06_train_ara2013.png` | `TRAIN` | `Ara2013-Canon` | Normal Rosette | `6` |
| `review_sample_07_train_ara2013.png` | `TRAIN` | `Ara2013-Canon` | Dense Foliage | `6` |
| `review_sample_08_train_ara2013.png` | `TRAIN` | `Ara2013-Canon` | Clamped Boundary Leaf | `9` |
| `review_sample_09_val_ara2013.png` | `VAL` | `Ara2013-Canon` | Validation Partition | `7` |
| `review_sample_10_test_ara2013.png` | `TEST` | `Ara2013-Canon` | Test Holdout Partition | `12` |
| `review_sample_11_train_tobacco.png` | `TRAIN` | `Tobacco` | Young Tobacco Plant | `4` |
| `review_sample_12_train_tobacco.png` | `TRAIN` | `Tobacco` | High-Res Canopy (2448x2048) | `2` |
| `review_sample_13_train_tobacco.png` | `TRAIN` | `Tobacco` | Large Clamped Leaf | `7` |
| `review_sample_14_val_tobacco.png` | `VAL` | `Tobacco` | Validation High-Res Leaf | `6` |
| `review_sample_15_test_tobacco.png` | `TEST` | `Tobacco` | Test Holdout High-Res Leaf | `6` |

---

## 10. Split Leakage Check

- **Train $\cap$ Val**: `0` images (PASS)
- **Train $\cap$ Test**: `0` images (PASS)
- **Val $\cap$ Test**: `0` images (PASS)
- **Group / Specimen Collisions**: **`0`** (PASS)

---

## 11. Test Set Policy

- The **52 Test images (581 leaves)** form an untouched, frozen holdout benchmark.
- Under no circumstances will test partition samples be used for loss optimization, hyperparameter exploration, augmentation tuning, or model selection.

---

## 12. YAML Validation

- **Config Path**: [`data/yolo_leaf_dataset/data.yaml`](file:///c:/cts/yolo11n/data/yolo_leaf_dataset/data.yaml)
- **Class Count (`nc`)**: `1`
- **Class Names**: `{0: 'leaf'}`
- **Path Resolution**: Verified existent `images/train`, `images/val`, `images/test`.
- **Status**: **PASS**

---

## 13. Source Dataset Integrity

- **Source Directory**: `data/Plant_Phenotyping_Datasets/`
- **File Count & Timestamp State**: **UNCHANGED**
- **Status**: **PASS**

---

## 14. Issues Found

- **Issues / Anomalies Detected**: **`0 (Zero)`**

---

## 15. Final Recommendation

### Final Dataset Status: **PASS**

The generated dataset `data/yolo_leaf_dataset/` satisfies all structural, cryptographic, geometric, syntax, and visual criteria. It is certified ready for **Module 3: Pretrained YOLO11x Baseline Evaluation** on the untouched test holdout.

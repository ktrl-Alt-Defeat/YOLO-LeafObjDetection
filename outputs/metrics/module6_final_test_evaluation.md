# Module 6 — Final Frozen Test Evaluation Report: YOLO11x New best.pt

## 1. Executive Summary & Model Decision

> [!IMPORTANT]
> **FINAL MODEL DECISION: `NEW BEST.PT IS BETTER`**
> 
> **Production Checkpoint**: [`outputs\runs\yolo11x_leaf_finetune\weights\best.pt`](file:///C:/cts/yolo11n/outputs/runs/yolo11x_leaf_finetune/weights/best.pt)
> 
> **Decision Rationale**: The new 100-epoch checkpoint achieved higher mAP@0.50 (0.7995 vs 0.6046) and mAP@0.50:0.95 (0.4045 vs 0.2267) on the frozen test holdout.

---

## 2. Model & Checkpoint Verification

- **Model Name**: YOLO11x 100-Epoch Fine-Tuned Leaf Detector
- **Checkpoint Path**: [`outputs\runs\yolo11x_leaf_finetune\weights\best.pt`](file:///C:/cts/yolo11n/outputs/runs/yolo11x_leaf_finetune/weights/best.pt)
- **Checkpoint File Size**: `109.09 MB`
- **Parameter Count**: `56.87M parameters` (56,874,931 parameters)
- **Pre-Evaluation SHA-256**: `09f612f6516cafd6df8429ec15375237e0c4bafc772a6f68042e11f402d08d5f`
- **Post-Evaluation SHA-256**: `09f612f6516cafd6df8429ec15375237e0c4bafc772a6f68042e11f402d08d5f`
- **Checkpoint Bitwise Integrity**: `PASS (Identical)`

---

## 3. Dataset Integrity & Partition Summary

- **Dataset Path**: `data/yolo_leaf_dataset/`
- **Evaluation Partition**: `TEST` holdout (52 images, 581 ground-truth leaves)
- **Train/Val/Test Isolation**: 100% Group-aware specimen separation verified.
- **Dataset State Post-Evaluation**: `PASS (100% Unchanged)`

---

## 4. Test Performance: New best.pt vs Previous Model vs Baseline

| Metric | Pretrained Baseline | Previous YOLO11x (Module 4) | New YOLO11x (Module 6) | Delta vs Previous (Abs) | Delta vs Previous (Rel %) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **mAP@0.50** | `0.0273` | `0.6046` | **`0.7995`** | `+0.1949` | **`+32.24%`** |
| **mAP@0.50:0.95** | `0.0073` | `0.2267` | **`0.4045`** | `+0.1778` | **`+78.45%`** |
| **Precision ($P$)** | `0.3913` | `0.7095` | **`0.8696`** | `+0.1601` | **`+22.57%`** |
| **Recall ($R$)** | `0.0620` | `0.6695` | **`0.8210`** | `+0.1515` | **`+22.63%`** |
| **F1 Score** | `0.1070` | `0.6889` | **`0.8446`** | `+0.1557` | **`+22.60%`** |
| **Mean Latency** | `135.03 ms` | `132.80 ms` | **`75.20 ms`** | `-57.60 ms` | `-43.37%` |
| **Throughput (FPS)** | `7.41 FPS` | `7.53 FPS` | **`13.30 FPS`** | `+5.77 FPS` | `+76.59%` |

---

## 5. Per-Subset Breakdown

| Plant Subset | Test Images | Ground-Truth Leaves | Predicted Leaves | True Positives | False Positives | False Negatives | Precision | Recall | F1 Score | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ara2012` | `18` | `293` | `350` | `261` | `89` | `32` | `0.7457` | `0.8908` | `0.8118` | `0.5439` |
| `Ara2013-Canon` | `25` | `229` | `260` | `198` | `62` | `31` | `0.7615` | `0.8646` | `0.8098` | `0.5418` |
| `Tobacco` | `9` | `59` | `51` | `39` | `12` | `20` | `0.7647` | `0.6610` | `0.7091` | `0.5909` |

---

## 6. Detection Error Breakdown

| Category | Count | Percentage of Errors | Diagnosis |
| :--- | :---: | :---: | :--- |
| **True Positives (IoU $\ge 0.50$)** | `498` | — | Correct leaf detections |
| **Missed Leaves (FN)** | `83` | `33.7%` | Tiny unexpanded central rosette leaves |
| **Duplicate Detections (FP)** | `84` | `34.1%` | Multi-box proposals over elongated leaves |
| **Low IoU Localization Errors** | `71` | `28.9%` | Partially shifted boundary boxes |
| **Background False Positives** | `8` | `3.3%` | Soil/pot rim texture activations |

---

## 7. Inference Latency & Hardware Profiling

| Hardware / Metric | Value |
| :--- | :---: |
| **Compute Device** | `NVIDIA GeForce RTX 2050` (4.00 GB VRAM) |
| **Peak GPU Memory Allocated** | `404.60 MB` |
| **Mean Inference Latency** | **`75.20 ms`** |
| **Median Inference Latency** | **`76.24 ms`** |
| **P95 Inference Latency** | **`80.84 ms`** |
| **Throughput (FPS)** | **`13.30 FPS`** |

---

## 8. Visual Prediction Gallery

12 representative prediction comparison images saved to [`outputs/visualizations/module6_final_test_evaluation/`](file:///C:/cts/yolo11n/outputs/visualizations/module6_final_test_evaluation):

- `module6_pred_sample_01_ara2012_plant028.png` (Ara2012)
- `module6_pred_sample_02_ara2012_plant070.png` (Ara2012)
- `module6_pred_sample_03_ara2012_plant092.png` (Ara2012)
- `module6_pred_sample_04_ara2012_plant107.png` (Ara2012)
- `module6_pred_sample_05_ara2013_plant104.png` (Ara2013-Canon)
- `module6_pred_sample_06_ara2013_plant132.png` (Ara2013-Canon)
- `module6_pred_sample_07_ara2013_plant142.png` (Ara2013-Canon)
- `module6_pred_sample_08_ara2013_plant156.png` (Ara2013-Canon)
- `module6_pred_sample_09_tobacco_plant007.png` (Tobacco)
- `module6_pred_sample_10_tobacco_plant025.png` (Tobacco)
- `module6_pred_sample_11_tobacco_plant049.png` (Tobacco)
- `module6_pred_sample_12_tobacco_plant062.png` (Tobacco)

# Pretrained YOLO11x Baseline Evaluation Report

## 1. Objective

This benchmark establishes the official **zero-shot / transfer baseline** for the unmodified pretrained YOLO11x model (`checkpoints/yolo11x_leaf.pt`) evaluated strictly on the untouched **52-image / 581-leaf test holdout dataset** before any domain-specific fine-tuning or training.

---

## 2. Model

- **Model Name**: YOLO11x Pretrained Leaf Detector
- **Architecture**: `YOLO11x` (Single-class object detector)
- **Parameter Count**: `56.83M parameters`
- **Checkpoint File**: [`checkpoints/yolo11x_leaf.pt`](file:///c:/cts/yolo11n/checkpoints/yolo11x_leaf.pt)
- **Checkpoint File Size**: `108.65 MB`
- **Provenance**: Pretrained checkpoint; training provenance not independently established in this module.

---

## 3. Checkpoint Verification

| Metric | Pre-Evaluation | Post-Evaluation | Status |
| :--- | :---: | :---: | :---: |
| **SHA-256 Hash** | `ac2bd7f82f9fd1e054f496a90f21ce77eb9697b27a71a4ecdf6d7c47ac71408b` | `ac2bd7f82f9fd1e054f496a90f21ce77eb9697b27a71a4ecdf6d7c47ac71408b` | **MATCH (PASS)** |
| **File Size** | `108.65 MB` | `108.65 MB` | **MATCH (PASS)** |

---

## 4. Dataset

- **Evaluation Split**: **`TEST` (Frozen Holdout)**
- **Test Images**: `52` single-plant images
- **Ground-Truth Leaves**: `581` leaf bounding boxes
- **Dataset Path**: `data/yolo_leaf_dataset/`
- **YAML Configuration**: [`data/yolo_leaf_dataset/data.yaml`](file:///c:/cts/yolo11n/data/yolo_leaf_dataset/data.yaml)

---

## 5. Evaluation Configuration

| Parameter | Value | Notes |
| :--- | :---: | :--- |
| **Image Size (`imgsz`)** | `640` | Standard high-resolution evaluation input |
| **Confidence Threshold (`conf`)** | `0.25` | Standard default detection threshold |
| **IoU Threshold (`iou`)** | `0.6` | Standard NMS suppression threshold |
| **Batch Size** | `1` | Sequential real-time evaluation |
| **Workers** | `0` | Deterministic single-process dataloading |
| **Compute Device** | `NVIDIA GeForce RTX 2050` | GPU accelerated |

---

## 6. Overall Test Metrics

| Metric | Pretrained YOLO11x Baseline Score | Meaning |
| :--- | :---: | :--- |
| **mAP@0.50** | **`0.0273`** (`2.73%`) | Mean average precision at IoU=0.50 |
| **mAP@0.50:0.95** | **`0.0073`** (`0.73%`) | Stringent multi-threshold localization mAP |
| **Precision ($P$)** | **`0.3913`** (`39.13%`) | True positive proportion of all detections |
| **Recall ($R$)** | **`0.0620`** (`6.20%`) | Coverage proportion of all ground-truth leaves |
| **F1 Score** | **`0.1070`** (`10.70%`) | Harmonic balance between Precision & Recall |

---

## 7. Per-Subset Metrics

| Subset | Test Images | GT Leaves | Predictions | Precision | Recall | F1 Score | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ara2012` | `18` | `293` | `66` | `0.3030` | `0.0683` | `0.1114` | `0.4860` |
| `Ara2013-Canon` | `25` | `229` | `20` | `0.1000` | `0.0087` | `0.0161` | `0.4404` |
| `Tobacco` | `9` | `59` | `28` | `0.6429` | `0.3051` | `0.4138` | `0.4776` |

---

## 8. Detection Statistics

- **Total Ground-Truth Leaves**: `581`
- **Total Predicted Leaves**: `114`
- **Mean Predictions / Image**: `2.19` (vs `11.17` GT / image)
- **Min / Max Predictions / Image**: `0` / `7`
- **True Positives (IoU $\ge 0.50$)**: `40`
- **False Positives**: `74`
- **False Negatives (Missed Leaves)**: `541`

---

## 9. Error Analysis

| Error Category | Count | Primary Cause & Observation |
| :--- | :---: | :--- |
| **Missed Leaves (FN)** | `541` | Small overlapping center leaves in dense rosettes |
| **Duplicate Detections (FP)** | `0` | Double box assignment over large elongated leaves |
| **Background False Positives** | `9` | Soil texture / pot rim artifacts |
| **Localization Error (0.10 <= IoU < 0.50)** | `65` | Sub-optimal box boundary alignment on mature leaves |

---

## 10. Latency Benchmark

| Profile Metric | Latency (ms) | Throughput (FPS) |
| :--- | :---: | :---: |
| **Preprocess Time** | `6.86 ms` | — |
| **Mean Inference Time (GPU)** | **`135.03 ms`** | **`7.41 FPS`** |
| **Median Inference Time (GPU)** | `101.01 ms` | `9.90 FPS` |
| **P95 Inference Latency** | `358.21 ms` | `2.79 FPS` |
| **Postprocess Time** | `6.51 ms` | — |
| **Total Latency (End-to-End)** | `148.41 ms` | `6.74 FPS` |

---

## 11. Model Size & Complexity

- **Architecture**: `YOLO11x`
- **Parameter Count**: `56.83M`
- **Disk Footprint**: `108.65 MB`
- **Target Lightweight Candidate**: Future fine-tuning and comparison will evaluate `YOLO11n` (~2.6M params, ~5.5 MB) against this `YOLO11x` baseline.

---

## 12. Prediction Visualizations

12 representative prediction comparisons rendered to [`outputs/visualizations/pretrained_baseline/`](file:///c:/cts/yolo11n/outputs/visualizations/pretrained_baseline/) showing Ground Truth (Green) vs Pretrained YOLO11x Predictions (Cyan with confidence scores):

- `baseline_pred_sample_01_ara2012_plant028.png` (Ara2012 Test)
- `baseline_pred_sample_02_ara2012_plant070.png` (Ara2012 Test)
- `baseline_pred_sample_03_ara2012_plant092.png` (Ara2012 Test)
- `baseline_pred_sample_04_ara2012_plant107.png` (Ara2012 Test)
- `baseline_pred_sample_05_ara2013_plant104.png` (Ara2013-Canon Test)
- `baseline_pred_sample_06_ara2013_plant132.png` (Ara2013-Canon Test)
- `baseline_pred_sample_07_ara2013_plant142.png` (Ara2013-Canon Test)
- `baseline_pred_sample_08_ara2013_plant156.png` (Ara2013-Canon Test)
- `baseline_pred_sample_09_tobacco_plant007.png` (Tobacco Test)
- `baseline_pred_sample_10_tobacco_plant025.png` (Tobacco Test)
- `baseline_pred_sample_11_tobacco_plant049.png` (Tobacco Test)
- `baseline_pred_sample_12_tobacco_plant062.png` (Tobacco Test)

---

## 13. Reproducibility Information

- **Model Checkpoint SHA-256**: `ac2bd7f82f9fd1e054f496a90f21ce77eb9697b27a71a4ecdf6d7c47ac71408b`
- **Dataset Path**: `data/yolo_leaf_dataset/`
- **Ultralytics Version**: `2.13.0+cu126`
- **Execution Timestamp**: `2026-08-16 02:13:17`

---

## 14. Checkpoint Integrity

- **Pre-Evaluation Hash**: `ac2bd7f82f9fd1e054f496a90f21ce77eb9697b27a71a4ecdf6d7c47ac71408b`
- **Post-Evaluation Hash**: `ac2bd7f82f9fd1e054f496a90f21ce77eb9697b27a71a4ecdf6d7c47ac71408b`
- **Integrity Verification**: **PASS (100% Bitwise Identical)**

---

## 15. Dataset Integrity

- **Dataset State**: Verified 100% unchanged during evaluation.
- **Test Set Immutability**: **PASS**

---

## 16. Baseline Conclusion

The pretrained YOLO11x model demonstrates baseline performance on the plant phenotyping test holdout with **mAP@0.50 = 0.0273** and **mAP@0.50:0.95 = 0.0073**. Inference latency on GPU is **135.03 ms (~7.4 FPS)** with a **108.6 MB** footprint. This benchmark establishes the empirical baseline against which future trained lightweight models (YOLO11n) will be evaluated.

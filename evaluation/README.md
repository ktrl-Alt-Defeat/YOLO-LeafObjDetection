# YOLO11n Evaluation & Validation Documentation

## Purpose of this Directory
The `evaluation/` directory houses the evaluation logic, performance benchmarking routines, and metric analysis tools used to quantify the accuracy and robustness of the **YOLO11n** leaf detector.

---

## Core Detection Metrics

Evaluating object detection models requires measuring both **classification accuracy** (identifying the object as a leaf) and **localization precision** (predicting tight bounding boxes around the leaf).

```
          Area of Overlap (Predicted Box ∩ Ground Truth Box)
IoU = ───────────────────────────────────────────────────────────
          Area of Union (Predicted Box ∪ Ground Truth Box)
```

### Metrics Computed:
1. **Intersection over Union (IoU)**:
   - Measures spatial overlap between predicted and ground-truth bounding boxes.
2. **mAP@50 (Mean Average Precision at IoU = 0.50)**:
   - Evaluates detection performance when predictions with $\ge 50\%$ IoU overlap are considered true positives.
3. **mAP@50-95 (COCO Primary Benchmark)**:
   - Averages mAP across 10 IoU thresholds from 0.50 to 0.95 with a step size of 0.05.
   - Rigorously penalizes loose or misaligned bounding boxes, ensuring tight leaf crops for downstream classification.
4. **Precision**:
   - Fraction of detected bounding boxes that genuinely contain a leaf: $\frac{TP}{TP + FP}$.
5. **Recall**:
   - Fraction of all ground-truth leaves successfully detected: $\frac{TP}{TP + FN}$.

---

## Directory Contents

| File | Description |
| :--- | :--- |
| [`evaluate.py`](file:///c:/cts/yolo11n/evaluation/evaluate.py) | Evaluation entrypoint script for test and validation splits |
| `README.md` | Metric definitions, mathematical formulation, and evaluation workflows |

---

## Output Destinations
- PR Curves, F1 Curves, Confusion Matrices: `outputs/metrics/`
- Qualitative prediction plots: `outputs/visualizations/`

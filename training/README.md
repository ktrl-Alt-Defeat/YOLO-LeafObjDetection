# YOLO11n Training Pipeline Documentation

## Purpose of this Directory
The `training/` directory encapsulates all scripts, hyperparameter configurations, and operational workflows for fine-tuning the **YOLO11n** leaf detection model.

---

## Strict Project Control Policy — Mandatory Notice

> [!IMPORTANT]
> **TRAINING EXECUTION REQUIRES EXPLICIT USER APPROVAL.**
> Automated or unprompted training (`model.train()`, `yolo train`, etc.) is **strictly prohibited**.
> In Module 4, the training script will prepare and present the exact command for the project owner to execute manually.

---

## Directory Contents

| File | Description |
| :--- | :--- |
| [`train.py`](file:///c:/cts/yolo11n/training/train.py) | Training execution script with CLI argument parsing and safety guard |
| [`config.yaml`](file:///c:/cts/yolo11n/training/config.yaml) | Training hyperparameters, learning rates, loss weights, and augmentations |
| `README.md` | This architectural and procedural documentation file |

---

## Loss Components & Optimization Strategy

YOLO11 optimizes a composite multi-task loss function tailored for anchor-free bounding box regression:

1. **Bounding Box Loss ($\mathcal{L}_{\text{box}}$)**:
   - Utilizes **Complete IoU (CIoU)** loss.
   - Measures overlap area, aspect ratio consistency, and normalized center distance between predicted and ground-truth bounding boxes.
2. **Distribution Focal Loss ($\mathcal{L}_{\text{dfl}}$)**:
   - Refines continuous bounding box coordinate distributions around object edges, improving boundary precision on occluded or overlapping leaves.
3. **Classification Loss ($\mathcal{L}_{\text{cls}}$)**:
   - Uses **Binary Cross-Entropy (BCE)** with sigmoid focal weighting for class prediction.

$$\mathcal{L}_{\text{total}} = \lambda_{\text{box}} \mathcal{L}_{\text{box}} + \lambda_{\text{dfl}} \mathcal{L}_{\text{dfl}} + \lambda_{\text{cls}} \mathcal{L}_{\text{cls}}$$

---

## Data Augmentations for Real-World RGB Leaf Imagery

Because leaf images captured in field conditions feature variable sunlight, shadows, leaf orientations, and occlusion, the augmentation pipeline includes:

- **HSV Color Jitter**: Simulates variable sunlight intensity (Value) and camera white balance (Hue/Saturation).
- **Random Rotations ($\pm 15^\circ$)**: Accounts for natural leaf orientation angles on branches.
- **Mosaic Augmentation (4-image composition)**: Exposes the model to varied leaf scales, edge cutoffs, and background clutter within single training batches.
- **Horizontal Flips**: Symmetrical invariance without altering botanical features.

---

## Training Outputs

Once manually executed in Module 4, training artifacts will be saved to:
- Model Weights: `outputs/runs/leaf_detection_yolo11n/weights/best.pt` & `last.pt`
- Training Curves: `outputs/metrics/results.png` (loss curves, mAP progression)
- Confusion Matrix: `outputs/metrics/confusion_matrix.png`

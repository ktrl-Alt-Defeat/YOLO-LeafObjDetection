# YOLO11n Model Architecture & Overview

## Purpose of this Directory
The `models/` directory documents the model architecture, configuration specifications, and structural characteristics of the **YOLO11n** (Nano) leaf detection network.

---

## YOLO11n Architectural Highlights

YOLO11n is the nano-scale variant of Ultralytics YOLO11, engineered specifically for high-speed edge devices, low computational footprints, and real-time bounding box regression.

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT IMAGE (RGB 640x640)                │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                     BACKBONE NETWORK                        │
│   • Conv + C3k2 Blocks (Enhanced Cross-Stage Partial)       │
│   • Spatial Pyramid Pooling Fast (SPPF)                     │
│   • Multi-scale feature extraction (P3, P4, P5)             │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                   NECK (PAN-FPN ARCHITECTURE)               │
│   • Top-down and bottom-up feature pyramid fusion           │
│   • Multi-resolution context aggregation                    │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                  DECOUPLED DETECTION HEAD                   │
│   • Anchor-free bounding box regression branch              │
│   • Class classification branch                             │
│   • TaskAlignedAssigner for optimal loss calculation        │
└─────────────────────────────────────────────────────────────┘
```

### Key Architectural Characteristics
1. **Lightweight Parameter Footprint**: ~2.6M parameters (~6.5 GFLOPs at 640x640), making it ideal for low-latency edge inference.
2. **C3k2 Blocks**: Improved CSP (Cross Stage Partial) blocks utilizing flexible kernel combinations for enhanced gradient flow and representational capacity without increasing computational complexity.
3. **SPPF (Spatial Pyramid Pooling - Fast)**: Pools features at variable receptive fields to capture both small and large leaves without spatial distortion.
4. **Decoupled Head**: Separates classification and bounding-box regression loss, speeding up convergence and improving localization accuracy.

---

## Detection vs. Classification (YOLO11n vs. EfficientNetV2-S)

| Aspect | YOLO11n (This Project) | EfficientNetV2-S (Separate Project) |
| :--- | :--- | :--- |
| **Task** | Object Detection (Localization + Bounding Box) | Fine-Grained Image Classification |
| **Output** | `[class_id, x_center, y_center, width, height, conf]` | Class probability vector (38 classes) |
| **Pipeline Role** | **Upstream ROI Extractor**: Finds leaf in raw image and crops it | **Downstream Diagnostic**: Classifies disease condition from cropped leaf |
| **Input Format** | Full RGB Camera scene (variable backgrounds) | Normalized cropped leaf RGB patch |

---

## Checkpoint Policy
- Pretrained weights (`yolo11n.pt`) are **NOT** downloaded automatically in Module 1.
- In Module 3 (Model Preparation), pretrained weights will be staged under user control.
- Checkpoints produced during manual training will reside in `checkpoints/` and `outputs/runs/`.

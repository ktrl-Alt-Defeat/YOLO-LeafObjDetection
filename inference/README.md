# YOLO11n Real-Time Inference & Leaf Crop Pipeline

## Purpose of this Directory
The `inference/` directory manages real-time inference execution, batch prediction pipelines, and region-of-interest (ROI) crop extraction from detected leaf bounding boxes.

---

## Two-Stage Agricultural Vision Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Stage 1: YOLO11n                         │
│   • Input: Full-scene RGB camera photo                      │
│   • Task: Locate leaves under natural lighting & clutter    │
│   • Output: Normalized bounding boxes [x, y, w, h]          │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                 Crop & Extraction Pipeline                  │
│   • Isolate bounding box region [x_min:x_max, y_min:y_max]  │
│   • Apply optional margin/padding to preserve leaf borders  │
│   • Normalize resolution for classifier input               │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│             Stage 2: Downstream Classifier                  │
│   • (Separate model, e.g. EfficientNetV2-S)                 │
│   • Task: 38-class plant disease classification             │
│   • Output: Plant pathology & diagnosis                     │
└─────────────────────────────────────────────────────────────┘
```

---

## Directory Contents

| File | Description |
| :--- | :--- |
| [`predict.py`](file:///c:/cts/yolo11n/inference/predict.py) | Inference script supporting single images, directories, and webcam streams |
| `README.md` | Pipeline architecture, ROI cropping mechanics, and deployment notes |

---

## Output Destinations
- Visualized bounding box images: `outputs/predictions/`
- Extracted leaf crops for downstream classification: `outputs/predictions/crops/`

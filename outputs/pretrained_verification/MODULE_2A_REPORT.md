============================================================
MODULE 2A — PRETRAINED MODEL VERIFICATION
============================================================

Checkpoint:
    C:\cts\yolo11n\checkpoints\yolo11x_leaf.pt

Checkpoint Exists:
    PASS

Checkpoint Integrity:
    PASS

Task:
    detect

Architecture:
    DetectionModel (~56.83M parameters)

Classes:
    1

Class Mapping:
    {"0": "leaf"}

Device:
    cuda:0

GPU:
    NVIDIA GeForce RTX 2050 (4.00 GB VRAM)

Model Loading:
    PASS

Inference:
    PASS (8 real leaf images processed at imgsz=640)

Visualization:
    PASS (8 annotated prediction images saved to outputs/visualizations/pretrained_leaf_detection/)

Benchmark:
    PASS (Mean: 85.79 ms | Median: 85.69 ms | P95: 87.80 ms | ~11.7 FPS | Peak VRAM: 390.64 MB)

Training Executed:
    NO

Model Weights Modified:
    NO

Dataset Modified:
    NO

============================================================
MODULE 2A STATUS:
    PASSED
============================================================

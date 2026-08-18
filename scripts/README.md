# Utility Scripts & Diagnostics

## Purpose of this Directory
The `scripts/` directory provides standalone diagnostic tools, data audit utilities, verification scripts, data split utilities, dataset builders, quality assurance reviewers, baseline evaluators, training entrypoints, final model evaluators, real-time camera scanners, and production suitability auditors.

---

## Available Scripts

| Script | Purpose | Execution Command |
| :--- | :--- | :--- |
| [`verify_environment.py`](file:///c:/cts/yolo11n/scripts/verify_environment.py) | Verifies Python, PyTorch, CUDA, GPU, and Ultralytics YOLO availability | `python scripts/verify_environment.py` |
| [`verify_pretrained_model.py`](file:///c:/cts/yolo11n/scripts/verify_pretrained_model.py) | Inspects `checkpoints/yolo11x_leaf.pt`, verifies SHA-256 integrity, runs baseline inference, and benchmarks latency/VRAM | `python scripts/verify_pretrained_model.py` |
| [`validate_single_annotation.py`](file:///c:/cts/yolo11n/scripts/validate_single_annotation.py) | Visually validates 4-point leaf polygon annotations and derived axis-aligned bounding boxes | `python scripts/validate_single_annotation.py` |
| [`audit_full_dataset.py`](file:///c:/cts/yolo11n/scripts/audit_full_dataset.py) | Comprehensive read-only audit of `data/Plant_Phenotyping_Datasets/` (inventory, matching, dimensions, leaf counts, suitability) | `python scripts/audit_full_dataset.py` |
| [`forensic_audit_invalid_annotations.py`](file:///c:/cts/yolo11n/scripts/forensic_audit_invalid_annotations.py) | Deep forensic analysis of coordinate boundary overflows and visual validation of uncorrected boxes | `python scripts/forensic_audit_invalid_annotations.py` |
| [`reconcile_audits.py`](file:///c:/cts/yolo11n/scripts/reconcile_audits.py) | Mathematical reconciliation between Full Dataset Audit and Forensic Audit counts | `python scripts/reconcile_audits.py` |
| [`design_data_split.py`](file:///c:/cts/yolo11n/scripts/design_data_split.py) | Designs and validates the leak-free, group-aware, stratified 70/15/15 split manifest | `python scripts/design_data_split.py` |
| [`build_yolo_dataset.py`](file:///c:/cts/yolo11n/scripts/build_yolo_dataset.py) | Builds, converts, clamps, normalizes, and validates the ground-truth YOLO leaf dataset | `python scripts/build_yolo_dataset.py` |
| [`review_yolo_dataset.py`](file:///c:/cts/yolo11n/scripts/review_yolo_dataset.py) | Final review (hashes, reverse geometry, syntax, leakage, pairing, visual audit) | `python scripts/review_yolo_dataset.py` |
| [`evaluate_pretrained_baseline.py`](file:///c:/cts/yolo11n/scripts/evaluate_pretrained_baseline.py) | Official zero-shot baseline evaluation of YOLO11x on the frozen test holdout | `python scripts/evaluate_pretrained_baseline.py` |
| [`train_yolo11x_leaf.py`](file:///c:/cts/yolo11n/scripts/train_yolo11x_leaf.py) | Domain fine-tuning of YOLO11x on train split, validation model selection, and test evaluation | `python scripts/train_yolo11x_leaf.py` |
| [`evaluate_final_best_model.py`](file:///c:/cts/yolo11n/scripts/evaluate_final_best_model.py) | Read-only evaluation of fine-tuned `best.pt` on the frozen 52-image test holdout with baseline comparison | `python scripts/evaluate_final_best_model.py` |
| [`module5_realtime_audit.py`](file:///c:/cts/yolo11n/scripts/module5_realtime_audit.py) | Comprehensive audit of YOLO11x for real-time camera scanning, stability, speed, and crop quality | `python scripts/module5_realtime_audit.py` |
| [`realtime_leaf_scanner.py`](file:///c:/cts/yolo11n/scripts/realtime_leaf_scanner.py) | Interactive real-time webcam leaf scanner with stability tracking and auto-capture simulation | `python scripts/realtime_leaf_scanner.py` |
| [`verify_dataset.py`](file:///c:/cts/yolo11n/scripts/verify_dataset.py) | Audits images, labels, normalized bounding boxes, and detects corruptions | `python scripts/verify_dataset.py` |

---

## Safety Policy
All diagnostic, training, and audit scripts follow strict safety protocols:
- Training is strictly isolated to designated training scripts and run directories (`outputs/runs/`).
- Initial checkpoints and source datasets in `data/Plant_Phenotyping_Datasets/` are never overwritten.
- Test partition (`data/yolo_leaf_dataset/images/test/`) is strictly held out and evaluated only after model selection.

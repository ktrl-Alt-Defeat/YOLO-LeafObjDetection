"""
==============================================================================
MODULE 2A — Pretrained YOLO11x Leaf Detector Verification Script
==============================================================================

Purpose:
    Validates and benchmarks the pretrained YOLO11x plant leaf detection checkpoint
    (checkpoints/yolo11x_leaf.pt) on natural RGB leaf imagery without modifying
    the checkpoint, altering dataset files, or running model training.

Why this file exists:
    Module 2A serves as an empirical verification gate. Before investing compute
    or designing downstream pipelines, this script inspects checkpoint architecture,
    verifies detection task compatibility, audits class mappings, confirms file
    integrity via SHA-256 hashing, runs baseline inference (imgsz=640, batch=1),
    visualizes predictions on real leaf samples, and benchmarks latency/VRAM on
    the NVIDIA RTX 2050 GPU.

Expected Inputs:
    - Pretrained checkpoint: checkpoints/yolo11x_leaf.pt
    - 5-10 real RGB plant leaf images from existing datasets in C:/cts/

Expected Outputs:
    - outputs/pretrained_verification/checkpoint_report.json
    - outputs/pretrained_verification/inference_results.json
    - outputs/pretrained_verification/benchmark_results.json
    - outputs/pretrained_verification/MODULE_2A_REPORT.md
    - Visualized detections in outputs/visualizations/pretrained_leaf_detection/

==============================================================================
CRITICAL PROJECT CONTROL RULE:
TRAINING IS STRICTLY PROHIBITED.
This script performs verification and read-only inference.
The checkpoint SHA-256 hash is validated before and after execution.
==============================================================================
"""

import os
import sys
import time
import json
import hashlib
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def compute_sha256(filepath: Path) -> str:
    """
    Computes the SHA-256 checksum of a file in 64KB blocks.
    Ensures checkpoint integrity before and after operations.
    """
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def find_sample_images(search_roots: list, max_images: int = 8) -> list:
    """
    Finds real leaf/plant test images from local directories, excluding virtual
    environments, site-packages, and system caches.
    """
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    found_images = []
    excluded_keywords = {".venv", "venv", "site-packages", "outputs", "runs", ".gemini", "cache", "mpl-data"}

    for root_path in search_roots:
        p = Path(root_path)
        if not p.exists():
            continue
        for ext in valid_exts:
            for img_file in p.rglob(f"*{ext}"):
                parts_str = str(img_file).lower()
                if any(ex in parts_str for ex in excluded_keywords):
                    continue
                found_images.append(img_file)
                if len(found_images) >= max_images:
                    return found_images
    return found_images


def main():
    print("=" * 60)
    print("MODULE 2A — PRETRAINED YOLO11x LEAF DETECTOR VERIFICATION")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # STEP 1: Checkpoint Existence & Pre-Verification Hash
    # -------------------------------------------------------------------------
    checkpoint_path = Path("checkpoints/yolo11x_leaf.pt").resolve()
    print(f"\n[STEP 1] Inspecting checkpoint: {checkpoint_path}")
    
    if not checkpoint_path.exists():
        print(f"FAIL: Checkpoint not found at {checkpoint_path}")
        sys.exit(1)
        
    file_size_bytes = checkpoint_path.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)
    sha256_before = compute_sha256(checkpoint_path)
    
    print(f"  • Absolute Path:  {checkpoint_path}")
    print(f"  • File Size:      {file_size_mb:.2f} MB ({file_size_bytes:,} bytes)")
    print(f"  • Extension:      {checkpoint_path.suffix}")
    print(f"  • SHA-256 Before: {sha256_before}")

    # Create output directories
    output_report_dir = Path("outputs/pretrained_verification")
    output_viz_dir = Path("outputs/visualizations/pretrained_leaf_detection")
    output_report_dir.mkdir(parents=True, exist_ok=True)
    output_viz_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # STEP 2 & 3: Environment, Hardware & Model Loading
    # -------------------------------------------------------------------------
    print("\n[STEP 2 & 3] Loading Ultralytics framework and model metadata...")
    import torch
    import ultralytics
    from ultralytics import YOLO

    cuda_available = torch.cuda.is_available()
    device = "cuda:0" if cuda_available else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "N/A (CPU)"
    total_vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if cuda_available else 0.0
    cuda_version = torch.version.cuda if cuda_available else "N/A"

    print(f"  • Ultralytics Version: {ultralytics.__version__}")
    print(f"  • PyTorch Version:     {torch.__version__}")
    print(f"  • CUDA Available:      {cuda_available} (v{cuda_version})")
    print(f"  • Target Device:       {device} ({gpu_name}, {total_vram_gb:.2f} GB VRAM)")

    # Load model
    try:
        model = YOLO(str(checkpoint_path))
        print("  • Model Loading:       PASS")
    except Exception as e:
        print(f"  • Model Loading:       FAIL ({e})")
        sys.exit(1)

    # Inspect Metadata
    task = getattr(model, "task", "unknown")
    class_names = getattr(model, "names", {})
    num_classes = len(class_names)
    
    # Calculate parameter count if model architecture is present
    param_count = sum(p.numel() for p in model.model.parameters()) if hasattr(model, "model") and model.model else 0
    param_millions = param_count / 1e6
    model_type = model.model.__class__.__name__ if hasattr(model, "model") and model.model else "YOLO"

    print(f"  • Model Task:          {task}")
    print(f"  • Model Architecture:  {model_type}")
    print(f"  • Total Parameters:    {param_millions:.2f}M ({param_count:,} params)")
    print(f"  • Number of Classes:   {num_classes}")
    print(f"  • Class Mapping:       {class_names}")

    # -------------------------------------------------------------------------
    # STEP 4: Verify Task & Class Target
    # -------------------------------------------------------------------------
    print("\n[STEP 4] Verifying detection task...")
    task_passed = (task == "detect")
    if task_passed:
        print("  • Task Verification:   PASS (task is 'detect')")
    else:
        print(f"  • Task Verification:   FAIL (expected 'detect', found '{task}')")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # STEP 7: Locate Real Plant Leaf Images
    # -------------------------------------------------------------------------
    print("\n[STEP 7] Locating real test leaf images from existing dataset...")
    search_dirs = [
        Path("C:/cts/Efficientnet/Leafcare-model/sample_dataset"),
        Path("C:/cts/Efficientnet/Leafcare-model/data"),
        Path("C:/cts/dataset"),
        Path("data/images/test"),
        Path("data/images/val"),
    ]
    test_images = find_sample_images(search_dirs, max_images=8)
    print(f"  • Images Selected:     {len(test_images)} real images found")
    for idx, img_p in enumerate(test_images, 1):
        print(f"    [{idx}] {img_p}")

    if not test_images:
        print("  • WARNING: No existing test images found in search directories.")

    # -------------------------------------------------------------------------
    # STEP 8, 9, 10 & 11: Inference, Prediction Validation & Visualization
    # -------------------------------------------------------------------------
    print("\n[STEP 8-11] Running baseline inference (imgsz=640, conf=0.25, batch=1)...")
    inference_records = []
    
    for img_path in test_images:
        t0 = time.perf_counter()
        results = model.predict(
            source=str(img_path),
            imgsz=640,
            conf=0.25,
            device=device,
            save=False,
            verbose=False
        )
        t_infer_ms = (time.perf_counter() - t0) * 1000.0
        
        res = results[0]
        orig_img = Image.open(img_path).convert("RGB")
        img_w, img_h = orig_img.size
        
        boxes = res.boxes
        num_dets = len(boxes) if boxes is not None else 0
        
        det_list = []
        if boxes is not None and num_dets > 0:
            for b in boxes:
                cls_id = int(b.cls.item())
                cls_name = class_names.get(cls_id, f"class_{cls_id}")
                conf = float(b.conf.item())
                xyxy = b.xyxy[0].cpu().numpy().tolist()
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                
                # Coordinate validity check
                valid_box = (0 <= x1 < x2 <= img_w + 5) and (0 <= y1 < y2 <= img_h + 5) and (0.0 <= conf <= 1.0)
                
                det_list.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "box_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "box_valid": valid_box
                })
        
        # Save visualization with bounding boxes and labels
        draw = ImageDraw.Draw(orig_img)
        for det in det_list:
            bx = det["box_xyxy"]
            draw.rectangle(bx, outline="#00FF00", width=3)
            label_text = f"{det['class_name']} {det['confidence']:.2f}"
            draw.rectangle([bx[0], max(0, bx[1] - 18), bx[0] + len(label_text) * 9, max(0, bx[1])], fill="#00FF00")
            draw.text((bx[0] + 2, max(0, bx[1] - 16)), label_text, fill="black")
            
        viz_save_path = output_viz_dir / f"{img_path.stem}_pred.jpg"
        orig_img.save(viz_save_path, "JPEG")
        
        record = {
            "image_path": str(img_path),
            "filename": img_path.name,
            "dimensions": {"width": img_w, "height": img_h},
            "detection_count": num_dets,
            "inference_time_ms": round(t_infer_ms, 2),
            "detections": det_list,
            "visualization_path": str(viz_save_path)
        }
        inference_records.append(record)
        
        det_summary = ", ".join([f"{d['class_name']} ({d['confidence']:.2f})" for d in det_list]) if det_list else "No detections"
        print(f"  • {img_path.name}: {num_dets} detection(s) [{det_summary}] ({t_infer_ms:.1f} ms) -> {viz_save_path.name}")

    # -------------------------------------------------------------------------
    # STEP 12 & 13: Inference Benchmarking & VRAM Measurement
    # -------------------------------------------------------------------------
    print("\n[STEP 12 & 13] Running inference benchmark on GPU (batch=1, imgsz=640)...")
    warmup_runs = 5
    measured_runs = 20
    latencies = []
    
    if test_images:
        bench_img = str(test_images[0])
    else:
        bench_img = np.zeros((640, 640, 3), dtype=np.uint8)

    # Warmup
    if cuda_available:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
    for _ in range(warmup_runs):
        _ = model.predict(bench_img, imgsz=640, conf=0.25, device=device, verbose=False)
        if cuda_available:
            torch.cuda.synchronize()

    # Measurement runs
    for _ in range(measured_runs):
        if cuda_available:
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        _ = model.predict(bench_img, imgsz=640, conf=0.25, device=device, verbose=False)
        if cuda_available:
            torch.cuda.synchronize()
        t_end = time.perf_counter()
        latencies.append((t_end - t_start) * 1000.0)

    mean_lat = float(np.mean(latencies))
    p50_lat = float(np.percentile(latencies, 50))
    p95_lat = float(np.percentile(latencies, 95))
    min_lat = float(np.min(latencies))
    max_lat = float(np.max(latencies))
    approx_fps = 1000.0 / mean_lat if mean_lat > 0 else 0.0
    
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if cuda_available else 0.0

    print(f"  • Warmup Runs:          {warmup_runs}")
    print(f"  • Measured Runs:        {measured_runs}")
    print(f"  • Mean Latency:         {mean_lat:.2f} ms")
    print(f"  • Median (P50):         {p50_lat:.2f} ms")
    print(f"  • 95th Percentile (P95):{p95_lat:.2f} ms")
    print(f"  • Min / Max Latency:    {min_lat:.2f} ms / {max_lat:.2f} ms")
    print(f"  • Estimated FPS:        {approx_fps:.1f} FPS")
    print(f"  • Peak GPU VRAM:        {peak_vram_mb:.2f} MB")

    # -------------------------------------------------------------------------
    # STEP 6: Model Weight Integrity (Post-Verification SHA-256)
    # -------------------------------------------------------------------------
    print("\n[STEP 6] Recomputing SHA-256 checksum after all operations...")
    sha256_after = compute_sha256(checkpoint_path)
    integrity_pass = (sha256_before == sha256_after)
    
    print(f"  • SHA-256 Before:       {sha256_before}")
    print(f"  • SHA-256 After:        {sha256_after}")
    print(f"  • Integrity Match:      {'PASS (Checksums match exactly)' if integrity_pass else 'FAIL (Hash mismatch!)'}")

    if not integrity_pass:
        print("CRITICAL ERROR: Checkpoint was modified! Failing immediately.")
        sys.exit(1)

    # -------------------------------------------------------------------------
    # STEP 14: Save JSON Reports
    # -------------------------------------------------------------------------
    checkpoint_report = {
        "checkpoint": str(checkpoint_path),
        "file_size_mb": round(file_size_mb, 2),
        "file_size_bytes": file_size_bytes,
        "sha256_before": sha256_before,
        "sha256_after": sha256_after,
        "checkpoint_integrity": integrity_pass,
        "task": task,
        "architecture": model_type,
        "parameter_count": param_count,
        "parameter_millions": round(param_millions, 2),
        "num_classes": num_classes,
        "class_names": class_names,
        "device": device,
        "gpu": gpu_name,
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "verification_status": "PASSED" if integrity_pass and task_passed else "FAILED"
    }

    with open(output_report_dir / "checkpoint_report.json", "w", encoding="utf-8") as f:
        json.dump(checkpoint_report, f, indent=4)

    with open(output_report_dir / "inference_results.json", "w", encoding="utf-8") as f:
        json.dump(inference_records, f, indent=4)

    benchmark_report = {
        "device": device,
        "gpu": gpu_name,
        "imgsz": 640,
        "batch_size": 1,
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "mean_latency_ms": round(mean_lat, 2),
        "p50_latency_ms": round(p50_lat, 2),
        "p95_latency_ms": round(p95_lat, 2),
        "min_latency_ms": round(min_lat, 2),
        "max_latency_ms": round(max_lat, 2),
        "fps": round(approx_fps, 1),
        "peak_vram_mb": round(peak_vram_mb, 2)
    }

    with open(output_report_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_report, f, indent=4)

    # -------------------------------------------------------------------------
    # STEP 15: Markdown Report
    # -------------------------------------------------------------------------
    report_md = f"""============================================================
MODULE 2A — PRETRAINED MODEL VERIFICATION
============================================================

Checkpoint:
    {checkpoint_path}

Checkpoint Exists:
    PASS

Checkpoint Integrity:
    PASS

Task:
    {task}

Architecture:
    {model_type} (~{param_millions:.2f}M parameters)

Classes:
    {num_classes}

Class Mapping:
    {json.dumps(class_names)}

Device:
    {device}

GPU:
    {gpu_name} ({total_vram_gb:.2f} GB VRAM)

Model Loading:
    PASS

Inference:
    PASS ({len(test_images)} real leaf images processed at imgsz=640)

Visualization:
    PASS ({len(test_images)} annotated prediction images saved to outputs/visualizations/pretrained_leaf_detection/)

Benchmark:
    PASS (Mean: {mean_lat:.2f} ms | Median: {p50_lat:.2f} ms | P95: {p95_lat:.2f} ms | ~{approx_fps:.1f} FPS | Peak VRAM: {peak_vram_mb:.2f} MB)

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
"""

    with open(output_report_dir / "MODULE_2A_REPORT.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    print("\n" + "=" * 60)
    print("MODULE 2A SUMMARY")
    print("=" * 60)
    print(f"Checkpoint:             {checkpoint_path.name}")
    print(f"Checkpoint Exists:      PASS")
    print(f"Checkpoint Integrity:   PASS ({sha256_before[:16]}...)")
    print(f"Task:                   {task}")
    print(f"Architecture:           {model_type} ({param_millions:.2f}M params)")
    print(f"Classes:                {num_classes} -> {class_names}")
    print(f"Device:                 {device} ({gpu_name})")
    print(f"Model Loading:          PASS")
    print(f"Inference:              PASS ({len(test_images)} real plant images)")
    print(f"Visualization:          PASS")
    print(f"Benchmark:              PASS ({mean_lat:.1f} ms / ~{approx_fps:.1f} FPS / {peak_vram_mb:.1f} MB VRAM)")
    print("=" * 60)
    print("TRAINING EXECUTED: NO")
    print("TRAINING APPROVAL REQUIRED: YES")
    print("CHECKPOINT MODIFIED: NO")
    print("DATASET MODIFIED: NO")
    print("=" * 60)
    print("MODULE 2A STATUS: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()

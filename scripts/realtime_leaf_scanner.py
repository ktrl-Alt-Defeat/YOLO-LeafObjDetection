"""
==============================================================================
REAL-TIME CAMERA LEAF SCANNER: scripts/realtime_leaf_scanner.py
==============================================================================

Purpose:
    Interactive real-time leaf scanning and automatic capture prototype using
    the fine-tuned YOLO11x leaf detector ('outputs/runs/yolo11x_leaf_finetune/weights/best.pt').

Features:
    - Live webcam inference stream with YOLO11x bounding box overlay.
    - Real-time FPS, latency, and leaf instance counter.
    - Scanner State Machine (SEARCHING -> LEAF_DETECTED -> STABILIZING -> READY_TO_CAPTURE).
    - Consecutive-frame bounding box stability tracker.
    - High-quality leaf cropping with margin padding.
    - Keyboard controls:
        [Q] / [ESC] : Quit scanner
        [S]         : Save full camera frame
        [C]         : Manually capture/crop highest-confidence leaf

Usage:
    python scripts/realtime_leaf_scanner.py
    python scripts/realtime_leaf_scanner.py --camera 0 --conf 0.40 --imgsz 640
==============================================================================
"""

import sys
import time
import argparse
from pathlib import Path
from collections import deque
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Windows-safe console buffering
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Real-Time YOLO11x Leaf Scanner")
    parser.add_argument("--model", type=str, default="checkpoints/best.pt", help="Path to best.pt (default: checkpoints/best.pt)")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--conf", type=float, default=0.40, help="Confidence threshold (default: 0.40)")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold (default: 0.50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image resolution (default: 640)")
    parser.add_argument("--device", type=str, default="0", help="CUDA device index ('0') or 'cpu'")
    parser.add_argument("--output-dir", type=str, default="outputs/captures", help="Directory to save captures and crops")
    parser.add_argument("--stability-frames", type=int, default=5, help="Consecutive stable frames required for capture readiness")
    return parser.parse_args()


def compute_iou(box1, box2):
    """Computes IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def resolve_model_path(model_arg: str) -> Path:
    target = Path(model_arg)
    if target.exists():
        return target
    # Fallback search candidates
    candidates = [
        Path("checkpoints/best.pt"),
        Path("checkpoints/yolo11x_leaf.pt"),
        Path("outputs/runs/yolo11x_leaf_finetune/weights/best.pt"),
    ]
    for c in candidates:
        if c.exists() and c.stat().st_size > 1000000:
            print(f"Notice: Model checkpoint '{model_arg}' not found. Falling back to '{c}'.", flush=True)
            return c
    return target


def main():
    args = parse_args()
    model_path = resolve_model_path(args.model)
    output_dir = Path(args.output_dir)
    crops_dir = output_dir / "crops"
    frames_dir = output_dir / "frames"

    crops_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65, flush=True)
    print("REAL-TIME YOLO11x LEAF SCANNER & STABILITY TRACKER", flush=True)
    print("=" * 65, flush=True)
    print(f"Model Checkpoint:     {model_path}", flush=True)
    print(f"Confidence Threshold: {args.conf:.2f}", flush=True)
    print(f"Input Resolution:     {args.imgsz}x{args.imgsz}", flush=True)
    print(f"Stability Threshold:  {args.stability_frames} consecutive frames", flush=True)
    print(f"Save Directory:       {output_dir}", flush=True)
    print("=" * 65, flush=True)

    if not model_path.exists():
        print(f"Error: Model checkpoint not found at {model_path}", flush=True)
        print("Tip: Provide the path via --model <path_to_weights.pt> or place best.pt in checkpoints/.", flush=True)
        sys.exit(1)

    print("Loading YOLO11x model...", flush=True)
    model = YOLO(str(model_path))
    device = f"cuda:{args.device}" if torch.cuda.is_available() and args.device != "cpu" else "cpu"
    print(f"Inference Device:     {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    print(f"\nOpening camera device index {args.camera}...", flush=True)
    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print(f"\nError: Could not open camera {args.camera}.", flush=True)
        print("Tip: Check if your webcam is connected or specify a different index via --camera <id>.", flush=True)
        sys.exit(1)

    # Set camera resolution if supported
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\nControls:")
    print("  [Q] or [ESC] : Quit scanner")
    print("  [S]          : Save full camera frame")
    print("  [C]          : Manually crop primary leaf")
    print("\nStarting live inference stream...\n", flush=True)

    # State machine variables
    state = "SEARCHING"  # SEARCHING, LEAF_DETECTED, STABILIZING, READY_TO_CAPTURE, CAPTURED
    stable_counter = 0
    prev_primary_box = None
    fps_history = deque(maxlen=30)
    last_capture_time = 0
    capture_cooldown_sec = 2.0

    cv2.namedWindow("YOLO11x Leaf Scanner", cv2.WINDOW_NORMAL)

    try:
        while True:
            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame from camera. Exiting...", flush=True)
                break

            H, W = frame.shape[:2]

            # Run YOLO11x detection
            t_inf_start = time.perf_counter()
            results = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                device=device,
                verbose=False
            )[0]
            t_inf_end = time.perf_counter()
            inf_ms = (t_inf_end - t_inf_start) * 1000.0

            # Parse bounding boxes
            detected_boxes = []
            detected_confs = []
            if results.boxes is not None and len(results.boxes) > 0:
                boxes_data = results.boxes.data.cpu().numpy()
                for b in boxes_data:
                    bx1, by1, bx2, by2, conf, cls_id = b[:6]
                    detected_boxes.append([float(bx1), float(by1), float(bx2), float(by2)])
                    detected_confs.append(float(conf))

            leaf_count = len(detected_boxes)
            primary_box = None
            primary_conf = 0.0

            # Select largest/most confident central leaf as primary candidate
            if leaf_count > 0:
                # Rank by area * confidence
                best_score = -1.0
                for box, conf in zip(detected_boxes, detected_confs):
                    bw = box[2] - box[0]
                    bh = box[3] - box[1]
                    area = bw * bh
                    score = area * conf
                    if score > best_score:
                        best_score = score
                        primary_box = box
                        primary_conf = conf

            # State Machine & Stability Logic
            current_time = time.time()
            if current_time - last_capture_time < capture_cooldown_sec:
                state = "COOLDOWN"
                stable_counter = 0
            elif leaf_count == 0:
                state = "SEARCHING"
                stable_counter = 0
                prev_primary_box = None
            else:
                if prev_primary_box is not None and primary_box is not None:
                    iou = compute_iou(prev_primary_box, primary_box)
                    # Check box stability: IoU >= 0.70 across consecutive frames
                    if iou >= 0.70:
                        stable_counter += 1
                    else:
                        stable_counter = max(0, stable_counter - 1)
                else:
                    stable_counter = 1

                prev_primary_box = primary_box

                if stable_counter >= args.stability_frames:
                    state = "READY_TO_CAPTURE"
                elif stable_counter >= 2:
                    state = "STABILIZING"
                else:
                    state = "LEAF_DETECTED"

            # Draw Detections
            overlay = frame.copy()
            for idx, (box, conf) in enumerate(zip(detected_boxes, detected_confs)):
                bx1, by1, bx2, by2 = [int(v) for v in box]
                is_primary = (box == primary_box)

                if is_primary:
                    if state == "READY_TO_CAPTURE":
                        color = (0, 255, 0)      # Green: Ready
                        thickness = 3
                    elif state == "STABILIZING":
                        color = (0, 255, 255)    # Yellow: Stabilizing
                        thickness = 2
                    else:
                        color = (255, 0, 255)    # Magenta: Primary
                        thickness = 2
                else:
                    color = (200, 200, 200)      # Gray: Secondary leaves
                    thickness = 1

                cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, thickness)
                label = f"Leaf {conf:.2f}"
                cv2.putText(overlay, label, (bx1, max(18, by1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

            # Auto-Capture Trigger (Demonstration logic)
            captured_event = False
            if state == "READY_TO_CAPTURE" and (current_time - last_capture_time >= capture_cooldown_sec):
                # Automatic capture of the stable leaf
                if primary_box is not None:
                    bx1, by1, bx2, by2 = [int(v) for v in primary_box]
                    # Add 10% margin padding
                    pad_w = int((bx2 - bx1) * 0.10)
                    pad_h = int((by2 - by1) * 0.10)
                    cx1 = max(0, bx1 - pad_w)
                    cy1 = max(0, by1 - pad_h)
                    cx2 = min(W, bx2 + pad_w)
                    cy2 = min(H, by2 + pad_h)

                    crop_img = frame[cy1:cy2, cx1:cx2]
                    if crop_img.size > 0:
                        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
                        crop_filename = crops_dir / f"autocrop_{timestamp_str}_{primary_conf:.2f}.jpg"
                        cv2.imwrite(str(crop_filename), crop_img)
                        last_capture_time = current_time
                        state = "CAPTURED"
                        captured_event = True
                        print(f"Auto-captured stable leaf crop -> {crop_filename}", flush=True)

            # Compute Frame FPS
            t1 = time.perf_counter()
            frame_fps = 1.0 / max(1e-5, (t1 - t0))
            fps_history.append(frame_fps)
            avg_fps = sum(fps_history) / len(fps_history)

            # Draw HUD Info Bar
            cv2.rectangle(overlay, (0, 0), (W, 45), (20, 20, 20), -1)
            hud_text = f"FPS: {avg_fps:.1f} | Latency: {inf_ms:.1f}ms | Leaves: {leaf_count} | Status: [{state}]"
            state_color = (0, 255, 0) if state == "READY_TO_CAPTURE" else (0, 255, 255) if state in ("STABILIZING", "CAPTURED") else (255, 255, 255)
            cv2.putText(overlay, hud_text, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, state_color, 2, cv2.LINE_AA)

            # Instructions HUD at bottom
            cv2.rectangle(overlay, (0, H - 28), (W, H), (20, 20, 20), -1)
            ctrl_text = "[Q] Quit  |  [S] Save Frame  |  [C] Manual Crop  |  Align camera over plant rosette"
            cv2.putText(overlay, ctrl_text, (15, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

            cv2.imshow("YOLO11x Leaf Scanner", overlay)

            # Keyboard Handling
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):  # 27 = ESC
                print("Scanner terminated by user.", flush=True)
                break
            elif key in (ord('s'), ord('S')):
                ts = time.strftime("%Y%m%d_%H%M%S")
                frame_path = frames_dir / f"frame_{ts}.jpg"
                cv2.imwrite(str(frame_path), frame)
                print(f"Saved full frame -> {frame_path}", flush=True)
            elif key in (ord('c'), ord('C')):
                if primary_box is not None:
                    bx1, by1, bx2, by2 = [int(v) for v in primary_box]
                    pad_w = int((bx2 - bx1) * 0.10)
                    pad_h = int((by2 - by1) * 0.10)
                    cx1 = max(0, bx1 - pad_w)
                    cy1 = max(0, by1 - pad_h)
                    cx2 = min(W, bx2 + pad_w)
                    cy2 = min(H, by2 + pad_h)
                    crop_img = frame[cy1:cy2, cx1:cx2]
                    if crop_img.size > 0:
                        ts = time.strftime("%Y%m%d_%H%M%S")
                        crop_path = crops_dir / f"manual_crop_{ts}_{primary_conf:.2f}.jpg"
                        cv2.imwrite(str(crop_path), crop_img)
                        print(f"Manually cropped leaf -> {crop_path}", flush=True)

    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Camera resource released cleanly.", flush=True)


if __name__ == "__main__":
    main()

"""
==============================================================================
YOLO Leaf Object Detection — Manual Training Entrypoint: training/train.py
==============================================================================

Purpose:
    Allows manual or scripted execution of YOLO leaf detector training/fine-tuning
    using parameters defined in 'training/config.yaml' (or command-line overrides).

Usage:
    # Train using default parameters in training/config.yaml:
    python training/train.py

    # Override specific parameters via CLI:
    python training/train.py --model checkpoints/yolo11x_leaf.pt --batch 4 --epochs 100
    python training/train.py --model checkpoints/yolo11n.pt --batch 16 --epochs 100
==============================================================================
"""

import sys
import yaml
import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

# Line buffering for real-time terminal output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Manual YOLO Leaf Detection Training")
    parser.add_argument("--config", type=str, default="training/config.yaml", help="Path to config YAML")
    parser.add_argument("--model", type=str, default=None, help="Model weights or architecture checkpoint")
    parser.add_argument("--data", type=str, default=None, help="Path to dataset data.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=None, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="Image size (e.g. 640)")
    parser.add_argument("--device", type=str, default=None, help="Device (e.g. '0' or 'cpu')")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience")
    parser.add_argument("--name", type=str, default=None, help="Experiment run name")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config)

    # 1. Load defaults from YAML
    cfg = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        print(f"Warning: Configuration file {config_path} not found. Using Ultralytics defaults.")

    # 2. Apply CLI overrides if provided
    if args.model is not None:
        cfg["model"] = args.model
    if args.data is not None:
        cfg["data"] = args.data
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch is not None:
        cfg["batch"] = args.batch
    if args.imgsz is not None:
        cfg["imgsz"] = args.imgsz
    if args.device is not None:
        cfg["device"] = args.device
    if args.patience is not None:
        cfg["patience"] = args.patience
    if args.name is not None:
        cfg["name"] = args.name
    if args.resume:
        cfg["resume"] = True

    # Set Windows-safe worker default
    if "workers" not in cfg:
        cfg["workers"] = 0

    if args.resume:
        if args.model is not None:
            model_target = args.model
        else:
            project_dir = cfg.get("project", "outputs/runs")
            run_name = cfg.get("name", "yolo11x_leaf_finetune")
            model_target = str(Path(project_dir) / run_name / "weights" / "last.pt")
        cfg.pop("model", None)

        if not Path(model_target).exists():
            print(f"ERROR: Checkpoint for resume not found at: {model_target}", flush=True)
            print("Ensure previous training artifacts exist or provide path via --model <path/to/last.pt>", flush=True)
            return
    else:
        model_target = cfg.pop("model", "checkpoints/yolo11x_leaf.pt")

    print("=" * 60, flush=True)
    print("MANUAL YOLO LEAF DETECTION TRAINING", flush=True)
    print("=" * 60, flush=True)
    print(f"Base Checkpoint:    {model_target}", flush=True)
    if args.resume:
        print("Mode:               RESUME TRAINING (Continuing from checkpoint)", flush=True)
    else:
        print(f"Dataset YAML:       {cfg.get('data', 'data/yolo_leaf_dataset/data.yaml')}", flush=True)
        print(f"Epochs:             {cfg.get('epochs', 100)}", flush=True)
        print(f"Batch Size:         {cfg.get('batch', 4)}", flush=True)
        print(f"Image Resolution:   {cfg.get('imgsz', 640)}x{cfg.get('imgsz', 640)}", flush=True)
        print(f"Early Stopping:     Patience={cfg.get('patience', 20)}", flush=True)
    print(f"Compute Device:     {cfg.get('device', 0)} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    print(f"Output Run:         {cfg.get('project', 'outputs/runs')}/{cfg.get('name', 'yolo11x_leaf_finetune')}", flush=True)
    print("=" * 60, flush=True)

    # 3. Load Model and Start Training
    model = YOLO(str(model_target))
    if args.resume:
        results = model.train(resume=True)
    else:
        results = model.train(**cfg)

    print("\n" + "=" * 60, flush=True)
    print("TRAINING COMPLETED SUCCESSFULLY", flush=True)
    print("=" * 60, flush=True)
    print(f"Checkpoints and logs saved to: {results.save_dir}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()

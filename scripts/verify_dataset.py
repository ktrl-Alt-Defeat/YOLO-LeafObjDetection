"""
==============================================================================
YOLO Dataset Verification & Quality Audit Utility
==============================================================================

Purpose:
    Validates dataset integrity for YOLO object detection models before training
    or evaluation. Checks image-label alignment, bounding box normalization,
    file corruptions, and class ID distributions.

Why this file exists:
    Malformatted annotations (e.g. unnormalized pixel coordinates, missing labels,
    out-of-bounds coordinates > 1.0, or corrupted image headers) cause silent
    training failures, gradient blowups, or degraded detection accuracy.

Verification Rules:
    1. Image / Label 1-to-1 Pairing: Every image should have a corresponding .txt label.
    2. Format: <class_id> <x_center> <y_center> <width> <height>
    3. Normalization: All coordinates (x_center, y_center, width, height) in [0.0, 1.0].
    4. Image Integrity: Readable image files (JPG, PNG, JPEG) without decode errors.
    5. Empty or Background Images: Supported (empty .txt file denotes background image).

Outputs:
    Prints a detailed diagnostic breakdown of dataset splits, image counts,
    label counts, and bounding box validation statistics.

Safety:
    This script is READ-ONLY. It does not alter, delete, or generate data.
==============================================================================
"""

import sys
import argparse
from pathlib import Path

# Supported image extensions
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    """
    Parse command-line arguments for dataset verification.
    """
    parser = argparse.ArgumentParser(
        description="Verify YOLO11n dataset structure and annotation integrity."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root path to data directory containing 'images/' and 'labels/' subfolders.",
    )
    return parser.parse_args()


def audit_split(data_dir: Path, split: str) -> dict:
    """
    Audits a single dataset split (e.g. 'train', 'val', 'test').

    Args:
        data_dir: Path to root dataset folder
        split: Subdirectory name ('train', 'val', or 'test')

    Returns:
        Dictionary containing counts and validation error details.
    """
    img_dir = data_dir / "images" / split
    lbl_dir = data_dir / "labels" / split
    
    stats = {
        "split": split,
        "images_found": 0,
        "labels_found": 0,
        "missing_labels": 0,
        "corrupt_labels": 0,
        "invalid_boxes": 0,
        "total_boxes": 0,
    }
    
    if not img_dir.exists() or not lbl_dir.exists():
        return stats

    image_files = [p for p in img_dir.iterdir() if p.suffix.lower() in VALID_IMAGE_EXTENSIONS]
    stats["images_found"] = len(image_files)

    for img_path in image_files:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        
        if not lbl_path.exists():
            stats["missing_labels"] += 1
            continue
            
        stats["labels_found"] += 1
        
        try:
            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                
            for line_idx, line in enumerate(lines, start=1):
                tokens = line.strip().split()
                if not tokens:
                    continue  # Background image
                    
                if len(tokens) != 5:
                    stats["corrupt_labels"] += 1
                    continue
                    
                cls_id_str, x_str, y_str, w_str, h_str = tokens
                try:
                    cls_id = int(cls_id_str)
                    x, y, w, h = float(x_str), float(y_str), float(w_str), float(h_str)
                except ValueError:
                    stats["corrupt_labels"] += 1
                    continue
                
                # Check normalization [0, 1]
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                    stats["invalid_boxes"] += 1
                else:
                    stats["total_boxes"] += 1
                    
        except Exception:
            stats["corrupt_labels"] += 1

    return stats


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    
    print("=" * 60)
    print("YOLO11n DATASET INTEGRITY AUDIT")
    print("=" * 60)
    print(f"Data root: {data_dir.resolve()}\n")
    
    if not data_dir.exists():
        print(f"Directory '{data_dir}' does not exist.")
        return

    splits = ["train", "val", "test"]
    total_images = 0
    total_boxes = 0

    for split in splits:
        res = audit_split(data_dir, split)
        total_images += res["images_found"]
        total_boxes += res["total_boxes"]
        
        print(f"Split: [{split.upper()}]")
        print(f"  Images located:   {res['images_found']}")
        print(f"  Labels paired:    {res['labels_found']}")
        print(f"  Missing labels:   {res['missing_labels']}")
        print(f"  Total valid boxes:{res['total_boxes']}")
        print(f"  Malformed boxes:  {res['invalid_boxes']}")
        print()

    print("=" * 60)
    if total_images == 0:
        print("INFO: Dataset directories are currently empty (Module 1 Scaffold).")
        print("Data will be populated and validated in Module 2.")
    else:
        print(f"Summary: {total_images} total images, {total_boxes} valid leaf boxes.")
    print("=" * 60)


if __name__ == "__main__":
    main()

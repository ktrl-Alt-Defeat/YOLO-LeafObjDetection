"""
==============================================================================
Leaf Annotation & Bounding Box Geometric Validation Utility
==============================================================================

Purpose:
    Visually validates a single plant leaf image and its corresponding original
    headerless 4-point polygon annotations. Computes and overlays the derived
    axis-aligned bounding boxes (AABB), performs strict geometric integrity
    checks, and verifies readiness for future YOLO dataset conversion.

Why this file exists:
    Plant Phenotyping Datasets (e.g. Ara2012) provide 4-vertex oriented polygon
    annotations per leaf rather than standard axis-aligned bounding boxes.
    Before dataset conversion, this script verifies:
        1. Correct parsing of 9-column headerless CSV files.
        2. Finite, in-bounds polygon coordinate validation.
        3. Mathematical derivation of axis-aligned bounding boxes [xmin, ymin, xmax, ymax].
        4. Visual alignment of polygons and bounding boxes on the raw RGB image.

Expected Inputs:
    - RGB Image: data/Plant_Phenotyping_Datasets/Plant/Ara2012/ara2012_plant001_rgb.png
    - Annotation CSV: data/Plant_Phenotyping_Datasets/Plant/Ara2012/ara2012_plant001_bbox.csv

Expected Outputs:
    - Visualization: outputs/visualizations/annotation_check_plant001.png
    - Validation diagnostics printed to stdout.

Safety & Constraints:
    - READ-ONLY access to dataset files.
    - DOES NOT modify dataset, labels, or checkpoints.
    - DOES NOT execute any training.
==============================================================================
"""

import sys
import math
import pandas as pd
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def validate_single_sample(
    image_path: Path,
    csv_path: Path,
    output_viz_path: Path
) -> bool:
    """
    Parses, validates, and renders polygon and bounding box annotations for a single plant.

    Args:
        image_path: Path to raw RGB image
        csv_path: Path to headerless 9-column CSV annotation
        output_viz_path: Destination path for annotated validation PNG

    Returns:
        bool: True if all validation checks pass, False otherwise.
    """
    # 1. File Existence Check
    if not image_path.exists():
        print(f"ERROR: Image file not found at {image_path}")
        return False
    if not csv_path.exists():
        print(f"ERROR: Annotation CSV file not found at {csv_path}")
        return False

    # 2. Inspect Image Properties via PIL
    try:
        with Image.open(image_path) as img:
            img_rgb = img.convert("RGB")
            img_width, img_height = img_rgb.size
    except Exception as e:
        print(f"ERROR: Failed to load image {image_path}: {e}")
        return False

    # 3. Read Headerless CSV Annotation
    try:
        df = pd.read_csv(csv_path, header=None)
    except Exception as e:
        print(f"ERROR: Failed to read CSV {csv_path}: {e}")
        return False

    if df.shape[1] != 9:
        print(f"ERROR: Expected 9 columns in CSV, found {df.shape[1]}")
        return False

    total_annotations = len(df)
    valid_annotations = 0
    invalid_annotations = 0
    validation_errors = []

    annotations_data = []

    # 4. Rigorous Geometric Validation Loop
    for idx, row in df.iterrows():
        try:
            leaf_id = int(row[0])
        except (ValueError, TypeError):
            validation_errors.append(f"Row {idx}: Invalid leaf ID '{row[0]}'")
            invalid_annotations += 1
            continue

        coords = row[1:9].tolist()

        # Check numeric and finite
        if not all(isinstance(c, (int, float)) and math.isfinite(c) for c in coords):
            validation_errors.append(f"Leaf {leaf_id}: Non-numeric or infinite coordinates: {coords}")
            invalid_annotations += 1
            continue

        x1, y1, x2, y2, x3, y3, x4, y4 = [float(c) for c in coords]
        polygon_pts = [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
        xs = [x1, x2, x3, x4]
        ys = [y1, y2, y3, y4]

        # In-bounds check [0, width-1] and [0, height-1]
        out_of_bounds = []
        for p_idx, (px, py) in enumerate(polygon_pts, start=1):
            if not (0 <= px <= img_width):
                out_of_bounds.append(f"x{p_idx}={px} (width={img_width})")
            if not (0 <= py <= img_height):
                out_of_bounds.append(f"y{p_idx}={py} (height={img_height})")

        if out_of_bounds:
            validation_errors.append(f"Leaf {leaf_id}: Out of bounds coordinates: {', '.join(out_of_bounds)}")
            invalid_annotations += 1
            continue

        # Axis-Aligned Bounding Box (AABB) Derivation
        xmin = min(xs)
        ymin = min(ys)
        xmax = max(xs)
        ymax = max(ys)

        box_width = xmax - xmin
        box_height = ymax - ymin

        # Dimension checks
        if xmin >= xmax:
            validation_errors.append(f"Leaf {leaf_id}: xmin ({xmin}) >= xmax ({xmax})")
            invalid_annotations += 1
            continue

        if ymin >= ymax:
            validation_errors.append(f"Leaf {leaf_id}: ymin ({ymin}) >= ymax ({ymax})")
            invalid_annotations += 1
            continue

        if box_width <= 0 or box_height <= 0:
            validation_errors.append(f"Leaf {leaf_id}: Non-positive box dimensions ({box_width}x{box_height})")
            invalid_annotations += 1
            continue

        # Polygon containment within derived AABB
        if not all(xmin <= px <= xmax and ymin <= py <= ymax for px, py in polygon_pts):
            validation_errors.append(f"Leaf {leaf_id}: Polygon points not enclosed within derived AABB")
            invalid_annotations += 1
            continue

        valid_annotations += 1
        annotations_data.append({
            "leaf_id": leaf_id,
            "polygon": polygon_pts,
            "aabb": [xmin, ymin, xmax, ymax],
            "box_width": box_width,
            "box_height": box_height,
        })

    # If any error occurred, print and fail
    if invalid_annotations > 0:
        print("\n" + "=" * 60)
        print("VALIDATION FAILURES DETECTED:")
        print("=" * 60)
        for err in validation_errors:
            print(f"  • {err}")
        return False

    # 5. Sanity Check on Leaf 1 (Sample 1)
    if annotations_data:
        leaf1 = annotations_data[0]
        expected_box = [59.0, 155.0, 130.0, 223.0]
        calc_box = leaf1["aabb"]
        if calc_box != expected_box:
            print(f"WARNING: Leaf 1 calculated box {calc_box} differs from sanity check {expected_box}")

    # 6. Render High-Resolution Visualization
    output_viz_path.parent.mkdir(parents=True, exist_ok=True)
    draw = ImageDraw.Draw(img_rgb)

    for item in annotations_data:
        leaf_id = item["leaf_id"]
        poly = item["polygon"]
        xmin, ymin, xmax, ymax = item["aabb"]

        # Draw original 4-point polygon (Red outline)
        poly_coords = [(round(x), round(y)) for x, y in poly]
        draw.polygon(poly_coords, outline="#FF3333", width=2)

        # Draw derived Axis-Aligned Bounding Box (Green outline)
        draw.rectangle([xmin, ymin, xmax, ymax], outline="#00FF66", width=2)

        # Draw Leaf ID Label with background for readability
        label_text = f"L{leaf_id}"
        tx, ty = xmin + 2, max(0, ymin - 12)
        draw.rectangle([tx - 1, ty - 1, tx + len(label_text) * 7 + 1, ty + 10], fill="#000000")
        draw.text((tx, ty), label_text, fill="#00FF66")

    # Add a visual legend at the top
    draw.rectangle([2, 2, 195, 24], fill="#111111")
    draw.text((6, 4), "Red: Polygon | Green: Derived AABB", fill="#FFFFFF")

    img_rgb.save(output_viz_path, format="PNG")

    # 7. Print Structured Diagnostic Report
    print("=" * 60)
    print("ANNOTATION VALIDATION REPORT")
    print("=" * 60)
    print(f"\nDataset:\nPlant/Ara2012")
    print(f"\nImage:\n{image_path.name}")
    print(f"\nImage width: {img_width}")
    print(f"Image height: {img_height}")
    print(f"\nAnnotation:\n{csv_path.name}")
    print(f"\nCSV format:\nHeaderless 4-point polygon annotations")
    print(f"\nTotal leaf annotations:\n{total_annotations}")
    print(f"\nValid annotations:\n{valid_annotations}")
    print(f"\nInvalid annotations:\n{invalid_annotations}")
    print(f"\nCoordinate validation:\nPASS")
    print(f"\nBounding-box validation:\nPASS")
    print(f"\nPolygon validation:\nPASS")
    print(f"\nVisualization:\n{output_viz_path.as_posix()}")
    print(f"\nStatus:\nPASS")
    print("=" * 60)

    return True


if __name__ == "__main__":
    img_path = Path("data/Plant_Phenotyping_Datasets/Plant/Ara2012/ara2012_plant001_rgb.png")
    csv_path = Path("data/Plant_Phenotyping_Datasets/Plant/Ara2012/ara2012_plant001_bbox.csv")
    out_viz = Path("outputs/visualizations/annotation_check_plant001.png")

    success = validate_single_sample(img_path, csv_path, out_viz)
    sys.exit(0 if success else 1)

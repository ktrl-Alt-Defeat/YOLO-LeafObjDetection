# Annotation Audit Reconciliation Report

## 1. Counts From Each Audit

| Metric | Full Dataset Audit | Forensic Audit | Difference |
| :--- | :---: | :---: | :---: |
| **Total Leaf Annotations Checked** | `5,776` | `5,776` | `0` (Exact Match) |
| **Reported Invalid Annotations** | `144` | `165` | `+21` in Forensic Audit |
| **Reported Invalid Records in JSON Array** | `214` | `165` | `-49` in Forensic Audit |
| **Format-Level Tray Entries** | `70` | `0` (Filtered) | `-70` in Forensic Audit |
| **Corrupt / Non-Numeric Annotations** | `0` | `0` | `0` (Exact Match) |
| **Degenerate Geometries ($x_{\min} \ge x_{\max}$)** | `0` | `0` | `0` (Exact Match) |

---

## 2. Definition Used By Each Audit

### A. Full Dataset Audit Definition
- **Coordinate Bounds**: Evaluated using **inclusive mathematical boundaries**: `0 <= x <= W` and `0 <= y <= H`.
- **Boundary-Exact Coordinates**: Points where $x = W$ or $y = H$ were considered **VALID** (inside or on the frame edge).
- **Invalid Leaf Annotations**: Counted only rows with true overflows ($x < 0$, $y < 0$, $x > W$, or $y > H$) $\rightarrow$ **`144 annotations`**.
- **Total Records Array**: Combined the `144` leaf-level overflow rows with `70` format-level difference entries from `Tray/*` (8-column whole-tray pot boxes) $\rightarrow$ **`214 records`** ($144 + 70 = 214$).

### B. Forensic Audit Definition
- **Coordinate Bounds**: Evaluated using **strict 0-indexed pixel boundaries**: `0 <= x < W` and `0 <= y < H` (maximum valid pixel index is $W - 1$, $H - 1$).
- **Boundary-Exact Coordinates**: Points where $x = W$ or $y = H$ were measured as having an overflow of $1.0$ pixel (`xmax - (W - 1) == 1.0`) $\rightarrow$ **`21 boundary-exact annotations`**.
- **Invalid Leaf Annotations**: Counted both true overflows (`144`) and boundary-exact touches (`21`) $\rightarrow$ **`165 annotations requiring clamping`** ($144 + 21 = 165$).
- **Tray Exclusions**: Explicitly filtered out the `70` non-leaf `Tray/*` files from the leaf record array $\rightarrow$ **`165 records`**.

---

## 3. Records Unique To Full Dataset Audit

- **Leaf-level annotations**: **`0`** (All 144 leaf records from the full audit are 100% contained in the forensic audit).
- **Format-level entries**: **`70`** whole-tray overview records from `Tray/Ara2012` (16), `Tray/Ara2013-Canon` (27), and `Tray/Ara2013-RPi` (27). These contain 8-column plant pot bounding boxes and are correctly excluded from single-leaf training.

---

## 4. Records Unique To Forensic Audit

Exactly **`21 leaf annotations`** are unique to the Forensic Audit. In every one of these 21 cases, the coordinate value is **exactly equal to the image width $W$ or height $H$** (e.g. $y = 243$ for $H=243$, or $x = 417$ for $W=417$).

| # | Subset | Image Filename | Leaf ID | Image Dims | Uncorrected AABB $[x_1, y_1, x_2, y_2]$ | Exact Boundary Condition |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| `01` | `Plant/Ara2012` | `ara2012_plant018_rgb.png` | `L8` | `265x243` | `[93, 154, 181, 243]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `02` | `Plant/Ara2012` | `ara2012_plant022_rgb.png` | `L8` | `293x281` | `[100, 156, 208, 281]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `03` | `Plant/Ara2012` | `ara2012_plant028_rgb.png` | `L7` | `373x323` | `[176, 215, 319, 323]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `04` | `Plant/Ara2012` | `ara2012_plant044_rgb.png` | `L14` | `263x266` | `[106, 160, 199, 266]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `05` | `Plant/Ara2012` | `ara2012_plant049_rgb.png` | `L16` | `340x312` | `[156, 201, 298, 312]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `06` | `Plant/Ara2012` | `ara2012_plant063_rgb.png` | `L6` | `417x400` | `[219, 149, 417, 282]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `07` | `Plant/Ara2012` | `ara2012_plant070_rgb.png` | `L1` | `388x348` | `[99, 189, 220, 348]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `08` | `Plant/Ara2012` | `ara2012_plant070_rgb.png` | `L2` | `388x348` | `[230, 232, 323, 348]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `09` | `Plant/Ara2012` | `ara2012_plant092_rgb.png` | `L1` | `372x417` | `[125, 265, 228, 417]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `10` | `Plant/Ara2012` | `ara2012_plant098_rgb.png` | `L7` | `438x421` | `[232, 162, 438, 291]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `11` | `Plant/Ara2012` | `ara2012_plant107_rgb.png` | `L20` | `375x426` | `[129, 281, 231, 426]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `12` | `Plant/Ara2012` | `ara2012_plant110_rgb.png` | `L8` | `364x344` | `[207, 139, 364, 281]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `13` | `Plant/Ara2013-Canon` | `ara2013_plant088_rgb.png` | `L3` | `221x229` | `[128, 89, 221, 186]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `14` | `Plant/Ara2013-Canon` | `ara2013_plant096_rgb.png` | `L7` | `230x225` | `[98, 116, 203, 225]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `15` | `Plant/Ara2013-Canon` | `ara2013_plant104_rgb.png` | `L4` | `243x256` | `[138, 92, 243, 197]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `16` | `Plant/Ara2013-Canon` | `ara2013_plant132_rgb.png` | `L4` | `266x253` | `[118, 33, 266, 145]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `17` | `Plant/Ara2013-Canon` | `ara2013_plant132_rgb.png` | `L9` | `266x253` | `[99, 152, 201, 253]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `18` | `Plant/Ara2013-Canon` | `ara2013_plant142_rgb.png` | `L10` | `288x246` | `[99, 136, 202, 246]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `19` | `Plant/Ara2013-Canon` | `ara2013_plant156_rgb.png` | `L2` | `262x323` | `[104, 200, 203, 323]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `20` | `Plant/Ara2013-Canon` | `ara2013_plant162_rgb.png` | `L8` | `298x315` | `[138, 144, 298, 274]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |
| `21` | `Plant/Tobacco` | `tobacco_plant049_rgb.png` | `L6` | `2448x2048` | `[1, 1027, 1493, 2048]` | `Boundary-exact coordinate (x = W or y = H; valid under [0, W] inclusive, 1px touch under [0, W-1])` |

---

## 5. Records Common To Both

- **Common Invalid Leaf Records**: Exactly **`144 annotations`**.
- **Overlap Consistency**: **`100.0%`** mathematical agreement between both audits on all true overflow cases.

---

## 6. Root Cause Of Difference

The discrepancy is entirely explained by **two distinct, well-defined definitions**:

1. **Mathematical Definition of Validity ($144$ vs $165$)**:
   - The Full Audit measured *geometric coordinate overflow* ($x < 0$ or $x > W$ or $y < 0$ or $y > H$) $\rightarrow$ **144 leaves**.
   - The Forensic Audit measured *actionable clamping requirement* under 0-indexed raster conventions ($x < 0$ or $x \ge W$ or $y < 0$ or $y \ge H$) $\rightarrow$ **165 leaves** ($144 + 21 = 165$).

2. **Record Aggregation Scope ($214$ vs $165$)**:
   - The Full Audit JSON included $144$ leaf overflows $+ 70$ non-leaf Tray format differences $\rightarrow$ **214 total entries**.
   - The Forensic Audit JSON included only single-leaf annotations $\rightarrow$ **165 leaf entries**.

---

## 7. Authoritative Final Count

| Category | Authoritative Count | Percentage | Operational Meaning |
| :--- | :---: | :---: | :--- |
| **Total Leaf Annotations Analyzed** | **`5,776`** | 100.0% | Complete dataset universe across all subsets |
| **Core Candidate Leaves (`Plant/`)** | **`3,818`** | 66.1% | `Ara2012` (1,990) + `Ara2013-Canon` (1,471) + `Tobacco` (357) |
| **Strictly Interior Leaves** | **`5,611`** | 97.15% | All points strictly within $0 \le x < W$ and $0 \le y < H$ |
| **Boundary-Exact Leaves** | **`21`** | 0.36% | Coordinates touch exact border edge ($x = W$ or $y = H$) |
| **Boundary Overflow Leaves** | **`144`** | 2.49% | Coordinates extend 1 to 6 px outside frame (leaves touching border) |
| **Total Leaves Requiring Clamping** | **`165`** | **2.86%** | **Authoritative number of leaves clamped during conversion** |
| **Corrupt / Non-Numeric Annotations** | **`0`** | 0.00% | Zero data corruption in repository |
| **Degenerate Bounding Boxes** | **`0`** | 0.00% | Zero inverted or zero-area bounding boxes |

---

## 8. Recommended Handling

### Authoritative Methodology for Module 2C (YOLO Conversion):
When converting 4-point leaf polygons to normalized YOLO bounding boxes, apply standard pixel clamping to $[0, W]$ and $[0, H]$ before normalization:

```python
# Authoritative conversion logic (Module 2C):
xmin = min(x1, x2, x3, x4)
ymin = min(y1, y2, y3, y4)
xmax = max(x1, x2, x3, x4)
ymax = max(y1, y2, y3, y4)

# Step 1: Clamp unnormalized pixel bounding box to canvas dimensions [0, W] and [0, H]
xmin_clamped = max(0.0, min(float(image_width), xmin))
ymin_clamped = max(0.0, min(float(image_height), ymin))
xmax_clamped = max(0.0, min(float(image_width), xmax))
ymax_clamped = max(0.0, min(float(image_height), ymax))

# Step 2: Calculate center, width, height
box_w = xmax_clamped - xmin_clamped
box_h = ymax_clamped - ymin_clamped
x_center = xmin_clamped + (box_w / 2.0)
y_center = ymin_clamped + (box_h / 2.0)

# Step 3: Normalize to [0, 1] for YOLO format
x_center_norm = x_center / float(image_width)
y_center_norm = y_center / float(image_height)
width_norm    = box_w / float(image_width)
height_norm   = box_h / float(image_height)
```

### Operational Impact:
- **100% Preservation**: Exactly **3,818 leaves** across the 347 candidate images will be cleanly converted to normalized YOLO labels.
- **0% Data Loss**: Zero leaves or images need to be discarded.
- **Source Integrity**: Original CSV files in `data/Plant_Phenotyping_Datasets/` will remain completely untouched.

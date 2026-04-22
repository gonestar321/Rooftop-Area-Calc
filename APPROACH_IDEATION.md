# Rooftop Isolation Approaches for Red-Pin Based Area Calculation

## Context

The goal is to receive a satellite/maps image with a red pin marker, isolate only the
rooftop that the pin points to, and feed that isolated rooftop into the U-Net for
suitable PV area calculation.

The U-Net handles segmentation well. The gap is Step 1: isolating the correct building.
This document details two approaches to solve that gap.

---

## Approach A — SAM (Segment Anything Model)

### What SAM is
Meta's Segment Anything Model is a promptable segmentation model. Given an image and a
"prompt" (a point, a box, or a mask), it returns a high-quality segmentation mask of the
object at that location. It was trained on 1 billion masks and generalizes to new domains
without fine-tuning.

### Why it fits this problem
The red pin gives you an (x, y) pixel coordinate. SAM accepts exactly that — a point
prompt — and returns the mask of the object under that point. In a satellite image, the
object under the pin is the rooftop. You get a clean polygon with no training required.

---

### Step-by-Step Pipeline

```
1. Receive satellite image + red pin location
          ↓
2. Detect red pin pixel coordinates (x, y)
          ↓
3. Feed image + (x, y) into SAM as a point prompt
          ↓
4. SAM returns binary mask of the rooftop under the pin
          ↓
5. Crop image to that mask (zero out everything else)
          ↓
6. Feed cropped rooftop into U-Net
          ↓
7. Count suitable pixels × 0.0625 m² = area in m²
```

---

### Step 2 in Detail — Detecting the Red Pin Coordinates

The red pin from Google Maps has a very specific color signature (bright red, often with
a white/dark shadow). You can detect it reliably with HSV color thresholding:

```python
import cv2
import numpy as np

def find_pin_location(image_bgr):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Red wraps around in HSV — need two ranges
    lower_red_1 = np.array([0, 150, 150])
    upper_red_1 = np.array([10, 255, 255])
    lower_red_2 = np.array([160, 150, 150])
    upper_red_2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
    mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    # Find centroid of the red blob (the pin head)
    moments = cv2.moments(red_mask)
    if moments["m00"] == 0:
        raise ValueError("No red pin detected in image")

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])

    # The pin points to a location slightly BELOW its centroid
    # Adjust downward by ~10-15% of pin blob height to get the tip
    _, _, _, h = cv2.boundingRect(red_mask)
    tip_y = cy + int(h * 0.4)

    return (cx, tip_y)
```

---

### Step 3 in Detail — Running SAM with Point Prompt

```python
from segment_anything import SamPredictor, sam_model_registry
import numpy as np

# Load SAM once at startup
sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h.pth")
predictor = SamPredictor(sam)

def segment_rooftop_with_sam(image_rgb, pin_xy):
    predictor.set_image(image_rgb)

    input_point = np.array([list(pin_xy)])   # shape (1, 2)
    input_label = np.array([1])              # 1 = foreground point

    masks, scores, _ = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True                # returns 3 candidate masks
    )

    # Pick the mask with highest confidence score
    best_mask = masks[np.argmax(scores)]     # shape (H, W), boolean
    return best_mask
```

SAM returns 3 candidate masks (small, medium, large object). For a rooftop you typically
want the medium one — you can either pick by score or by area heuristic (filter out
masks smaller than 500px or larger than 80% of image).

---

### Step 4-7 in Detail — Crop and Feed into U-Net

```python
def calculate_rooftop_area(image_rgb, sam_mask, unet_model, pixel_size_m2=0.0625):
    # Apply SAM mask — zero out everything except the rooftop
    isolated = image_rgb.copy()
    isolated[~sam_mask] = 0

    # Resize to 250x250 (U-Net input size)
    resized = cv2.resize(isolated, (250, 250))

    # Normalize (use same mean/std as training)
    mean = np.array([0.4066, 0.4768, 0.4383])
    std  = np.array([0.2290, 0.2084, 0.2190])
    tensor = (resized / 255.0 - mean) / std

    # Forward pass through U-Net
    import torch
    inp = torch.tensor(tensor).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        output = unet_model(inp)
        pred_mask = (torch.sigmoid(output) > 0.5).squeeze().numpy()

    # Count suitable pixels and convert to m²
    suitable_pixels = pred_mask.sum()
    area_m2 = suitable_pixels * pixel_size_m2
    return area_m2
```

---

### Pros of SAM

- **No training required** — works out of the box on satellite images
- **Handles irregular rooftop shapes** extremely well
- **Point prompt is natural** — the pin coordinate maps directly to SAM's input
- **State of the art quality** — Meta trained it on 1B masks
- **Handles occlusions, shadows, adjacent buildings** better than flood fill
- **Model is open source** — free to use, can run locally

### Cons of SAM

- **Heavy model** — `vit_h` (best quality) is 2.4 GB; `vit_b` (smallest) is 375 MB
- **Slow on CPU** — needs a GPU for real-time use (~0.05s on GPU, ~3-10s on CPU)
- **Extra dependency** — adds `segment-anything` + a large checkpoint download
- **May segment the wrong object** — if pin tip lands on a tree/shadow instead of roof,
  SAM will segment that object instead
- **Pin tip detection needs to be precise** — ~5px error can point to wrong building

### Best suited for
Production backend where you have GPU, need high accuracy, and want clean isolated
rooftop polygons for downstream processing.

---
---

## Approach B — Color Detection + Flood Fill

### What it is
A classical computer vision approach. No ML model needed beyond the U-Net you already
have. The idea:
1. Find the red pin using color thresholding (HSV)
2. From the pin tip, use flood fill or contour detection to grow outward and detect the
   rooftop boundary
3. Use that boundary as a mask
4. Feed into U-Net

This approach works entirely with OpenCV — no new models, no extra downloads.

---

### Step-by-Step Pipeline

```
1. Receive satellite image + (optionally) known pin color
          ↓
2. Detect red pin pixel coordinates using HSV thresholding
          ↓
3. From pin tip, move downward until you hit a non-pin-colored pixel (roof surface)
          ↓
4. Seed a flood fill from that roof pixel
          ↓
5. Flood fill grows to cover the contiguous rooftop region
          ↓
6. Use flood fill result as mask
          ↓
7. Feed masked image into U-Net → area calculation
```

---

### Step 2 — Detect Pin Location (same as SAM approach)

```python
def find_pin_tip(image_bgr):
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    lower_red_1 = np.array([0, 150, 150])
    upper_red_1 = np.array([10, 255, 255])
    lower_red_2 = np.array([160, 150, 150])
    upper_red_2 = np.array([180, 255, 255])

    mask = cv2.bitwise_or(
        cv2.inRange(hsv, lower_red_1, upper_red_1),
        cv2.inRange(hsv, lower_red_2, upper_red_2)
    )

    # Find the LOWEST red pixel — that's the pin tip
    coords = np.column_stack(np.where(mask > 0))  # (row, col)
    if len(coords) == 0:
        raise ValueError("No red pin found")

    tip_row = coords[:, 0].max()                  # bottommost red pixel
    tip_col = int(coords[coords[:, 0] == tip_row, 1].mean())
    return (tip_col, tip_row)                      # (x, y) format
```

---

### Step 3-4 — Walk Down from Pin Tip to Roof Surface

The pin floats above the building. You need to walk downward from the pin tip until you
land on actual roof pixels (not pin-colored, not sky/road colored):

```python
def find_roof_seed(image_bgr, pin_tip_xy, search_radius=30):
    x, y = pin_tip_xy
    h, w = image_bgr.shape[:2]

    # Walk downward from pin tip until we hit a non-red, non-sky pixel
    for dy in range(0, search_radius):
        row = min(y + dy, h - 1)
        pixel_bgr = image_bgr[row, x]
        pixel_hsv = cv2.cvtColor(
            pixel_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV
        )[0, 0]

        h_val, s_val, v_val = pixel_hsv
        is_red   = (h_val < 10 or h_val > 160) and s_val > 100
        is_sky   = v_val > 220 and s_val < 30       # bright white/light blue
        is_road  = v_val < 80                        # very dark (asphalt)

        if not is_red and not is_sky and not is_road:
            return (x, row)

    return (x, y + search_radius)                   # fallback
```

---

### Step 5 — Flood Fill from Roof Seed

OpenCV's `floodFill` fills outward from a seed pixel to all connected pixels within a
color tolerance. This is how "paint bucket" tools work.

```python
def flood_fill_rooftop(image_bgr, seed_xy, tolerance=30):
    h, w = image_bgr.shape[:2]
    flood_image = image_bgr.copy()

    # Mask must be 2px larger than image for floodFill
    fill_mask = np.zeros((h + 2, w + 2), np.uint8)

    # Fill color (we pick something not in image, e.g. bright magenta)
    fill_color = (255, 0, 255)

    flags = (
        cv2.FLOODFILL_MASK_ONLY |          # write to mask, not image
        cv2.FLOODFILL_FIXED_RANGE |        # compare against seed pixel, not neighbors
        (255 << 8)                         # fill mask with value 255
    )

    lo_diff = (tolerance, tolerance, tolerance)
    hi_diff = (tolerance, tolerance, tolerance)

    cv2.floodFill(
        flood_image, fill_mask, seed_xy,
        fill_color, lo_diff, hi_diff, flags
    )

    # Trim the 1px border added by floodFill
    rooftop_mask = fill_mask[1:-1, 1:-1].astype(bool)
    return rooftop_mask
```

The `tolerance` parameter is critical:
- Too low (< 10): flood fill stops at the first shadow/texture variation on the roof
- Too high (> 60): flood fill bleeds into adjacent buildings, sky, or road
- Sweet spot: **20-35** for typical satellite imagery

---

### Step 6 — Post-process the Mask

Raw flood fill can be noisy. Clean it up:

```python
def clean_mask(raw_mask):
    mask_uint8 = raw_mask.astype(np.uint8) * 255

    # Fill small holes inside the rooftop
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)

    # Remove small disconnected blobs (keep only largest region)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if num_labels <= 1:
        return closed.astype(bool)

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    clean = (labels == largest).astype(np.uint8) * 255

    return clean.astype(bool)
```

---

### Step 7 — Feed into U-Net (same as SAM approach)

```python
def calculate_area_flood_fill(image_rgb, rooftop_mask, unet_model, pixel_size_m2=0.0625):
    isolated = image_rgb.copy()
    isolated[~rooftop_mask] = 0

    resized = cv2.resize(isolated, (250, 250))

    mean = np.array([0.4066, 0.4768, 0.4383])
    std  = np.array([0.2290, 0.2084, 0.2190])
    tensor = (resized / 255.0 - mean) / std

    import torch
    inp = torch.tensor(tensor).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        output = unet_model(inp)
        pred_mask = (torch.sigmoid(output) > 0.5).squeeze().numpy()

    return pred_mask.sum() * pixel_size_m2
```

---

### Pros of Flood Fill

- **No extra model** — pure OpenCV, works anywhere
- **Fast** — runs in milliseconds even on CPU
- **Lightweight** — no extra downloads, no GPU needed
- **Fully explainable** — easy to debug visually
- **Simple to implement** — ~100 lines of standard OpenCV code

### Cons of Flood Fill

- **Tolerance is fragile** — one value won't work for all image types (shadowed roofs,
  colorful roofs, low-contrast images will all need tuning)
- **Bleeds across boundaries** — flat-roof buildings sharing a wall confuse it badly
- **Fails on complex rooftops** — multi-level roofs, strong shadows, skylights cause
  fragmentation
- **No semantic understanding** — it fills by color, not by "what is a rooftop"
- **Needs clean satellite imagery** — Google Maps screenshots with UI overlays
  (labels, roads colored differently) can throw off the fill

### Best suited for
Quick prototype or lightweight deployment where you can't run a GPU and your input images
are clean, consistent satellite tiles with high contrast between rooftops and surroundings.

---
---

## Side-by-Side Comparison

| Dimension              | SAM                              | Flood Fill                        |
|------------------------|----------------------------------|-----------------------------------|
| Accuracy               | Very high                        | Medium (depends on roof contrast) |
| Speed (CPU)            | 3–10 seconds per image           | < 50 milliseconds                 |
| Speed (GPU)            | ~50 milliseconds                 | Not applicable                    |
| Model size             | 375 MB – 2.4 GB                  | Zero (OpenCV built-in)            |
| Setup complexity       | Medium (download checkpoint)     | Low (already have OpenCV)         |
| Handles shadows        | Yes                              | Poorly                            |
| Handles adjacent roofs | Yes                              | Poorly                            |
| Handles irregular shape| Yes                              | Partially                         |
| Works without GPU      | Technically yes, but slow        | Yes, fast                         |
| Tuning required        | Minimal (pin detection only)     | Yes (tolerance per image type)    |
| Production readiness   | High                             | Medium                            |

---

## Recommendation

**Prototype with Flood Fill first** — it's 100 lines of OpenCV you can build in a day,
lets you validate the overall pipeline end-to-end, and has no dependencies beyond what
you already have.

**Then swap in SAM** once you hit the accuracy ceiling of flood fill (complex rooftops,
shadows, flat terraces shared between buildings). SAM slotted in at Step 4 with the exact
same interface — the rest of the pipeline is unchanged.

A hybrid is also viable: try flood fill first, and only invoke SAM if the flood fill
mask is fragmented (too many disconnected regions or area too small).

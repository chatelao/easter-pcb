#!/usr/bin/env python3
"""Non-destructive in-place pinhole cleaner for gold leaves on bunny-front-black-gold.

Preserves every original curved stem, curl, leaf position, flower, berry cluster,
border arc, and intentional open gold ring exactly where it is. Inside each leaf
sprig bounding box (mirrored symmetrically across X0 = 749.5), fills only:
  - tiny interior pinholes (area <= 42 px^2 at 2x), and
  - elongated interior vein cracks (area <= 160 px^2 and circularity < 0.72 at 2x).

Intentional circular open gold rings (larger and round, circularity >= 0.72) are
never touched.
"""

import cv2
import numpy as np

X0 = 749.5


def _fill_leaf_pinholes_in_box(
    gold_mask: np.ndarray,
    box_1x: tuple[int, int, int, int],
    scale: float = 2.0,
    max_tiny_area: int = 42,
    max_crack_area: int = 160,
    max_crack_circularity: float = 0.72,
) -> int:
    """Fill tiny interior specks and elongated vein cracks inside a bounding box."""
    x0, y0, x1, y1 = box_1x
    h_full, w_full = gold_mask.shape
    ix0 = max(0, int(round(x0 * scale)))
    iy0 = max(0, int(round(y0 * scale)))
    ix1 = min(w_full, int(round(x1 * scale)))
    iy1 = min(h_full, int(round(y1 * scale)))
    if ix1 <= ix0 or iy1 <= iy0:
        return 0

    roi = gold_mask[iy0:iy1, ix0:ix1]
    inv = cv2.bitwise_not(roi)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    rh, rw = roi.shape
    filled = 0
    for i in range(1, num):
        bx, by, bw, bh, area = stats[i]
        # Skip exterior background connected to the ROI border
        if bx == 0 or by == 0 or bx + bw == rw or by + bh == rh:
            continue
        if area <= max_tiny_area:
            roi[labels == i] = 255
            filled += 1
        elif area <= max_crack_area:
            comp = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            perim = cv2.arcLength(contours[0], True)
            circ = (4.0 * np.pi * area) / max(1.0, perim * perim)
            if circ < max_crack_circularity:
                roi[labels == i] = 255
                filled += 1
    return filled


def _mirror_box(box_1x: tuple[int, int, int, int], x0: float = X0) -> tuple[int, int, int, int]:
    lx0, ly0, lx1, ly1 = box_1x
    return (int(round(2.0 * x0 - lx1)), ly0, int(round(2.0 * x0 - lx0)), ly1)


# Bounding boxes in 1x (1500x2000) coordinates for the left side; each is mirrored across X0.
LEFT_LEAF_BOXES = [
    (630, 460, 700, 640),    # 1. Inner ear vertical sprig
    (500, 545, 605, 660),    # 2. Lower outer ear sprig
    (650, 665, 750, 790),    # 3. Forehead arching garland
    (465, 910, 595, 1060),   # 4. Sweeping cheek leafy scroll
    (585, 1225, 650, 1350),  # 5. Chest-egg flanking sprig
    (300, 1740, 520, 1850),  # 6. Foot leafy spray & curl
]


def apply_leaves_polish(gold_mask: np.ndarray, scale: float = 2.0) -> None:
    """Fill dark interior pinholes inside all gold leaf sprigs without moving any shapes."""
    scale_area = (scale / 2.0) ** 2
    max_tiny = max(1, int(round(26 * scale_area)))
    max_crack = max(1, int(round(160 * scale_area)))
    for box in LEFT_LEAF_BOXES:
        _fill_leaf_pinholes_in_box(gold_mask, box, scale=scale, max_tiny_area=max_tiny, max_crack_area=max_crack)
        _fill_leaf_pinholes_in_box(
            gold_mask, _mirror_box(box), scale=scale, max_tiny_area=max_tiny, max_crack_area=max_crack
        )

#!/usr/bin/env python3
"""Non-destructive in-place pinhole & vein-crack cleaner for bunny-side-purple-gold.

Preserves every original crocus, lily-of-the-valley stem, bell, leaf, egg motif,
bird nest twig, butterfly, and circular border scallop ring exactly where it is.
Inside each motif bounding box, fills only:
  - tiny interior pinholes (area <= 26 px^2 at 2x), and
  - elongated interior vein cracks (area <= 160 px^2 and circularity < 0.72 at 2x).

Intentional circular open gold rings and scallop border rings (circularity >= 0.72)
are never filled.
"""

import cv2
import numpy as np


def _fill_pinholes_in_box(
    gold_mask: np.ndarray,
    box_1x: tuple[int, int, int, int],
    scale: float = 2.0,
    max_tiny_area: int = 26,
    max_crack_area: int = 160,
    max_crack_circularity: float = 0.72,
) -> int:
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


# Bounding boxes in 1x (1500x2000) coordinates covering interior gold flora,
# crocuses, lilies-of-the-valley, muzzle Y, eggs, and nest (excluding outer scallop rings).
PURPLE_FLORA_BOXES_1X = [
    (440, 210, 650, 660),    # Left ear lily-of-the-valley sprig
    (610, 285, 895, 705),    # Right ear lily-of-the-valley + crocus
    (165, 675, 480, 995),    # Forehead lily-of-the-valley + muzzle Y
    (410, 760, 645, 1110),   # Cheek/neck lily-of-the-valley + crocus
    (290, 1150, 560, 1560),  # Chest crocus pair
    (495, 1340, 660, 1560),  # Chest egg
    (360, 1510, 610, 1795),  # Front leg lily-of-the-valley
    (790, 1020, 1130, 1295), # Upper back eggs (2)
    (835, 1350, 1095, 1545), # Bird nest & 3 eggs
    (755, 1495, 935, 1705),  # Lower-left hip egg
    (975, 1530, 1165, 1730), # Lower-right hip egg
    (1125, 1405, 1365, 1715),# Tail lily-of-the-valley + crocus
]


def apply_leaves_polish_purple(gold_mask: np.ndarray, scale: float = 2.0) -> int:
    """Fill dark interior pinholes & elongated cracks inside gold flora without moving shapes."""
    scale_area = (scale / 2.0) ** 2
    max_tiny = max(1, int(round(26 * scale_area)))
    max_crack = max(1, int(round(160 * scale_area)))
    total = 0
    for box in PURPLE_FLORA_BOXES_1X:
        total += _fill_pinholes_in_box(
            gold_mask, box, scale=scale, max_tiny_area=max_tiny, max_crack_area=max_crack
        )
    return total

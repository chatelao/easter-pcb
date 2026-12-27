#!/usr/bin/env python3
"""Enforce crisp, uniform clearance between white scalloped lace borders and gold copper
on bunny-front-black-gold without disturbing intentional white-touching-gold botanical elements.

Uses a slightly smoothed 3 px (at 2x = 1.5 px in 1x SVG) dilation of gold_mask so the
clearance seam stays silky-smooth and prevents white silkscreen from bleeding flat against
gold lines (ears, eyes, muzzle/nose, cheeks, paws, feet).
"""

import cv2
import numpy as np

X0_1X = 749.5

# Left-side 1x bounding boxes (mirrored across X0_1X) for intentional botanical white
# elements that legitimately sit right up against gold stems, sepals, or daisy centers.
_PROTECTED_LEFT_BOXES_1X = [
    (430, 150, 495, 220),    # Ear tip white daisy
    (540, 290, 625, 395),    # Upper ear white daisies
    (615, 650, 675, 710),    # Forehead upper white daisy
    (585, 672, 628, 718),    # Forehead mid white daisy
    (560, 720, 604, 765),    # Forehead lower white daisy
    (515, 930, 580, 1005),   # Cheek white flower bud
    (570, 1000, 610, 1070),  # Cheek lower white teardrop bud
    (495, 1340, 635, 1465),  # Front paw white twig buds
    (375, 1510, 470, 1595),  # Hip/side egg white daisies
    (420, 1650, 565, 1765),  # Ankle white twig carrying gold leaves
    (715, 1740, 785, 1810),  # Bottom center white daisy
]


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def apply_white_border_clearance(
    gold_mask: np.ndarray,
    white_mask: np.ndarray,
    scale: float = 2.0,
    gap_px_2x: int = 3,
) -> np.ndarray:
    """Return white_mask with a crisp, smooth clearance from gold_mask outside protected zones."""
    h, w = gold_mask.shape
    prot = np.zeros((h, w), dtype=np.uint8)
    for x0, y0, x1, y1 in _PROTECTED_LEFT_BOXES_1X:
        cv2.rectangle(prot, (int(round(x0 * scale)), int(round(y0 * scale))),
                      (int(round(x1 * scale)), int(round(y1 * scale))), 255, -1)
        mx0 = int(round((2.0 * X0_1X - x1) * scale))
        mx1 = int(round((2.0 * X0_1X - x0) * scale))
        cv2.rectangle(prot, (mx0, int(round(y0 * scale))), (mx1, int(round(y1 * scale))), 255, -1)

    r = max(1, int(round(gap_px_2x * (scale / 2.0))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    g_dil = cv2.dilate(gold_mask, k)
    # Light Gaussian smooth so the clearance edge follows smooth arcs without staircasing
    g_dil = (cv2.GaussianBlur(g_dil, (5, 5), 1.1) > 127).astype(np.uint8) * 255

    out = white_mask.copy()
    cut = (g_dil > 0) & (prot == 0)
    out[cut] = 0

    # Remove tiny disconnected white crumbs left behind when clearing tight edges
    min_crumb = max(8, int(round(28 * (scale / 2.0) ** 2)))
    out = _remove_small_components(out, min_area=min_crumb)
    return out

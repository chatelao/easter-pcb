#!/usr/bin/env python3
"""Targeted ornament cleanup for bunny-side-purple-gold.

  1. Removes the stray gold fleck inside the white eye cavity (~336, 818) and
     gently smooths the eye's white outline and inner blossom.
  2. Removes stray glossy-purple specular streaks that leaked into silkscreen-white
     outside the genuine white botanical/ornamental motif zones.
  3. Applies gentle 2 px (2x) clearance where white silkscreen accidentally touches
     gold borders, while protecting the eye and ear pearl chain.
"""

import cv2
import numpy as np


# 1x bounding boxes of genuine white silkscreen motifs on bunny-side-purple-gold.
# Any white pixels outside these boxes are stray glossy purple specular streaks.
WHITE_MOTIF_BOXES_1X = [
    (610, 280, 930, 735),    # Right ear inner white pearl chain & white sprig
    (255, 745, 465, 890),    # Eye white outline & inner white daisy
    (240, 995, 610, 1225),   # Neck/shoulder white floral garland & under-chin arc
    (240, 1210, 365, 1365),  # Left chest white accent sprig
    (590, 990, 855, 1240),   # Upper back white floral spray
    (1070, 1130, 1185, 1245),# Right back small white daisy
    (820, 1290, 1005, 1420), # White sprig curving above bird nest
    (360, 1665, 500, 1805),  # Front paw small white blossom
]


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def clean_eye(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0) -> None:
    """Remove stray gold reflection fleck inside the purple eye and smooth the white eye outline."""
    # Clear the tiny warm gold fleck in the left corner of the eye (exact location in 1x ~ (325, 822))
    cv2.ellipse(
        gold_mask,
        (int(round(326 * scale)), int(round(820 * scale))),
        (int(round(18 * scale)), int(round(14 * scale))),
        -25, 0, 360, 0, -1,
    )

    # Gently smooth the eye's white outline + inner daisy to eliminate tiny pinholes/breaks
    h, w = white_mask.shape
    ix0, iy0 = max(0, int(round(255 * scale))), max(0, int(round(745 * scale)))
    ix1, iy1 = min(w, int(round(465 * scale))), min(h, int(round(890 * scale)))
    roi = white_mask[iy0:iy1, ix0:ix1]
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, k3)
    roi = (cv2.GaussianBlur(roi, (3, 3), 0.7) > 120).astype(np.uint8) * 255
    white_mask[iy0:iy1, ix0:ix1] = roi


def clean_white_speculars(white_mask: np.ndarray, scale: float = 2.0) -> None:
    """Keep white silkscreen strictly inside the genuine white motif zones."""
    h, w = white_mask.shape
    keep = np.zeros((h, w), dtype=np.uint8)
    for x0, y0, x1, y1 in WHITE_MOTIF_BOXES_1X:
        cv2.rectangle(
            keep,
            (max(0, int(round(x0 * scale))), max(0, int(round(y0 * scale)))),
            (min(w, int(round(x1 * scale))), min(h, int(round(y1 * scale)))),
            255, -1,
        )
    white_mask[keep == 0] = 0


def apply_gentle_white_clearance(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0) -> None:
    """Ensure crisp 2 px (2x) separation where stray white tendrils touch gold borders."""
    h, w = gold_mask.shape
    prot = np.zeros((h, w), dtype=np.uint8)
    # Protect eye and right ear pearl chain from clearance erosion
    for x0, y0, x1, y1 in ((255, 745, 465, 890), (610, 280, 930, 735)):
        cv2.rectangle(
            prot,
            (int(round(x0 * scale)), int(round(y0 * scale))),
            (int(round(x1 * scale)), int(round(y1 * scale))),
            255, -1,
        )
    r = max(1, int(round(2 * (scale / 2.0))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    g_dil = cv2.dilate(gold_mask, k)
    g_dil = (cv2.GaussianBlur(g_dil, (3, 3), 0.8) > 127).astype(np.uint8) * 255
    white_mask[(g_dil > 0) & (prot == 0)] = 0
    white_mask[gold_mask > 0] = 0

    min_area = max(12, int(round(45 * (scale / 2.0) ** 2)))
    cleaned = _remove_small_components(white_mask, min_area=min_area)
    white_mask[:] = cleaned


def apply_ornaments_polish_purple(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0) -> None:
    """Run all targeted ornament polish passes on bunny-side-purple-gold."""
    clean_eye(gold_mask, white_mask, scale=scale)
    clean_white_speculars(white_mask, scale=scale)
    apply_gentle_white_clearance(gold_mask, white_mask, scale=scale)

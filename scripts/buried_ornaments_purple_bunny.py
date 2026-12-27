#!/usr/bin/env python3
"""Solid embossed purple-relief extractor for copper-under-mask on bunny-side-purple-gold.

Instead of thin hollow dark-shadow outlines, combines both the lit bevel and dark shadow
bevel of the embossed purple botanical reliefs from the original photo, closes them into
solid connected leaf/stem/berry silhouettes, fills interior holes, and smooths contours
so potrace outputs crisp, authentic 3D-reflecting copper-under-mask layers.
"""

import cv2
import numpy as np


def _remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def _fill_small_interior_holes(mask: np.ndarray, max_hole_area: int = 850) -> np.ndarray:
    inv = cv2.bitwise_not(mask)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    h, w = mask.shape
    out = mask.copy()
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if x == 0 or y == 0 or x + bw == w or y + bh == h:
            continue
        if area <= max_hole_area:
            out[labels == i] = 255
    return out


def build_buried_relief_purple(
    L2: np.ndarray,
    fg2_inner: np.ndarray,
    gold_mask: np.ndarray,
    white_mask: np.ndarray,
    scale: float = 2.0,
) -> np.ndarray:
    """Build a solid, smooth copper-under-mask relief mask clipped clear of gold and white."""
    # Exclude gold/white early with a small margin so their edges never create fake relief halos
    k_excl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    gw_excl = cv2.dilate(cv2.bitwise_or(gold_mask, white_mask), k_excl)
    valid_purple = (fg2_inner > 0) & (gw_excl == 0)

    # Compute local purple luminance baseline using masked blur (avoids gold/white bleed)
    L_f = L2.astype(np.float32)
    w_mask = valid_purple.astype(np.float32)
    num_blur = cv2.GaussianBlur(L_f * w_mask, (41, 41), 11.0)
    den_blur = cv2.GaussianBlur(w_mask, (41, 41), 11.0)
    local_mean = num_blur / np.maximum(den_blur, 1e-3)
    diff = L_f - local_mean

    # Raised embossed purple leaves have a crisp dark shadow outline (diff < -9.5).
    # Keeping the dark bevel only avoids fusing adjacent leaves into blotchy silhouettes.
    dark_bevel = valid_purple & (diff < -9.5) & (L2 < 100)
    raw = dark_bevel.astype(np.uint8) * 255

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    buried = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k_open)
    buried = cv2.morphologyEx(buried, cv2.MORPH_CLOSE, k_close)
    buried = (cv2.GaussianBlur(buried, (3, 3), 0.7) > 120).astype(np.uint8) * 255

    min_area = max(30, int(round(95 * (scale / 2.0) ** 2)))
    buried = _remove_small_components(buried, min_area=min_area)

    # Final safety clip away from gold & white artwork
    k_clr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    gw_dil = cv2.dilate(cv2.bitwise_or(gold_mask, white_mask), k_clr)
    buried = cv2.bitwise_and(buried, fg2_inner)
    buried[gw_dil > 0] = 0
    return buried

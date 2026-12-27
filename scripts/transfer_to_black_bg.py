#!/usr/bin/env python3
"""Transfer bunny-side-white-floral and bunny-side-white-geometric original photos
to a pure black (#000000) background using their refined silhouette masks.

Removes the dark slate stone background, preserves the triangular ear gap and exact
circular hanging hole cutout, and saves high-quality JPEGs in place under Images/.
"""

import cv2
import numpy as np


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask)
    out[labels == largest] = 255
    return out


def extract_clean_alpha(rgb1: np.ndarray) -> np.ndarray:
    """Return a smooth float32 [0..1] foreground alpha mask matching the refine_* scripts."""
    h1, w1, _ = rgb1.shape
    hsv1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2HSV)
    lab1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2LAB).astype(np.float32)
    L1, b1_lab = lab1[:, :, 0], lab1[:, :, 2]
    sat1 = hsv1[:, :, 1]
    r1, bl1 = rgb1[:, :, 0].astype(np.int16), rgb1[:, :, 2].astype(np.int16)

    # White PCB body is bright (L > 118) or warm gold bevel (b* > 138 or R-B > 25)
    raw_fg = ((L1 > 118) | (b1_lab > 138) | ((r1 - bl1) > 25)).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg1 = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, k3)
    fg1 = keep_largest_component(fg1)
    fg1 = cv2.morphologyEx(fg1, cv2.MORPH_CLOSE, k5)

    # Fill interior holes except the compact triangular ear gap between the ears
    inv1 = cv2.bitwise_not(fg1)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(inv1, connectivity=8)
    clean_fg1 = np.full((h1, w1), 255, dtype=np.uint8)
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if x == 0 or y == 0 or x + bw == w1 or y + bh == h1:
            clean_fg1[labels == i] = 0
        elif (
            1500 < area < 9000
            and bw < 105
            and bh < 185
            and 580 < centroids[i][0] < 720
            and 290 < centroids[i][1] < 480
        ):
            if float(np.median(L1[labels == i])) < 115 and float(np.median(sat1[labels == i])) < 55:
                clean_fg1[labels == i] = 0

    # Smooth 2x contour + exact circular hanging hole cutout concentric with gold pad
    hole_cx, hole_cy, hole_r = 702.5, 273.0, 37.0
    fg2 = cv2.resize(clean_fg1, (w1 * 2, h1 * 2), interpolation=cv2.INTER_CUBIC)
    cv2.circle(fg2, (int(round(hole_cx * 2)), int(round(hole_cy * 2))), int(round(hole_r * 2)), 0, thickness=-1)
    fg2 = cv2.GaussianBlur(fg2, (9, 9), 2.0)
    fg2 = (fg2 > 127).astype(np.uint8) * 255

    # Slightly feather edge (~0.75 px at 1x) when downsampling to avoid harsh staircasing
    alpha = cv2.resize(fg2, (w1, h1), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    alpha = np.where(alpha < 0.04, 0.0, alpha)
    alpha = np.where(alpha > 0.96, 1.0, alpha)
    return alpha


def process_image(name: str) -> None:
    path = f"Images/{name}.jpg"
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    alpha = extract_clean_alpha(rgb)

    out_rgb = (rgb.astype(np.float32) * alpha[:, :, None]).round().clip(0, 255).astype(np.uint8)
    # Guarantee pure black (0, 0, 0) everywhere outside the silhouette
    out_rgb[alpha == 0.0] = 0

    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 98])
    bg_pct = 100.0 * float(np.count_nonzero(alpha == 0.0)) / alpha.size
    print(f"Updated {path} ({rgb.shape[1]}x{rgb.shape[0]}, pure black bg: {bg_pct:.1f}%)")


def main() -> None:
    for name in ("bunny-side-white-floral", "bunny-side-white-geometric"):
        process_image(name)


if __name__ == "__main__":
    main()

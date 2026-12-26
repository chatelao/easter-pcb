#!/usr/bin/env python3
"""Parametric cubic-Bezier flower & butterfly refiner for bunny-front-black-gold.

Cleanly replaces noisy/blobby auto-traced butterflies, white daisies, and gold
rosette flowers in `gold_mask` and `white_mask` (at 2x = 3000x4000) with crisp,
symmetrical, anatomically clean Bezier shapes while preserving surrounding stems,
lace, and egg borders untouched.
"""

import math
import cv2
import numpy as np

X0 = 749.5


def mirror_pt(pt, x0: float = X0):
    return (2.0 * x0 - pt[0], pt[1])


def eval_cubic(ctrl, n: int = 28):
    p0, p1, p2, p3 = ctrl
    ts = np.linspace(0.0, 1.0, n)
    pts = []
    for t in ts:
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def draw_rounded_petal(canvas: np.ndarray, base, tip, half_w: float, scale: float = 2.0, value: int = 255):
    """Draw a plump rounded botanical petal (ideal for daisies & rosette flowers)."""
    dx = tip[0] - base[0]
    dy = tip[1] - base[1]
    L = math.hypot(dx, dy)
    if L < 1e-3:
        return
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux

    # Teardrop/rounded daisy petal: slightly narrower at base, full rounded tip
    c1_l = (base[0] + ux * L * 0.25 + nx * half_w * 0.85, base[1] + uy * L * 0.25 + ny * half_w * 0.85)
    c2_l = (base[0] + ux * L * 0.88 + nx * half_w * 1.05, base[1] + uy * L * 0.88 + ny * half_w * 1.05)

    c1_r = (base[0] + ux * L * 0.88 - nx * half_w * 1.05, base[1] + uy * L * 0.88 - ny * half_w * 1.05)
    c2_r = (base[0] + ux * L * 0.25 - nx * half_w * 0.85, base[1] + uy * L * 0.25 - ny * half_w * 0.85)

    side_l = eval_cubic((base, c1_l, c2_l, tip), 24)
    side_r = eval_cubic((tip, c1_r, c2_r, base), 24)
    poly = np.array([[int(round(px * scale)), int(round(py * scale))] for px, py in (side_l + side_r)], dtype=np.int32)
    cv2.fillPoly(canvas, [poly], value, lineType=cv2.LINE_AA)


def stamp_white_daisy(
    gold_mask: np.ndarray,
    white_mask: np.ndarray,
    center,
    n_petals: int,
    r_in: float,
    r_out: float,
    petal_w: float,
    gold_r: float,
    clear_r: float = None,
    scale: float = 2.0,
    mirror: bool = True,
):
    """Replace a white-petal / gold-center daisy cleanly on both masks."""
    def _one(c):
        cx, cy = c
        cr = clear_r if clear_r is not None else (r_out + 1.5)
        # Clear old white blob inside flower disk; only clear old gold right at the center
        cv2.circle(white_mask, (int(round(cx * scale)), int(round(cy * scale))), int(round(cr * scale)), 0, -1)
        cv2.circle(gold_mask, (int(round(cx * scale)), int(round(cy * scale))), int(round((r_in + 2.0) * scale)), 0, -1)

        # Draw crisp evenly-spaced white petals
        for k in range(n_petals):
            ang = (2.0 * math.pi * k) / n_petals - math.pi / 2.0
            b = (cx + math.cos(ang) * r_in, cy + math.sin(ang) * r_in)
            t = (cx + math.cos(ang) * r_out, cy + math.sin(ang) * r_out)
            draw_rounded_petal(white_mask, b, t, half_w=petal_w, scale=scale, value=255)

        # Draw crisp circular gold center dot
        cv2.circle(gold_mask, (int(round(cx * scale)), int(round(cy * scale))), max(1, int(round(gold_r * scale))), 255, -1, lineType=cv2.LINE_AA)

    _one(center)
    if mirror:
        _one(mirror_pt(center))


def stamp_gold_daisy(
    gold_mask: np.ndarray,
    white_mask: np.ndarray,
    center,
    n_petals: int,
    r_in: float,
    r_out: float,
    petal_w: float,
    center_r: float,
    clear_r: float = None,
    scale: float = 2.0,
    mirror: bool = True,
):
    """Replace a gold rosette flower cleanly on `gold_mask`."""
    def _one(c):
        cx, cy = c
        cr = clear_r if clear_r is not None else (r_out + 1.8)
        cv2.circle(gold_mask, (int(round(cx * scale)), int(round(cy * scale))), int(round(cr * scale)), 0, -1)
        cv2.circle(white_mask, (int(round(cx * scale)), int(round(cy * scale))), int(round(cr * scale)), 0, -1)

        for k in range(n_petals):
            ang = (2.0 * math.pi * k) / n_petals - math.pi / 2.0
            b = (cx + math.cos(ang) * r_in, cy + math.sin(ang) * r_in)
            t = (cx + math.cos(ang) * r_out, cy + math.sin(ang) * r_out)
            draw_rounded_petal(gold_mask, b, t, half_w=petal_w, scale=scale, value=255)

        cv2.circle(gold_mask, (int(round(cx * scale)), int(round(cy * scale))), max(1, int(round(center_r * scale))), 255, -1, lineType=cv2.LINE_AA)

    _one(center)
    if mirror:
        _one(mirror_pt(center))


def erase_butterfly_region(gold_mask: np.ndarray, white_mask: np.ndarray, poly_1x, scale: float = 2.0, mirror: bool = True):
    """Erase all pixels inside an exact polygon (and mirrored polygon) so zero old wing/antenna remnants survive."""
    def _one(pts):
        arr = np.array([[int(round(px * scale)), int(round(py * scale))] for px, py in pts], dtype=np.int32)
        cv2.fillPoly(gold_mask, [arr], 0)
        cv2.fillPoly(white_mask, [arr], 0)
    _one(poly_1x)
    if mirror:
        _one([mirror_pt(p) for p in poly_1x])


def stamp_butterfly(
    gold_mask: np.ndarray,
    white_mask: np.ndarray,
    center,
    angle_deg: float,
    size: float = 1.0,
    ornate: bool = True,
    scale: float = 2.0,
    mirror: bool = True,
):
    """Draw a crisp, anatomically clean cubic-Bezier butterfly with veined wing cutouts."""
    def _one(c, ang_d):
        cx, cy = c
        rad = math.radians(ang_d)
        ca, sa = math.cos(rad), math.sin(rad)

        def xform(lx, ly):
            # Local coords: +y = down (tail), -y = up (head), +/-x = wings
            x = cx + (lx * ca - ly * sa) * size
            y = cy + (lx * sa + ly * ca) * size
            return (int(round(x * scale)), int(round(y * scale)))

        def fill_local(pts_local, val=255):
            arr = np.array([xform(px, py) for px, py in pts_local], dtype=np.int32)
            cv2.fillPoly(gold_mask, [arr], val, lineType=cv2.LINE_AA)

        def stroke_local(pts_local, w_1x: float, val=255):
            w_px = max(2, int(round(w_1x * size * scale)))
            for i in range(len(pts_local) - 1):
                cv2.line(gold_mask, xform(*pts_local[i]), xform(*pts_local[i + 1]), val, thickness=w_px, lineType=cv2.LINE_AA)

        # 1. Symmetrical left & right wings (graceful swept forewing + rounded hindwing)
        for s in (-1.0, 1.0):
            # Forewing outer contour (sleek swept upper wing)
            fw_top = eval_cubic(((s * 2.5, -10), (s * 14, -46), (s * 42, -48), (s * 43, -24)), 30)
            fw_out = eval_cubic(((s * 43, -24), (s * 44, -4), (s * 26, 6), (s * 3.0, 2)), 26)
            fill_local(fw_top + fw_out[1:], 255)

            # Hindwing outer contour (graceful rounded lower wing)
            hw_out = eval_cubic(((s * 3.0, 2), (s * 27, 6), (s * 32, 24), (s * 19, 36)), 24)
            hw_bot = eval_cubic(((s * 19, 36), (s * 10, 42), (s * 4.5, 29), (s * 2.5, 11)), 22)
            fill_local(hw_out + hw_bot[1:], 255)

            # Crisp teardrop window cutouts inside forewing (leaving sleek gold veins!)
            cut1 = eval_cubic(((s * 10, -12), (s * 18, -32), (s * 32, -36), (s * 33, -25)), 20) + \
                   eval_cubic(((s * 33, -25), (s * 33, -16), (s * 21, -12), (s * 10, -12)), 20)[1:]
            fill_local(cut1, 0)

            cut2 = eval_cubic(((s * 11, -5), (s * 23, -11), (s * 33, -11), (s * 30, -3)), 18) + \
                   eval_cubic(((s * 30, -3), (s * 26, 2), (s * 15, 1), (s * 11, -5)), 18)[1:]
            fill_local(cut2, 0)

            if ornate:
                p_tip = xform(s * 36.5, -26.5)
                cv2.circle(gold_mask, p_tip, max(1, int(round(1.9 * size * scale))), 0, -1, lineType=cv2.LINE_AA)

            # Crisp teardrop window cutout inside hindwing
            hcut1 = eval_cubic(((s * 9, 8), (s * 20, 11), (s * 23, 22), (s * 17, 28)), 18) + \
                    eval_cubic(((s * 17, 28), (s * 11, 31), (s * 8, 20), (s * 9, 8)), 18)[1:]
            fill_local(hcut1, 0)

        # 2. Sleek tapered body (head + thorax + abdomen)
        body_l = eval_cubic(((0, -17), (-4.4, -10), (-3.8, 11), (0, 28)), 22)
        body_r = eval_cubic(((0, 28), (3.8, 11), (4.4, -10), (0, -17)), 22)
        fill_local(body_l + body_r[1:], 255)
        cv2.circle(gold_mask, xform(0, -17.5), max(1, int(round(3.8 * size * scale))), 255, -1, lineType=cv2.LINE_AA)

        # 3. Continuous, graceful curved antennae with rounded club tips
        for s in (-1.0, 1.0):
            ant = eval_cubic(((s * 1.2, -17.5), (s * 3.8, -29), (s * 9.5, -36), (s * 14.5, -35)), 20)
            stroke_local(ant, 2.3, 255)
            cv2.circle(gold_mask, xform(s * 14.5, -35), max(1, int(round(2.4 * size * scale))), 255, -1, lineType=cv2.LINE_AA)

    _one(center, angle_deg)
    if mirror:
        _one(mirror_pt(center), -angle_deg)


def apply_flowers_and_butterflies(gold_mask: np.ndarray, white_mask: np.ndarray, scale: int = 2) -> None:
    """In-place crisp parametric replacement of all flowers and butterflies on gold & white masks."""

    # 1. Cleanly erase 100% of the old auto-traced butterflies (leaving adjacent dots, egg rim & bows intact)
    # Left outer butterfly polygon (stays clear of lace at left, dot at (591,1126), and bow below at y>1200)
    erase_butterfly_region(gold_mask, white_mask, [
        (518, 1114), (580, 1118), (598, 1152), (576, 1200), (520, 1196), (512, 1156),
    ], scale=scale, mirror=True)
    # Left inner butterfly polygon (stays clear of dot at (591,1126), egg rim at right x>676, and dot at (599,1235))
    erase_butterfly_region(gold_mask, white_mask, [
        (598, 1124), (674, 1134), (689, 1168), (660, 1222), (632, 1244), (586, 1216), (590, 1162),
    ], scale=scale, mirror=True)

    # Stamp all 4 crisp Gold Butterflies (2 symmetrical pairs flanking the chest egg)
    stamp_butterfly(gold_mask, white_mask, center=(551, 1162), angle_deg=31.0, size=0.82, ornate=False, scale=scale, mirror=True)
    stamp_butterfly(gold_mask, white_mask, center=(630, 1188), angle_deg=27.0, size=0.92, ornate=True, scale=scale, mirror=True)

    # 2. All 15 White-Petal / Gold-Center Daisies
    white_daisies = [
        # (center, n_petals, r_in, r_out, petal_w, gold_r, clear_r, mirror)
        ((450, 179),   7, 6.2, 17.5, 3.8, 4.2, 19.0, True),   # ear tip
        ((442, 300),   8, 5.8, 16.5, 3.3, 3.8, 18.0, True),   # outer ear
        ((637, 390),   8, 5.4, 15.0, 3.2, 3.6, 18.5, True),   # inner-upper ear
        ((649, 444),   8, 5.4, 15.0, 3.2, 3.6, 18.5, True),   # inner-lower ear
        ((635, 670),   8, 5.8, 16.5, 3.4, 3.9, 18.0, True),   # forehead upper
        ((607, 694),   8, 5.8, 16.5, 3.4, 3.9, 18.0, True),   # forehead mid
        ((582, 742),   8, 5.8, 16.5, 3.4, 3.9, 18.0, True),   # forehead lower
        ((X0, 1805),   8, 6.8, 22.0, 5.4, 5.6, 23.5, False),  # bottom-center feet daisy
    ]
    for c, n, rin, rout, pw, gr, cr, mir in white_daisies:
        stamp_white_daisy(gold_mask, white_mask, c, n, rin, rout, pw, gr, clear_r=cr, scale=scale, mirror=mir)

    # 3. All Standalone Gold 8-Petal Rosette Flowers
    gold_daisies = [
        # (center, n_petals, r_in, r_out, petal_w, center_r, clear_r, mirror)
        ((477, 260),   8, 8.2, 26.0, 4.5, 5.5, 28.0, True),   # top ear
        ((588, 558),   8, 6.2, 19.5, 3.4, 4.2, 21.5, True),   # bottom ear
        ((X0,  654),   8, 7.8, 24.0, 4.3, 5.2, 26.5, False),  # forehead top center
        ((X0, 1465),   8, 7.8, 24.0, 4.3, 5.2, 27.5, False),  # chest below center egg
        ((560, 1765),  8, 6.5, 20.0, 3.5, 4.4, 22.5, True),   # inner ankle
        ((384, 1839),  8, 5.8, 17.5, 3.1, 3.8, 19.5, True),   # foot inner toe
        ((325, 1833),  8, 5.6, 16.5, 2.9, 3.6, 18.5, True),   # foot outer toe
    ]
    for c, n, rin, rout, pw, cr, clr, mir in gold_daisies:
        stamp_gold_daisy(gold_mask, white_mask, c, n, rin, rout, pw, cr, clear_r=clr, scale=scale, mirror=mir)

    # 4. Crisp Gold Flowers inside the Ear Eggs (replacing merged blobs)
    ear_egg_flowers = [
        ((539, 444),   6, 5.8, 18.2, 4.2, 4.2, True),   # ear egg center flower
        ((491, 449),   6, 4.0, 11.5, 2.6, 2.7, True),   # ear egg left mini flower
        ((580, 417),   6, 4.0, 12.0, 2.8, 2.7, True),   # ear egg right mini flower
    ]
    for c, n, rin, rout, pw, cr, mir in ear_egg_flowers:
        stamp_gold_daisy(gold_mask, white_mask, c, n, rin, rout, pw, cr, clear_r=rout + 0.8, scale=scale, mirror=mir)

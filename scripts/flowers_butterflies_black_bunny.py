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
            w_px = max(1, int(round(w_1x * size * scale)))
            for i in range(len(pts_local) - 1):
                cv2.line(gold_mask, xform(*pts_local[i]), xform(*pts_local[i + 1]), val, thickness=w_px, lineType=cv2.LINE_AA)

        # Clear old blobby butterfly region cleanly using a tight rotated ellipse
        cv2.ellipse(
            gold_mask,
            (int(round(cx * scale)), int(round(cy * scale))),
            (int(round(39 * size * scale)), int(round(44 * size * scale))),
            ang_d, 0, 360, 0, -1,
        )
        cv2.ellipse(
            white_mask,
            (int(round(cx * scale)), int(round(cy * scale))),
            (int(round(39 * size * scale)), int(round(44 * size * scale))),
            ang_d, 0, 360, 0, -1,
        )

        # 1. Symmetrical left & right wings (solid silhouette first, then crisp vein cutouts!)
        for s in (-1.0, 1.0):
            # Forewing outer contour
            fw_top = eval_cubic(((s * 2.5, -10), (s * 16, -42), (s * 41, -43), (s * 42, -22)), 28)
            fw_out = eval_cubic(((s * 42, -22), (s * 43, -4), (s * 27, 6), (s * 3.0, 2)), 24)
            fill_local(fw_top + fw_out[1:], 255)

            # Hindwing outer contour
            hw_out = eval_cubic(((s * 3.0, 2), (s * 27, 6), (s * 31, 24), (s * 19, 34)), 24)
            hw_bot = eval_cubic(((s * 19, 34), (s * 10, 40), (s * 4.5, 28), (s * 2.5, 10)), 22)
            fill_local(hw_out + hw_bot[1:], 255)

            # Crisp teardrop window cutouts inside forewing (leaving sleek gold veins!)
            cut1 = eval_cubic(((s * 10, -11), (s * 18, -28), (s * 31, -32), (s * 32, -23)), 18) + \
                   eval_cubic(((s * 32, -23), (s * 32, -15), (s * 21, -11), (s * 10, -11)), 18)[1:]
            fill_local(cut1, 0)

            cut2 = eval_cubic(((s * 11, -5), (s * 23, -10), (s * 32, -10), (s * 29, -3)), 16) + \
                   eval_cubic(((s * 29, -3), (s * 26, 2), (s * 15, 1), (s * 11, -5)), 16)[1:]
            fill_local(cut2, 0)

            if ornate:
                p_tip = xform(s * 35.5, -24.0)
                cv2.circle(gold_mask, p_tip, max(1, int(round(1.8 * size * scale))), 0, -1, lineType=cv2.LINE_AA)

            # Crisp teardrop window cutout inside hindwing
            hcut1 = eval_cubic(((s * 9, 8), (s * 20, 11), (s * 22, 21), (s * 17, 26)), 16) + \
                    eval_cubic(((s * 17, 26), (s * 11, 29), (s * 8, 19), (s * 9, 8)), 16)[1:]
            fill_local(hcut1, 0)

        # 2. Sleek tapered body (head + thorax + abdomen)
        body_l = eval_cubic(((0, -16), (-4.2, -10), (-3.8, 10), (0, 26)), 20)
        body_r = eval_cubic(((0, 26), (3.8, 10), (4.2, -10), (0, -16)), 20)
        fill_local(body_l + body_r[1:], 255)
        cv2.circle(gold_mask, xform(0, -16.5), max(1, int(round(3.6 * size * scale))), 255, -1, lineType=cv2.LINE_AA)

        # 3. Graceful curved antennae with tiny rounded club tips
        for s in (-1.0, 1.0):
            ant = eval_cubic(((s * 1.5, -18), (s * 4, -29), (s * 10, -35), (s * 14, -34)), 18)
            stroke_local(ant, 1.9, 255)
            cv2.circle(gold_mask, xform(s * 14, -34), max(1, int(round(2.1 * size * scale))), 255, -1, lineType=cv2.LINE_AA)

    _one(center, angle_deg)
    if mirror:
        _one(mirror_pt(center), -angle_deg)


def apply_flowers_and_butterflies(gold_mask: np.ndarray, white_mask: np.ndarray, scale: int = 2) -> None:
    """In-place crisp parametric replacement of all flowers and butterflies on gold & white masks."""

    # 1. All 4 Gold Butterflies (2 pairs flanking the chest egg, cleanly clear of egg rim)
    stamp_butterfly(gold_mask, white_mask, center=(551, 1168), angle_deg=32.0, size=0.78, ornate=False, scale=scale, mirror=True)
    stamp_butterfly(gold_mask, white_mask, center=(630, 1189), angle_deg=26.0, size=0.87, ornate=True, scale=scale, mirror=True)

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

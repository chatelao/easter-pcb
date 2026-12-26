#!/usr/bin/env python3
"""Parametric cubic-Bezier botanical generator for the buried copper-under-mask
ornaments of bunny-front-black-gold.

All coordinates are specified in 1x image space (1500 x 2000) for the left half
and automatically mirrored across the exact bunny symmetry axis (x0 = 749.5),
then rasterized smoothly at 2x (3000 x 4000) for razor-sharp potrace vectorization.
"""

import math
import cv2
import numpy as np

X0 = 749.5


def mirror_pt(pt, x0: float = X0):
    return (2.0 * x0 - pt[0], pt[1])


def eval_cubic(p0, p1, p2, p3, n: int = 32):
    ts = np.linspace(0.0, 1.0, n)
    pts = []
    for t in ts:
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def draw_leaf(canvas: np.ndarray, base, tip, half_w: float, bend: float = 0.0, scale: float = 2.0, mirror: bool = True):
    """Draw a crisp pointed almond/botanical leaf from base to tip."""
    def _one(b, t, bnd):
        dx = t[0] - b[0]
        dy = t[1] - b[1]
        L = math.hypot(dx, dy)
        if L < 1e-3:
            return
        ux, uy = dx / L, dy / L
        nx, ny = -uy, ux  # left normal

        # Right & left cubic Bezier boundaries meeting sharply at base & tip
        c1_l = (b[0] + ux * L * 0.28 + nx * (half_w * 0.95 + bnd), b[1] + uy * L * 0.28 + ny * (half_w * 0.95 + bnd))
        c2_l = (b[0] + ux * L * 0.70 + nx * (half_w * 0.72 + bnd * 0.6), b[1] + uy * L * 0.70 + ny * (half_w * 0.72 + bnd * 0.6))

        c1_r = (b[0] + ux * L * 0.70 - nx * (half_w * 0.72 - bnd * 0.6), b[1] + uy * L * 0.70 - ny * (half_w * 0.72 - bnd * 0.6))
        c2_r = (b[0] + ux * L * 0.28 - nx * (half_w * 0.95 - bnd), b[1] + uy * L * 0.28 - ny * (half_w * 0.95 - bnd))

        side_l = eval_cubic(b, c1_l, c2_l, t, 28)
        side_r = eval_cubic(t, c1_r, c2_r, b, 28)
        poly = np.array([[int(round(px * scale)), int(round(py * scale))] for px, py in (side_l + side_r)], dtype=np.int32)
        cv2.fillPoly(canvas, [poly], 255, lineType=cv2.LINE_AA)

    _one(base, tip, bend)
    if mirror:
        _one(mirror_pt(base), mirror_pt(tip), -bend)


def draw_stroke_curve(canvas: np.ndarray, pts_1x, width_1x: float, scale: float = 2.0, mirror: bool = True, taper_end: bool = False):
    """Draw a smooth polyline/Bezier stroke with optional gentle end taper."""
    def _one(pts):
        if len(pts) < 2:
            return
        n = len(pts)
        for i in range(n - 1):
            t = i / max(1, n - 2)
            w = width_1x * (1.0 - 0.55 * t) if taper_end else width_1x
            p1 = (int(round(pts[i][0] * scale)), int(round(pts[i][1] * scale)))
            p2 = (int(round(pts[i + 1][0] * scale)), int(round(pts[i + 1][1] * scale)))
            cv2.line(canvas, p1, p2, 255, thickness=max(1, int(round(w * scale))), lineType=cv2.LINE_AA)

    _one(pts_1x)
    if mirror:
        _one([mirror_pt(p) for p in pts_1x])


def draw_dot(canvas: np.ndarray, center, radius_1x: float, scale: float = 2.0, mirror: bool = True):
    def _one(c):
        cv2.circle(canvas, (int(round(c[0] * scale)), int(round(c[1] * scale))), max(1, int(round(radius_1x * scale))), 255, -1, lineType=cv2.LINE_AA)
    _one(center)
    if mirror:
        _one(mirror_pt(center))


def draw_daisy(canvas: np.ndarray, center, r_inner: float, r_outer: float, n_petals: int, petal_w: float, center_r: float, scale: float = 2.0, mirror: bool = True):
    """Draw a crisp symmetrical floral rosette/daisy."""
    cx, cy = center
    draw_dot(canvas, center, center_r, scale=scale, mirror=mirror)
    for k in range(n_petals):
        ang = (2.0 * math.pi * k) / n_petals - math.pi / 2.0
        b = (cx + math.cos(ang) * r_inner, cy + math.sin(ang) * r_inner)
        t = (cx + math.cos(ang) * r_outer, cy + math.sin(ang) * r_outer)
        draw_leaf(canvas, b, t, half_w=petal_w, bend=0.0, scale=scale, mirror=mirror)


def build_buried_ornaments_mask(w1: int = 1500, h1: int = 2000, scale: int = 2) -> np.ndarray:
    """Return a clean binary mask (scale*h1, scale*w1) of all buried copper-under-mask ornaments."""
    canvas = np.zeros((h1 * scale, w1 * scale), dtype=np.uint8)

    # =========================================================================
    # 1. TWIN FOREHEAD LEAFY BRANCHES + SPIRALS (between eyes & forehead)
    # =========================================================================
    stem_main = eval_cubic((688, 862), (692, 816), (674, 766), (628, 735), 40)
    draw_stroke_curve(canvas, stem_main, width_1x=3.4, scale=scale, mirror=True)

    # 9 graceful pointed almond leaves along each branch
    forehead_leaves = [
        # (base, tip, half_w, bend)
        ((629, 736), (595, 718), 8.2,  1.2),   # terminal tip leaf
        ((651, 750), (610, 749), 8.2, -1.5),   # upper-outer 1
        ((654, 749), (642, 712), 8.2,  1.5),   # upper-inner 1
        ((672, 777), (634, 774), 8.2, -1.5),   # mid-outer 2
        ((676, 774), (678, 735), 8.2,  1.5),   # mid-inner 2
        ((686, 815), (654, 801), 8.2, -1.2),   # lower-outer 3
        ((689, 811), (707, 778), 8.2,  1.2),   # lower-inner 3
        ((689, 854), (660, 829), 8.2, -1.2),   # bottom-outer 4
        ((691, 850), (720, 825), 8.2,  1.2),   # bottom-inner 4
    ]
    for b, t, hw, bnd in forehead_leaves:
        draw_leaf(canvas, b, t, half_w=hw, bend=bnd, scale=scale, mirror=True)

    # Bottom spiral tendril continuing smoothly from stem base (688, 862)
    spiral_a = eval_cubic((688, 862), (680, 892), (686, 916), (706, 917), 28)
    spiral_b = eval_cubic((706, 917), (724, 917), (726, 886), (710, 881), 24)
    spiral_c = eval_cubic((710, 881), (699, 879), (696, 892), (704, 896), 16)
    draw_stroke_curve(canvas, spiral_a + spiral_b[1:] + spiral_c[1:], width_1x=3.2, scale=scale, mirror=True, taper_end=True)
    draw_dot(canvas, (704, 896), 3.0, scale=scale, mirror=True)

    # Lower outward-sweeping curl above muzzle
    curl_out = eval_cubic((696, 916), (678, 912), (658, 922), (646, 914), 24)
    draw_stroke_curve(canvas, curl_out, width_1x=3.0, scale=scale, mirror=True, taper_end=True)
    draw_leaf(canvas, (674, 918), (664, 932), half_w=4.5, bend=0.5, scale=scale, mirror=True)

    # =========================================================================
    # 2. CENTRAL NOSE-BRIDGE FLORAL SPRIG (symmetrical at x0 = 749.5)
    # =========================================================================
    draw_stroke_curve(canvas, [(X0, 926), (X0, 848)], width_1x=3.4, scale=scale, mirror=False)
    draw_leaf(canvas, (X0, 856), (X0, 822), half_w=6.8, bend=0.0, scale=scale, mirror=False)
    draw_leaf(canvas, (X0, 860), (736, 833), half_w=5.2, bend=-1.0, scale=scale, mirror=True)
    draw_leaf(canvas, (X0, 874), (725, 854), half_w=5.8, bend=-1.2, scale=scale, mirror=True)
    draw_leaf(canvas, (X0, 892), (726, 876), half_w=5.6, bend=-1.0, scale=scale, mirror=True)
    draw_leaf(canvas, (X0, 910), (732, 900), half_w=4.8, bend=-0.8, scale=scale, mirror=True)

    # Fleur-de-lis base scroll right above gold nose bridge
    nose_scroll = eval_cubic((X0, 916), (744, 932), (728, 938), (719, 928), 22)
    draw_stroke_curve(canvas, nose_scroll, width_1x=3.2, scale=scale, mirror=True, taper_end=True)
    draw_dot(canvas, (719, 928), 2.8, scale=scale, mirror=True)

    # =========================================================================
    # 3. TWIN MUZZLE DAISIES (centered inside left/right muzzle curves)
    # =========================================================================
    draw_daisy(canvas, (685, 991), r_inner=9.0, r_outer=31.0, n_petals=12, petal_w=4.6, center_r=6.2, scale=scale, mirror=True)
    # Subtle whisker accent dash inside upper outer muzzle
    draw_stroke_curve(canvas, [(636, 945), (659, 968)], width_1x=3.2, scale=scale, mirror=True)

    # =========================================================================
    # 4. EMBOSSED NECK BOW (below chin, centered at x0 = 749.5, y = 1110)
    # =========================================================================
    # Center 6-petal rosette knot
    draw_daisy(canvas, (X0, 1110), r_inner=5.5, r_outer=16.0, n_petals=6, petal_w=4.0, center_r=4.5, scale=scale, mirror=False)
    # Upper & lower arcs forming hollow left/right ribbon loops
    bow_top = eval_cubic((738, 1104), (710, 1082), (682, 1078), (682, 1097), 28)
    bow_bot = eval_cubic((682, 1097), (682, 1114), (710, 1115), (738, 1112), 28)
    draw_stroke_curve(canvas, bow_top + bow_bot[1:], width_1x=5.0, scale=scale, mirror=True)
    # Flowing ribbon tails
    bow_tail = eval_cubic((738, 1116), (706, 1130), (668, 1134), (634, 1118), 28)
    draw_stroke_curve(canvas, bow_tail, width_1x=4.6, scale=scale, mirror=True, taper_end=True)
    # Small downward drop buds under bow knot
    draw_leaf(canvas, (736, 1126), (722, 1144), half_w=4.0, bend=0.5, scale=scale, mirror=True)

    # =========================================================================
    # 5. TWIN BUTTERFLY STARBURSTS (upper chest)
    # =========================================================================
    draw_daisy(canvas, (574, 1218), r_inner=4.5, r_outer=17.0, n_petals=8, petal_w=2.4, center_r=3.0, scale=scale, mirror=True)

    # =========================================================================
    # 6. TWIN PAW ROSETTES & FLANKING SIDE SPRIGS
    # =========================================================================
    draw_daisy(canvas, (649, 1524), r_inner=10.5, r_outer=36.0, n_petals=12, petal_w=5.2, center_r=7.2, scale=scale, mirror=True)

    # Side hip sprig outside each paw
    hip_stem = eval_cubic((554, 1554), (542, 1532), (528, 1514), (514, 1498), 24)
    draw_stroke_curve(canvas, hip_stem, width_1x=2.8, scale=scale, mirror=True)
    hip_leaves = [
        ((515, 1499), (502, 1484), 5.2, 0.5),
        ((526, 1512), (508, 1512), 5.0, -0.6),
        ((529, 1512), (526, 1492), 5.0, 0.6),
        ((540, 1528), (522, 1532), 5.0, -0.6),
        ((542, 1528), (542, 1509), 5.0, 0.6),
        ((551, 1546), (534, 1552), 4.8, -0.5),
    ]
    for b, t, hw, bnd in hip_leaves:
        draw_leaf(canvas, b, t, half_w=hw, bend=bnd, scale=scale, mirror=True)

    # =========================================================================
    # 7. BOTTOM BELLY FOLIAGE (above the bottom gold floral spray)
    # =========================================================================
    # Central symmetrical botanical sprout
    draw_stroke_curve(canvas, [(X0, 1732), (X0, 1656)], width_1x=3.6, scale=scale, mirror=False)
    draw_leaf(canvas, (X0, 1662), (X0, 1624), half_w=7.5, bend=0.0, scale=scale, mirror=False)
    draw_leaf(canvas, (X0, 1672), (722, 1654), half_w=7.0, bend=-2.0, scale=scale, mirror=True)
    draw_leaf(canvas, (X0, 1694), (718, 1676), half_w=7.0, bend=-2.0, scale=scale, mirror=True)
    draw_leaf(canvas, (X0, 1716), (728, 1702), half_w=5.8, bend=-1.5, scale=scale, mirror=True)

    # Twin flanking curving leafy branches sweeping up-outward
    bot_stem = eval_cubic((680, 1714), (636, 1692), (590, 1662), (558, 1624), 32)
    draw_stroke_curve(canvas, bot_stem, width_1x=3.4, scale=scale, mirror=True)
    bot_leaves = [
        ((559, 1625), (534, 1604), 8.0,  1.2),   # terminal tip leaf
        ((580, 1649), (542, 1644), 7.8, -1.5),   # outer 1
        ((584, 1647), (582, 1612), 7.8,  1.5),   # inner 1
        ((608, 1674), (568, 1674), 7.8, -1.5),   # outer 2
        ((612, 1672), (618, 1636), 7.8,  1.5),   # inner 2
        ((640, 1694), (602, 1702), 7.6, -1.2),   # outer 3
        ((644, 1692), (654, 1656), 7.6,  1.2),   # inner 3
        ((672, 1709), (638, 1724), 7.2, -1.0),   # outer 4
    ]
    for b, t, hw, bnd in bot_leaves:
        draw_leaf(canvas, b, t, half_w=hw, bend=bnd, scale=scale, mirror=True)

    # Small inner upright scroll beside the central sprout
    inner_curl = eval_cubic((680, 1714), (684, 1686), (694, 1664), (710, 1664), 20)
    draw_stroke_curve(canvas, inner_curl, width_1x=3.0, scale=scale, mirror=True, taper_end=True)

    return canvas


if __name__ == "__main__":
    m = build_buried_ornaments_mask()
    print(f"Built parametric buried ornaments mask: {m.shape}, nonzero={np.count_nonzero(m)}")

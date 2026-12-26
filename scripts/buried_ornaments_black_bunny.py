#!/usr/bin/env python3
"""Parametric cubic-Bezier botanical generator for the buried copper-under-mask
ornaments of bunny-front-black-gold.

Anatomical guarantee:
  Every leaf, bud, and secondary tendril is mathematically anchored ON its parent
  Bezier stem curve P(t) with a short organic petiole emerging smoothly along the
  stem tangent, so no leaf or ornament ever floats detached.
"""

import math
import cv2
import numpy as np

X0 = 749.5


def mirror_pt(pt, x0: float = X0):
    return (2.0 * x0 - pt[0], pt[1])


def eval_cubic_pt(ctrl, t: float):
    p0, p1, p2, p3 = ctrl
    u = 1.0 - t
    x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
    y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
    return (x, y)


def eval_cubic_tangent(ctrl, t: float):
    p0, p1, p2, p3 = ctrl
    u = 1.0 - t
    dx = 3 * u**2 * (p1[0] - p0[0]) + 6 * u * t * (p2[0] - p1[0]) + 3 * t**2 * (p3[0] - p2[0])
    dy = 3 * u**2 * (p1[1] - p0[1]) + 6 * u * t * (p2[1] - p1[1]) + 3 * t**2 * (p3[1] - p2[1])
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return (0.0, -1.0)
    return (dx / L, dy / L)


def eval_cubic(ctrl, n: int = 36):
    return [eval_cubic_pt(ctrl, float(t)) for t in np.linspace(0.0, 1.0, n)]


def draw_leaf(
    canvas: np.ndarray,
    base,
    tip,
    half_w: float,
    bend: float = 0.0,
    petiole_len: float = 4.5,
    petiole_w: float = 2.6,
    scale: float = 2.0,
    mirror: bool = True,
):
    """Draw a crisp pointed almond leaf with a short organic petiole anchored directly at `base`."""
    def _one(b, t, bnd):
        dx = t[0] - b[0]
        dy = t[1] - b[1]
        L = math.hypot(dx, dy)
        if L < 1e-3:
            return
        ux, uy = dx / L, dy / L
        nx, ny = -uy, ux

        # Short petiole stalk rooted directly inside the stem centerline at `b`
        pl = min(petiole_len, L * 0.25)
        blade_b = (b[0] + ux * pl, b[1] + uy * pl)
        if pl > 0.5:
            p_stem = (int(round((b[0] - ux * 1.2) * scale)), int(round((b[1] - uy * 1.2) * scale)))
            p_blade = (int(round((blade_b[0] + ux * 2.5) * scale)), int(round((blade_b[1] + uy * 2.5) * scale)))
            cv2.line(canvas, p_stem, p_blade, 255, thickness=max(1, int(round(petiole_w * scale))), lineType=cv2.LINE_AA)

        # Smooth almond blade from blade_b to tip `t`
        bx, by = blade_b
        bL = math.hypot(t[0] - bx, t[1] - by)
        c1_l = (bx + ux * bL * 0.26 + nx * (half_w * 0.96 + bnd), by + uy * bL * 0.26 + ny * (half_w * 0.96 + bnd))
        c2_l = (bx + ux * bL * 0.68 + nx * (half_w * 0.72 + bnd * 0.55), by + uy * bL * 0.68 + ny * (half_w * 0.72 + bnd * 0.55))

        c1_r = (bx + ux * bL * 0.68 - nx * (half_w * 0.72 - bnd * 0.55), by + uy * bL * 0.68 - ny * (half_w * 0.72 - bnd * 0.55))
        c2_r = (bx + ux * bL * 0.26 - nx * (half_w * 0.96 - bnd), by + uy * bL * 0.26 - ny * (half_w * 0.96 - bnd))

        side_l = eval_cubic((blade_b, c1_l, c2_l, t), 28)
        side_r = eval_cubic((t, c1_r, c2_r, blade_b), 28)
        poly = np.array([[int(round(px * scale)), int(round(py * scale))] for px, py in (side_l + side_r)], dtype=np.int32)
        cv2.fillPoly(canvas, [poly], 255, lineType=cv2.LINE_AA)

    _one(base, tip, bend)
    if mirror:
        _one(mirror_pt(base), mirror_pt(tip), -bend)


def draw_leaf_on_stem(
    canvas: np.ndarray,
    stem_ctrl,
    t: float,
    angle_deg: float,
    length: float,
    half_w: float,
    bend: float = 0.0,
    petiole_len: float = 4.5,
    scale: float = 2.0,
    mirror: bool = True,
):
    """Attach a leaf directly at exact stem curve point P(t), rotated by `angle_deg` from stem tangent."""
    base = eval_cubic_pt(stem_ctrl, t)
    tx, ty = eval_cubic_tangent(stem_ctrl, t)
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx = tx * ca - ty * sa
    dy = tx * sa + ty * ca
    tip = (base[0] + dx * length, base[1] + dy * length)
    draw_leaf(canvas, base, tip, half_w=half_w, bend=bend, petiole_len=petiole_len, scale=scale, mirror=mirror)


def draw_stroke_curve(canvas: np.ndarray, pts_1x, width_1x: float, scale: float = 2.0, mirror: bool = True, taper_end: bool = False):
    """Draw a smooth polyline/Bezier stroke with optional gentle end taper."""
    def _one(pts):
        if len(pts) < 2:
            return
        n = len(pts)
        for i in range(n - 1):
            t = i / max(1, n - 2)
            w = width_1x * (1.0 - 0.50 * t) if taper_end else width_1x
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
        draw_leaf(canvas, b, t, half_w=petal_w, bend=0.0, petiole_len=0.0, scale=scale, mirror=mirror)


def build_buried_ornaments_mask(w1: int = 1500, h1: int = 2000, scale: int = 2) -> np.ndarray:
    """Return a clean binary mask (scale*h1, scale*w1) of all buried copper-under-mask ornaments."""
    canvas = np.zeros((h1 * scale, w1 * scale), dtype=np.uint8)

    # =========================================================================
    # 1. TWIN FOREHEAD LEAFY BRANCHES + SPIRALS (100% stem-anchored leaves)
    # =========================================================================
    stem_ctrl = ((688, 862), (692, 816), (674, 766), (628, 735))
    draw_stroke_curve(canvas, eval_cubic(stem_ctrl, 44), width_1x=3.5, scale=scale, mirror=True)

    # All 9 leaves attached directly at exact stem_ctrl(t) with smooth petioles!
    # Negative angle = outward/left of upward stem; positive angle = inward/right
    forehead_leaf_specs = [
        # (t, angle_deg, length, half_w, bend)
        (1.00,   4.0, 39.0, 8.0,  0.8),   # terminal tip leaf
        (0.82, -34.0, 39.0, 8.0, -1.4),   # upper-outer 1
        (0.82,  36.0, 38.0, 8.0,  1.4),   # upper-inner 1
        (0.58, -38.0, 38.0, 8.0, -1.4),   # mid-outer 2
        (0.58,  38.0, 38.0, 8.0,  1.4),   # mid-inner 2
        (0.32, -40.0, 37.0, 8.0, -1.2),   # lower-outer 3
        (0.32,  40.0, 37.0, 8.0,  1.2),   # lower-inner 3
        (0.08, -42.0, 36.0, 8.0, -1.2),   # bottom-outer 4
        (0.08,  42.0, 36.0, 8.0,  1.2),   # bottom-inner 4
    ]
    for t, ang, length, hw, bnd in forehead_leaf_specs:
        draw_leaf_on_stem(canvas, stem_ctrl, t, ang, length, hw, bend=bnd, petiole_len=4.5, scale=scale, mirror=True)

    # Bottom spiral tendril continuing with C1 tangent continuity from stem_ctrl(0.0) = (688, 862)
    spiral_a_ctrl = ((688, 862), (684, 892), (687, 916), (706, 917))
    spiral_b_ctrl = ((706, 917), (724, 917), (726, 886), (710, 881))
    spiral_c_ctrl = ((710, 881), (699, 879), (696, 892), (704, 896))
    draw_stroke_curve(
        canvas,
        eval_cubic(spiral_a_ctrl, 28) + eval_cubic(spiral_b_ctrl, 24)[1:] + eval_cubic(spiral_c_ctrl, 16)[1:],
        width_1x=3.3,
        scale=scale,
        mirror=True,
        taper_end=True,
    )
    draw_dot(canvas, (704, 896), 3.0, scale=scale, mirror=True)

    # Lower outward-sweeping curl anchored directly ON spiral_a_ctrl(0.80)
    curl_anchor = eval_cubic_pt(spiral_a_ctrl, 0.80)
    curl_ctrl = (curl_anchor, (678, 914), (660, 922), (646, 914))
    draw_stroke_curve(canvas, eval_cubic(curl_ctrl, 24), width_1x=3.0, scale=scale, mirror=True, taper_end=True)
    # Tiny bud anchored directly ON curl_ctrl(0.55)
    draw_leaf_on_stem(canvas, curl_ctrl, 0.55, -52.0, 17.0, 4.2, bend=0.5, petiole_len=3.0, scale=scale, mirror=True)

    # =========================================================================
    # 2. CENTRAL NOSE-BRIDGE FLORAL SPRIG (symmetrical at x0 = 749.5)
    # =========================================================================
    nose_stem = ((X0, 918), (X0, 895), (X0, 872), (X0, 850))
    draw_stroke_curve(canvas, eval_cubic(nose_stem, 20), width_1x=3.4, scale=scale, mirror=False)

    draw_leaf(canvas, (X0, 852), (X0, 818), half_w=6.8, bend=0.0, petiole_len=3.5, scale=scale, mirror=False)
    for t, ang, length, hw in [
        (0.92, -32.0, 31.0, 5.2),
        (0.68, -46.0, 33.0, 5.6),
        (0.42, -52.0, 31.0, 5.4),
        (0.18, -58.0, 26.0, 4.8),
    ]:
        draw_leaf_on_stem(canvas, nose_stem, t, ang, length, hw, bend=-1.0, petiole_len=3.5, scale=scale, mirror=True)

    # Fleur-de-lis base scroll anchored directly at nose_stem(0.0) = (X0, 918)
    nose_scroll = ((X0, 916), (744, 932), (728, 938), (719, 928))
    draw_stroke_curve(canvas, eval_cubic(nose_scroll, 22), width_1x=3.2, scale=scale, mirror=True, taper_end=True)
    draw_dot(canvas, (719, 928), 2.8, scale=scale, mirror=True)

    # =========================================================================
    # 3. TWIN MUZZLE DAISIES (centered inside left/right muzzle curves)
    # =========================================================================
    draw_daisy(canvas, (685, 991), r_inner=8.5, r_outer=31.0, n_petals=12, petal_w=4.6, center_r=6.2, scale=scale, mirror=True)
    draw_stroke_curve(canvas, [(636, 945), (659, 968)], width_1x=3.2, scale=scale, mirror=True)

    # =========================================================================
    # 4. EMBOSSED NECK BOW (all loops, tails, and buds rooted at center knot)
    # =========================================================================
    knot = (X0, 1110)
    draw_daisy(canvas, knot, r_inner=5.0, r_outer=15.5, n_petals=6, petal_w=4.0, center_r=5.2, scale=scale, mirror=False)
    bow_top = ((X0 - 4, 1106), (710, 1080), (680, 1078), (680, 1097))
    bow_bot = ((680, 1097), (680, 1114), (710, 1115), (X0 - 4, 1112))
    draw_stroke_curve(canvas, eval_cubic(bow_top, 28) + eval_cubic(bow_bot, 28)[1:], width_1x=5.0, scale=scale, mirror=True)
    bow_tail = ((X0 - 4, 1114), (706, 1130), (668, 1134), (634, 1118))
    draw_stroke_curve(canvas, eval_cubic(bow_tail, 28), width_1x=4.6, scale=scale, mirror=True, taper_end=True)
    draw_leaf(canvas, (X0 - 6, 1116), (722, 1144), half_w=4.2, bend=0.5, petiole_len=5.0, scale=scale, mirror=True)

    # =========================================================================
    # 5. TWIN BUTTERFLY STARBURSTS (upper chest)
    # =========================================================================
    draw_daisy(canvas, (574, 1218), r_inner=4.0, r_outer=17.0, n_petals=8, petal_w=2.4, center_r=3.2, scale=scale, mirror=True)

    # =========================================================================
    # 6. TWIN PAW ROSETTES & FLANKING SIDE SPRIGS (stem-anchored)
    # =========================================================================
    draw_daisy(canvas, (649, 1524), r_inner=10.0, r_outer=36.0, n_petals=12, petal_w=5.2, center_r=7.2, scale=scale, mirror=True)

    hip_ctrl = ((554, 1554), (542, 1532), (528, 1514), (514, 1498))
    draw_stroke_curve(canvas, eval_cubic(hip_ctrl, 24), width_1x=2.8, scale=scale, mirror=True)
    for t, ang, length, hw, bnd in [
        (1.00,   0.0, 21.0, 5.0,  0.4),
        (0.72, -42.0, 20.0, 4.8, -0.6),
        (0.72,  42.0, 20.0, 4.8,  0.6),
        (0.42, -44.0, 20.0, 4.8, -0.6),
        (0.42,  44.0, 20.0, 4.8,  0.6),
        (0.14, -46.0, 19.0, 4.6, -0.5),
    ]:
        draw_leaf_on_stem(canvas, hip_ctrl, t, ang, length, hw, bend=bnd, petiole_len=3.0, scale=scale, mirror=True)

    # =========================================================================
    # 7. BOTTOM BELLY FOLIAGE (all leaves anchored directly to stems)
    # =========================================================================
    center_bot = ((X0, 1732), (X0, 1708), (X0, 1682), (X0, 1656))
    draw_stroke_curve(canvas, eval_cubic(center_bot, 20), width_1x=3.6, scale=scale, mirror=False)
    draw_leaf(canvas, (X0, 1658), (X0, 1622), half_w=7.5, bend=0.0, petiole_len=3.5, scale=scale, mirror=False)
    for t, ang, length, hw in [
        (0.84, -44.0, 34.0, 6.8),
        (0.54, -48.0, 36.0, 6.8),
        (0.24, -52.0, 28.0, 5.8),
    ]:
        draw_leaf_on_stem(canvas, center_bot, t, ang, length, hw, bend=-1.5, petiole_len=4.0, scale=scale, mirror=True)

    bot_ctrl = ((680, 1714), (636, 1692), (590, 1662), (558, 1624))
    draw_stroke_curve(canvas, eval_cubic(bot_ctrl, 36), width_1x=3.5, scale=scale, mirror=True)
    for t, ang, length, hw, bnd in [
        (1.00,   4.0, 35.0, 7.8,  1.0),
        (0.78, -36.0, 37.0, 7.6, -1.4),
        (0.78,  38.0, 36.0, 7.6,  1.4),
        (0.52, -38.0, 38.0, 7.6, -1.4),
        (0.52,  38.0, 37.0, 7.6,  1.4),
        (0.26, -40.0, 37.0, 7.4, -1.2),
        (0.26,  40.0, 36.0, 7.4,  1.2),
        (0.06, -42.0, 34.0, 7.0, -1.0),
    ]:
        draw_leaf_on_stem(canvas, bot_ctrl, t, ang, length, hw, bend=bnd, petiole_len=4.5, scale=scale, mirror=True)

    # Inner upright scroll anchored directly at bot_ctrl(0.0) = (680, 1714)
    inner_curl = ((680, 1714), (684, 1686), (694, 1664), (710, 1664))
    draw_stroke_curve(canvas, eval_cubic(inner_curl, 22), width_1x=3.0, scale=scale, mirror=True, taper_end=True)

    return canvas


if __name__ == "__main__":
    m = build_buried_ornaments_mask()
    print(f"Built anatomically anchored buried ornaments mask: {m.shape}, nonzero={np.count_nonzero(m)}")

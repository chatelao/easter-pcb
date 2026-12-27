#!/usr/bin/env python3
"""Parametric cubic-Bezier leaf polisher for every gold leafy sprig on bunny-front-black-gold.

Replaces every auto-traced leafy branch (which had dark pinholes, cracks, uneven widths,
floating specks, or daisy overlap) with smooth, pinhole-free, anatomically anchored
Bezier stems and pointed botanical leaves — mirrored accurately across X0 = 749.5:
  1. Inner ear vertical sprigs (both ears)
  2. Lower outer ear sprigs (both ears)
  3. Forehead arching leaf garlands (keeps crisp clearance from white daisies!)
  4. Sweeping cheek leafy scrolls (both cheeks)
  5. Upright chest-egg flanking sprigs (both sides)
  6. Front paw twig tip-speck cleanup & clean rightmost gold leaf
  7. Foot leafy sprays + smooth spiral curl (both feet)
"""

import math
import cv2
import numpy as np

X0 = 749.5


def mirror_pt(pt, x0: float = X0):
    return (2.0 * x0 - pt[0], pt[1])


def eval_cubic(ctrl, n: int = 32):
    p0, p1, p2, p3 = ctrl
    ts = np.linspace(0.0, 1.0, n)
    pts = []
    for t in ts:
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def eval_quad(ctrl, n: int = 24):
    p0, p1, p2 = ctrl
    ts = np.linspace(0.0, 1.0, n)
    pts = []
    for t in ts:
        u = 1.0 - t
        x = u**2 * p0[0] + 2 * u * t * p1[0] + t**2 * p2[0]
        y = u**2 * p0[1] + 2 * u * t * p1[1] + t**2 * p2[1]
        pts.append((x, y))
    return pts


def to_px(pts, scale: float = 2.0):
    return np.array([[int(round(x * scale)), int(round(y * scale))] for x, y in pts], dtype=np.int32)


def draw_tapered_stroke(canvas: np.ndarray, pts, w_start: float, w_end: float, scale: float = 2.0, value: int = 255):
    n = len(pts)
    if n < 2:
        return
    left, right = [], []
    for i, (px, py) in enumerate(pts):
        t = i / (n - 1)
        if i == 0:
            dx, dy = pts[1][0] - px, pts[1][1] - py
        elif i == n - 1:
            dx, dy = px - pts[-2][0], py - pts[-2][1]
        else:
            dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
        L = math.hypot(dx, dy)
        if L < 1e-6:
            continue
        nx, ny = -dy / L, dx / L
        hw = 0.5 * (w_start * (1.0 - t) + w_end * t)
        left.append((px + nx * hw, py + ny * hw))
        right.append((px - nx * hw, py - ny * hw))
    poly = left + list(reversed(right))
    if len(poly) >= 3:
        cv2.fillPoly(canvas, [to_px(poly, scale)], value, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (int(round(pts[0][0] * scale)), int(round(pts[0][1] * scale))),
               max(1, int(round(0.5 * w_start * scale))), value, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (int(round(pts[-1][0] * scale)), int(round(pts[-1][1] * scale))),
               max(1, int(round(0.5 * w_end * scale))), value, -1, lineType=cv2.LINE_AA)


def draw_leaf(canvas: np.ndarray, base, tip, half_w: float, curve: float = 0.0, scale: float = 2.0, value: int = 255):
    """Draw a lush, crisp, pinhole-free pointed botanical leaf from base to tip."""
    dx, dy = tip[0] - base[0], tip[1] - base[1]
    L = math.hypot(dx, dy)
    if L < 1e-3:
        return
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    c1_l = (base[0] + ux * L * 0.28 + nx * (half_w * 0.96 + curve * L),
            base[1] + uy * L * 0.28 + ny * (half_w * 0.96 + curve * L))
    c2_l = (base[0] + ux * L * 0.72 + nx * (half_w * 0.68 + curve * L * 0.55),
            base[1] + uy * L * 0.72 + ny * (half_w * 0.68 + curve * L * 0.55))
    c1_r = (base[0] + ux * L * 0.72 - nx * (half_w * 0.68 - curve * L * 0.55),
            base[1] + uy * L * 0.72 - ny * (half_w * 0.68 - curve * L * 0.55))
    c2_r = (base[0] + ux * L * 0.28 - nx * (half_w * 0.96 - curve * L),
            base[1] + uy * L * 0.28 - ny * (half_w * 0.96 - curve * L))
    pts = eval_cubic((base, c1_l, c2_l, tip), 20) + eval_cubic((tip, c1_r, c2_r, base), 20)
    cv2.fillPoly(canvas, [to_px(pts, scale)], value, lineType=cv2.LINE_AA)


def stem_pt_and_tan(pts, t: float):
    idx = min(len(pts) - 2, max(0, int(t * (len(pts) - 1))))
    frac = t * (len(pts) - 1) - idx
    p0, p1 = pts[idx], pts[idx + 1]
    px = p0[0] + (p1[0] - p0[0]) * frac
    py = p0[1] + (p1[1] - p0[1]) * frac
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = max(1e-6, math.hypot(dx, dy))
    return (px, py), (dx / L, dy / L)


def clear_mirrored_poly(canvas: np.ndarray, poly_left, scale: float = 2.0):
    for flip in (False, True):
        pts = [mirror_pt(p) if flip else p for p in poly_left]
        cv2.fillPoly(canvas, [to_px(pts, scale)], 0)


# ---------------------------------------------------------------------------
# 1. Inner ear vertical sprigs
# ---------------------------------------------------------------------------
def redraw_inner_ear_leaves(gold_mask: np.ndarray, scale: float = 2.0):
    clear_left = [
        (634, 464), (677, 464), (693, 512), (691, 616), (666, 616),
        (660, 636), (640, 636), (634, 540),
    ]
    clear_mirrored_poly(gold_mask, clear_left, scale=scale)

    for flip in (False, True):
        def P(x, y):
            return mirror_pt((x, y)) if flip else (x, y)

        stem = eval_cubic([P(648, 630), P(662, 594), P(665, 550), P(656, 502)], 32)
        draw_tapered_stroke(gold_mask, stem, 4.4, 3.0, scale=scale)

        pairs = [
            (0.22, -21, -24, 21, -22, 6.2),
            (0.50, -23, -24, 21, -25, 6.4),
            (0.78, -21, -23, 21, -23, 6.0),
        ]
        for t, ldx, ldy, rdx, rdy, hw in pairs:
            bp, _ = stem_pt_and_tan(stem, t)
            draw_leaf(gold_mask, bp, (bp[0] + (-ldx if flip else ldx), bp[1] + ldy), half_w=hw, scale=scale)
            draw_leaf(gold_mask, bp, (bp[0] + (-rdx if flip else rdx), bp[1] + rdy), half_w=hw, scale=scale)

        draw_leaf(gold_mask, P(656, 504), P(648, 474), half_w=5.8, scale=scale)


# ---------------------------------------------------------------------------
# 2. Lower outer ear sprigs (below ear eggs)
# ---------------------------------------------------------------------------
def redraw_lower_ear_leaves(gold_mask: np.ndarray, scale: float = 2.0):
    clear_left = [
        (506, 548), (558, 552), (576, 588), (602, 598), (598, 658),
        (574, 658), (532, 624), (506, 578),
    ]
    clear_mirrored_poly(gold_mask, clear_left, scale=scale)
    for p, r in [((585, 594), 9.0), ((564, 578), 8.0), ((589, 643), 8.0), ((576, 584), 6.0)]:
        for pt in (p, mirror_pt(p)):
            cv2.circle(gold_mask, (int(round(pt[0] * scale)), int(round(pt[1] * scale))), int(round(r * scale)), 0, -1)

    for flip in (False, True):
        def P(x, y):
            return mirror_pt((x, y)) if flip else (x, y)

        stem = eval_cubic([P(582, 649), P(578, 622), P(562, 598), P(536, 574)], 30)
        draw_tapered_stroke(gold_mask, stem, 4.2, 2.8, scale=scale)

        leaves = [
            (0.24, (-22, -4),  (8, -26), 6.2),
            (0.60, (-22, -3),  (5, -24), 6.0),
        ]
        for t, (ldx, ldy), (rdx, rdy), hw in leaves:
            bp, _ = stem_pt_and_tan(stem, t)
            draw_leaf(gold_mask, bp, (bp[0] + (-ldx if flip else ldx), bp[1] + ldy), half_w=hw, scale=scale)
            draw_leaf(gold_mask, bp, (bp[0] + (-rdx if flip else rdx), bp[1] + rdy), half_w=hw, scale=scale)

        draw_leaf(gold_mask, P(538, 576), P(513, 557), half_w=5.6, scale=scale)


# ---------------------------------------------------------------------------
# 3. Forehead arching leaf garlands (clean clearance from white daisies!)
# ---------------------------------------------------------------------------
def redraw_forehead_leaves(gold_mask: np.ndarray, scale: float = 2.0):
    clear_left = [
        (652, 668), (710, 666), (724, 692), (748, 718), (748, 774),
        (710, 774), (692, 740), (664, 706),
    ]
    clear_mirrored_poly(gold_mask, clear_left, scale=scale)
    for p, r in [((698, 672), 9.0), ((734, 725), 9.0), ((736, 748), 9.0), ((680, 667), 7.5), ((740, 775), 9.5)]:
        for pt in (p, mirror_pt(p)):
            cv2.circle(gold_mask, (int(round(pt[0] * scale)), int(round(pt[1] * scale))), int(round(r * scale)), 0, -1)

    for flip in (False, True):
        def P(x, y):
            return mirror_pt((x, y)) if flip else (x, y)

        stem = eval_cubic([P(656, 681), P(686, 682), P(716, 704), P(732, 756)], 36)
        draw_tapered_stroke(gold_mask, stem, 3.6, 2.8, scale=scale)

        leaves = [
            (0.24, (22, -10), (4, 24),   5.8),
            (0.50, (24, 0),   (-2, 24),  5.8),
            (0.75, (18, 12),  (-6, 20),  5.4),
        ]
        for t, (udx, udy), (ddx, ddy), hw in leaves:
            bp, _ = stem_pt_and_tan(stem, t)
            draw_leaf(gold_mask, bp, (bp[0] + (-udx if flip else udx), bp[1] + udy), half_w=hw, scale=scale)
            draw_leaf(gold_mask, bp, (bp[0] + (-ddx if flip else ddx), bp[1] + ddy), half_w=hw, scale=scale)

        draw_leaf(gold_mask, P(732, 754), P(739, 770), half_w=5.0, scale=scale)


# ---------------------------------------------------------------------------
# 4. Sweeping cheek leafy scrolls (both cheeks)
# ---------------------------------------------------------------------------
def redraw_cheek_leaves(gold_mask: np.ndarray, scale: float = 2.0):
    clear_left = [
        (480, 932), (520, 932), (554, 962), (558, 994), (582, 1002),
        (582, 1028), (562, 1048), (526, 1038), (496, 1004), (478, 968),
    ]
    clear_mirrored_poly(gold_mask, clear_left, scale=scale)
    for p, r in [((552, 984), 8.0), ((536, 954), 10.0), ((502, 932), 8.5), ((578, 1032), 11.0), ((546, 982), 6.0)]:
        for pt in (p, mirror_pt(p)):
            cv2.circle(gold_mask, (int(round(pt[0] * scale)), int(round(pt[1] * scale))), int(round(r * scale)), 0, -1)

    for flip in (False, True):
        def P(x, y):
            return mirror_pt((x, y)) if flip else (x, y)

        stem = eval_cubic([P(522, 926), P(508, 960), P(518, 1000), P(578, 1018)], 38)
        draw_tapered_stroke(gold_mask, stem, 3.6, 3.0, scale=scale)

        leaves = [
            (0.18, (-24, -12), (20, -14), 5.6),
            (0.42, (-26, -2),  (18, -22), 5.8),
            (0.68, (-24, 14),  (10, -24), 5.8),
        ]
        for t, (ldx, ldy), (rdx, rdy), hw in leaves:
            bp, _ = stem_pt_and_tan(stem, t)
            draw_leaf(gold_mask, bp, (bp[0] + (-ldx if flip else ldx), bp[1] + ldy), half_w=hw, scale=scale)
            draw_leaf(gold_mask, bp, (bp[0] + (-rdx if flip else rdx), bp[1] + rdy), half_w=hw, scale=scale)

        draw_leaf(gold_mask, P(574, 1018), P(554, 1042), half_w=5.5, scale=scale)


# ---------------------------------------------------------------------------
# 5. Upright chest-egg flanking sprigs (both sides)
# ---------------------------------------------------------------------------
def redraw_chest_flank_leaves(gold_mask: np.ndarray, scale: float = 2.0):
    clear_left = [
        (593, 1230), (644, 1230), (644, 1344), (595, 1344), (593, 1298),
    ]
    clear_mirrored_poly(gold_mask, clear_left, scale=scale)
    for p, r in [((636, 1252), 7.5), ((636, 1280), 6.0), ((632, 1342), 8.0), ((591, 1290), 9.0), ((598, 1242), 6.5)]:
        for pt in (p, mirror_pt(p)):
            cv2.circle(gold_mask, (int(round(pt[0] * scale)), int(round(pt[1] * scale))), int(round(r * scale)), 0, -1)

    for flip in (False, True):
        def P(x, y):
            return mirror_pt((x, y)) if flip else (x, y)

        stem = eval_cubic([P(630, 1336), P(618, 1308), P(612, 1278), P(614, 1252)], 30)
        draw_tapered_stroke(gold_mask, stem, 3.8, 2.6, scale=scale)

        pairs = [
            (0.24, (-19, -8),  (15, -18), 5.2),
            (0.54, (-20, -10), (16, -18), 5.4),
            (0.82, (-16, -14), (14, -18), 5.2),
        ]
        for t, (ldx, ldy), (rdx, rdy), hw in pairs:
            bp, _ = stem_pt_and_tan(stem, t)
            draw_leaf(gold_mask, bp, (bp[0] + (-ldx if flip else ldx), bp[1] + ldy), half_w=hw, scale=scale)
            draw_leaf(gold_mask, bp, (bp[0] + (-rdx if flip else rdx), bp[1] + rdy), half_w=hw, scale=scale)

        draw_leaf(gold_mask, P(614, 1252), P(618, 1233), half_w=4.8, scale=scale)


# ---------------------------------------------------------------------------
# 6. Front paw twig stray-speck cleanup & clean rightmost gold leaf
# ---------------------------------------------------------------------------
def clean_paw_twig_leaves(gold_mask: np.ndarray, scale: float = 2.0):
    for pt, r in [((509.0, 1411.5), 4.0), ((591.5, 1372.5), 4.0)]:
        for p in (pt, mirror_pt(pt)):
            cv2.circle(gold_mask, (int(round(p[0] * scale)), int(round(p[1] * scale))), int(round(r * scale)), 0, -1)

    clear_left = [(632, 1412), (646, 1412), (646, 1446), (632, 1446)]
    clear_mirrored_poly(gold_mask, clear_left, scale=scale)
    for flip in (False, True):
        def P(x, y):
            return mirror_pt((x, y)) if flip else (x, y)
        draw_leaf(gold_mask, P(628, 1451), P(640, 1416), half_w=5.8, scale=scale)
        draw_tapered_stroke(gold_mask, [P(624, 1450), P(646, 1452)], 3.8, 3.6, scale=scale)


# ---------------------------------------------------------------------------
# 7. Foot leafy sprays & smooth spiral curl (both feet)
# ---------------------------------------------------------------------------
def redraw_foot_leaves(gold_mask: np.ndarray, scale: float = 2.0):
    clear_left = [
        (312, 1752), (448, 1752), (496, 1776), (500, 1824),
        (430, 1824), (392, 1818), (350, 1806), (312, 1796),
    ]
    clear_mirrored_poly(gold_mask, clear_left, scale=scale)
    for p, r in [
        ((352, 1754), 7.0), ((392, 1754), 9.0), ((434, 1754), 6.0),
        ((384, 1821), 5.0), ((465, 1818), 11.0), ((454, 1770), 6.0),
        ((506, 1794), 9.5), ((506, 1782), 9.0),
    ]:
        for pt in (p, mirror_pt(p)):
            cv2.circle(gold_mask, (int(round(pt[0] * scale)), int(round(pt[1] * scale))), int(round(r * scale)), 0, -1)

    for flip in (False, True):
        def P(x, y):
            return mirror_pt((x, y)) if flip else (x, y)

        stem = eval_cubic([P(504, 1797), P(442, 1794), P(388, 1776), P(336, 1774)], 40)
        draw_tapered_stroke(gold_mask, stem, 4.4, 2.8, scale=scale)

        # Clean spiral curl shifted slightly down-left so it nests harmoniously below the stem
        curl = eval_cubic([P(406, 1787), P(384, 1796), P(384, 1828), P(414, 1820)], 28)
        draw_tapered_stroke(gold_mask, curl, 3.6, 2.8, scale=scale)
        cv2.circle(gold_mask, (int(round(P(414, 1813)[0] * scale)), int(round(1813 * scale))),
                   int(round(3.8 * scale)), 255, -1, lineType=cv2.LINE_AA)

        leaves = [
            (0.18, (-20, -24), (-22, 22), 6.2),
            (0.44, (-18, -22), (-20, 22), 6.0),
            (0.68, (-16, -20), (-16, 22), 5.8),
            (0.88, (-14, -18), (-16, 20), 5.5),
        ]
        for t, (udx, udy), (ddx, ddy), hw in leaves:
            bp, _ = stem_pt_and_tan(stem, t)
            draw_leaf(gold_mask, bp, (bp[0] + (-udx if flip else udx), bp[1] + udy), half_w=hw, scale=scale)
            draw_leaf(gold_mask, bp, (bp[0] + (-ddx if flip else ddx), bp[1] + ddy), half_w=hw, scale=scale)

        draw_leaf(gold_mask, P(338, 1774), P(318, 1796), half_w=5.4, scale=scale)


def apply_leaves_polish(gold_mask: np.ndarray, scale: float = 2.0) -> None:
    """Run all 7 parametric leaf sprig polish passes on gold_mask."""
    redraw_inner_ear_leaves(gold_mask, scale=scale)
    redraw_lower_ear_leaves(gold_mask, scale=scale)
    redraw_forehead_leaves(gold_mask, scale=scale)
    redraw_cheek_leaves(gold_mask, scale=scale)
    redraw_chest_flank_leaves(gold_mask, scale=scale)
    clean_paw_twig_leaves(gold_mask, scale=scale)
    redraw_foot_leaves(gold_mask, scale=scale)

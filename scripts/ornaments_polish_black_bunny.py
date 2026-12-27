#!/usr/bin/env python3
"""Parametric Bezier & geometric ornament polisher for bunny-front-black-gold.

Fixes all remaining visual & botanical flaws in `gold_mask` and `white_mask`
(at 2x = 3000x4000) with crisp, symmetric, anatomically connected vector art:
  1. Concentric hanging hole gold pad (eliminates top shadow crescent).
  2. Stray edge specks (left ear tip, left ankle crook) & broken C-rings below paws.
  3. Smooth symmetrical eye pupils & crisp decorative open gold rings.
  4. Center chest egg: sculpted 3-petal tulips, continuous lily-of-the-valley arches
     with crisp scalloped bells, and clean top zigzag & bottom dotted bands.
  5. Hip eggs: slender 8-petal white starflowers, continuous gold chevron band,
     crisp floral vine, and symmetric 7-dot white lower band.
  6. Chest side eggs: clean white scalloped cap & wave, crisp floral vine, and
     continuous lower gold zigzag band.
  7. Ear eggs: clean white dot row, continuous gold zigzag band, and crisp floral vine.
  8. Botanical polish: cheek white-tipped buds & berries, front-paw white-tipped oval
     buds, lower belly floral sprays, and ankle white-stemmed twigs.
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


def eval_quad(ctrl, n: int = 28):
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


def draw_polyline(canvas: np.ndarray, pts, thickness: float, scale: float = 2.0, value: int = 255):
    if len(pts) < 2:
        return
    arr = to_px(pts, scale)
    cv2.polylines(canvas, [arr], False, value, thickness=max(1, int(round(thickness * scale))), lineType=cv2.LINE_AA)


def draw_tapered_stroke(canvas: np.ndarray, pts, w_start: float, w_end: float, scale: float = 2.0, value: int = 255):
    """Draw a smooth tapered curve as a filled polygon."""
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
    # Round caps
    cv2.circle(canvas, (int(round(pts[0][0] * scale)), int(round(pts[0][1] * scale))),
               max(1, int(round(0.5 * w_start * scale))), value, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (int(round(pts[-1][0] * scale)), int(round(pts[-1][1] * scale))),
               max(1, int(round(0.5 * w_end * scale))), value, -1, lineType=cv2.LINE_AA)


def draw_leaf(canvas: np.ndarray, base, tip, half_w: float, curve: float = 0.0, scale: float = 2.0, value: int = 255):
    """Draw a crisp pointed botanical leaf from base to tip with optional bend."""
    dx, dy = tip[0] - base[0], tip[1] - base[1]
    L = math.hypot(dx, dy)
    if L < 1e-3:
        return
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    c1_l = (base[0] + ux * L * 0.28 + nx * (half_w * 0.95 + curve * L),
            base[1] + uy * L * 0.28 + ny * (half_w * 0.95 + curve * L))
    c2_l = (base[0] + ux * L * 0.72 + nx * (half_w * 0.70 + curve * L * 0.6),
            base[1] + uy * L * 0.72 + ny * (half_w * 0.70 + curve * L * 0.6))
    c1_r = (base[0] + ux * L * 0.72 - nx * (half_w * 0.70 - curve * L * 0.6),
            base[1] + uy * L * 0.72 - ny * (half_w * 0.70 - curve * L * 0.6))
    c2_r = (base[0] + ux * L * 0.28 - nx * (half_w * 0.95 - curve * L),
            base[1] + uy * L * 0.28 - ny * (half_w * 0.95 - curve * L))
    pts = eval_cubic((base, c1_l, c2_l, tip), 20) + eval_cubic((tip, c1_r, c2_r, base), 20)
    cv2.fillPoly(canvas, [to_px(pts, scale)], value, lineType=cv2.LINE_AA)


def draw_rounded_petal(canvas: np.ndarray, base, tip, half_w: float, scale: float = 2.0, value: int = 255):
    dx, dy = tip[0] - base[0], tip[1] - base[1]
    L = math.hypot(dx, dy)
    if L < 1e-3:
        return
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    c1_l = (base[0] + ux * L * 0.25 + nx * half_w * 0.85, base[1] + uy * L * 0.25 + ny * half_w * 0.85)
    c2_l = (base[0] + ux * L * 0.88 + nx * half_w * 1.05, base[1] + uy * L * 0.88 + ny * half_w * 1.05)
    c1_r = (base[0] + ux * L * 0.88 - nx * half_w * 1.05, base[1] + uy * L * 0.88 - ny * half_w * 1.05)
    c2_r = (base[0] + ux * L * 0.25 - nx * half_w * 0.85, base[1] + uy * L * 0.25 - ny * half_w * 0.85)
    pts = eval_cubic((base, c1_l, c2_l, tip), 20) + eval_cubic((tip, c1_r, c2_r, base), 20)
    cv2.fillPoly(canvas, [to_px(pts, scale)], value, lineType=cv2.LINE_AA)


def draw_rosette(canvas: np.ndarray, center, n_petals: int, r_in: float, r_out: float, petal_w: float,
                 center_r: float = 0.0, center_hole_r: float = 0.0, rot_deg: float = 0.0,
                 scale: float = 2.0, value: int = 255):
    cx, cy = center
    rot = math.radians(rot_deg)
    for k in range(n_petals):
        ang = rot + (2.0 * math.pi * k) / n_petals - math.pi / 2.0
        b = (cx + math.cos(ang) * r_in, cy + math.sin(ang) * r_in)
        t = (cx + math.cos(ang) * r_out, cy + math.sin(ang) * r_out)
        draw_rounded_petal(canvas, b, t, half_w=petal_w, scale=scale, value=value)
    if center_r > 0:
        cv2.circle(canvas, (int(round(cx * scale)), int(round(cy * scale))),
                   max(1, int(round(center_r * scale))), value, -1, lineType=cv2.LINE_AA)
    if center_hole_r > 0:
        cv2.circle(canvas, (int(round(cx * scale)), int(round(cy * scale))),
                   max(1, int(round(center_hole_r * scale))), 0, -1, lineType=cv2.LINE_AA)


def draw_open_ring(canvas: np.ndarray, center, r_out: float, r_in: float, scale: float = 2.0, clear_r: float = None):
    cx, cy = center
    cr = clear_r if clear_r is not None else (r_out + 2.0)
    c_px = (int(round(cx * scale)), int(round(cy * scale)))
    cv2.circle(canvas, c_px, int(round(cr * scale)), 0, -1)
    cv2.circle(canvas, c_px, max(1, int(round(r_out * scale))), 255, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, c_px, max(1, int(round(r_in * scale))), 0, -1, lineType=cv2.LINE_AA)


def draw_dot(canvas: np.ndarray, center, r: float, scale: float = 2.0, value: int = 255):
    cv2.circle(canvas, (int(round(center[0] * scale)), int(round(center[1] * scale))),
               max(1, int(round(r * scale))), value, -1, lineType=cv2.LINE_AA)


# ---------------------------------------------------------------------------
# 1. Hanging ring, stray edge specks, broken C-rings, eye pupils & open rings
# ---------------------------------------------------------------------------
def fix_hanging_ring_and_specks(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0):
    # Perfect concentric gold ring around hanging hole (749.5, 319.0)
    c_px = (int(round(749.5 * scale)), int(round(319.0 * scale)))
    cv2.circle(gold_mask, c_px, int(round(68.5 * scale)), 0, -1)
    cv2.circle(white_mask, c_px, int(round(68.5 * scale)), 0, -1)
    cv2.circle(gold_mask, c_px, int(round(62.5 * scale)), 255, -1, lineType=cv2.LINE_AA)
    cv2.circle(gold_mask, c_px, int(round(30.5 * scale)), 0, -1, lineType=cv2.LINE_AA)

    # Stray gold speck on left ear peak outer black edge (and mirrored right)
    for pt in [(415, 114), (425, 112), (408, 120)]:
        for p in (pt, mirror_pt(pt)):
            cv2.circle(gold_mask, (int(round(p[0] * scale)), int(round(p[1] * scale))), int(round(10 * scale)), 0, -1)
            cv2.circle(white_mask, (int(round(p[0] * scale)), int(round(p[1] * scale))), int(round(10 * scale)), 0, -1)

    # Stray gold half-dot in left ankle crook (349, 1705) & mirrored right
    for p in ((349, 1705), mirror_pt((349, 1705))):
        cv2.circle(gold_mask, (int(round(p[0] * scale)), int(round(p[1] * scale))), int(round(14 * scale)), 0, -1)
        cv2.circle(white_mask, (int(round(p[0] * scale)), int(round(p[1] * scale))), int(round(14 * scale)), 0, -1)

    # Broken C-shaped gold half-rings below front paws (700, 1695) & mirrored right (799, 1695)
    for p in ((700, 1695), mirror_pt((700, 1695))):
        cv2.circle(gold_mask, (int(round(p[0] * scale)), int(round(p[1] * scale))), int(round(20 * scale)), 0, -1)


def fix_pupils_and_open_rings(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0):
    # Smooth symmetrical oval eye pupils
    for cx in (610.0, mirror_pt((610.0, 0))[0]):
        c_px = (int(round(cx * scale)), int(round(811.0 * scale)))
        cv2.ellipse(gold_mask, c_px, (int(round(15 * scale)), int(round(19 * scale))), 0, 0, 360, 0, -1)
        cv2.ellipse(gold_mask, c_px, (int(round(11.0 * scale)), int(round(15.5 * scale))), 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)

    # Crisp symmetrical decorative open gold rings (o) at exact measured centroids
    rings = [
        ((713.0, 1435.0), 7.4, 3.3),   # below center egg
        ((592.2, 926.0), 6.8, 3.0),    # upper cheek ring
        ((593.6, 989.1), 7.0, 3.1),    # lower cheek ring
        ((646.5, 970.1), 5.8, 2.5),    # inside muzzle ring
        ((626.7, 1054.1), 5.8, 2.5),   # jawline ring 1
        ((646.9, 1060.6), 5.4, 2.3),   # jawline ring 2
    ]
    for pt, r_out, r_in in rings:
        for p in (pt, mirror_pt(pt)):
            draw_open_ring(gold_mask, p, r_out, r_in, scale=scale)


# ---------------------------------------------------------------------------
# 2. Center chest egg: sculpted tulips, lily-of-the-valley, and crisp bands
# ---------------------------------------------------------------------------
def draw_tulip(canvas: np.ndarray, center, scale_t: float, tilt_deg: float, scale: float = 2.0):
    """Draw a crisp 3-petal sculpted tulip head with thin dark petal-separation slits."""
    cx, cy = center
    ang = math.radians(tilt_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    def xform(x, y):
        return (cx + (x * ca - y * sa) * scale_t, cy + (x * sa + y * ca) * scale_t)

    # Center petal (plump upright almond)
    c_poly = (
        eval_cubic([xform(0, 22), xform(-13, 18), xform(-14, -10), xform(0, -28)], 20)
        + eval_cubic([xform(0, -28), xform(14, -10), xform(13, 18), xform(0, 22)], 20)
    )
    cv2.fillPoly(canvas, [to_px(c_poly, scale)], 255, lineType=cv2.LINE_AA)

    # Left outer petal (curved wing with pointed tip)
    l_poly = (
        eval_cubic([xform(-3, 22), xform(-22, 17), xform(-26, -6), xform(-21, -24)], 20)
        + eval_cubic([xform(-21, -24), xform(-10, -14), xform(-10, 8), xform(-3, 22)], 20)
    )
    # Right outer petal
    r_poly = (
        eval_cubic([xform(3, 22), xform(22, 17), xform(26, -6), xform(21, -24)], 20)
        + eval_cubic([xform(21, -24), xform(10, -14), xform(10, 8), xform(3, 22)], 20)
    )
    cv2.fillPoly(canvas, [to_px(l_poly, scale)], 255, lineType=cv2.LINE_AA)
    cv2.fillPoly(canvas, [to_px(r_poly, scale)], 255, lineType=cv2.LINE_AA)

    # Thin crisp dark slits between center petal and outer petals so silhouette reads clearly
    slit_l = eval_cubic([xform(-4, 17), xform(-12, 8), xform(-13, -5), xform(-9, -15)], 16)
    slit_r = eval_cubic([xform(4, 17), xform(12, 8), xform(13, -5), xform(9, -15)], 16)
    draw_polyline(canvas, slit_l, thickness=2.2 * scale_t, scale=scale, value=0)
    draw_polyline(canvas, slit_r, thickness=2.2 * scale_t, scale=scale, value=0)


def draw_lily_bell(canvas: np.ndarray, top_pt, size: float, tilt_deg: float, scale: float = 2.0):
    """Draw a crisp drooping lily-of-the-valley bell with 3 scalloped rim points."""
    tx, ty = top_pt
    ang = math.radians(tilt_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    def xform(x, y):
        return (tx + (x * ca - y * sa) * size, ty + (x * sa + y * ca) * size)

    # Bell body: rounded dome at top, flaring to 3 crisp scalloped tips at bottom
    pts = (
        eval_cubic([xform(0, 0), xform(-9, 1), xform(-12, 10), xform(-13, 19)], 16)
        + eval_quad([xform(-13, 19), xform(-7, 17), xform(-5, 22)], 10)
        + eval_quad([xform(-5, 22), xform(0, 18), xform(5, 22)], 10)
        + eval_quad([xform(5, 22), xform(7, 17), xform(13, 19)], 10)
        + eval_cubic([xform(13, 19), xform(12, 10), xform(9, 1), xform(0, 0)], 16)
    )
    cv2.fillPoly(canvas, [to_px(pts, scale)], 255, lineType=cv2.LINE_AA)


def redraw_center_egg_flora_and_bands(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0):
    """Redraw the interior of the center chest egg (tulips, lilies-of-the-valley, and bottom dot band)."""
    # Compute an inner egg clip mask so we never damage the outer gold egg rim
    h, w = gold_mask.shape
    egg_clip = np.zeros((h, w), dtype=np.uint8)
    # Upper/floral clip stays strictly inside the narrower upper ovoid shoulders
    cv2.ellipse(egg_clip, (int(round(749.5 * scale)), int(round(1287.5 * scale))),
                (int(round(91.0 * scale)), int(round(128.0 * scale))), 0, 0, 360, 255, -1)
    # Wider clip for the fuller bottom beaded band so rails weld seamlessly into the lower rim
    band_clip = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(band_clip, (int(round(749.5 * scale)), int(round(1287.5 * scale))),
                (int(round(106.0 * scale)), int(round(130.0 * scale))), 0, 0, 360, 255, -1)

    # 1. Erase old tulips & lilies-of-the-valley inside the central floral window (y=1226..1372)
    flora_clear = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(flora_clear, (int(round(654 * scale)), int(round(1226 * scale))),
                  (int(round(846 * scale)), int(round(1372 * scale))), 255, -1)
    flora_clear = cv2.bitwise_and(flora_clear, egg_clip)
    gold_mask[flora_clear > 0] = 0
    white_mask[flora_clear > 0] = 0

    # Draw into a temporary layer clipped by egg_clip
    layer = np.zeros((h, w), dtype=np.uint8)

    # --- Base curving tulip/grass leaves ---
    # Left sweeping blade
    l_blade = (
        eval_cubic([(700, 1370), (675, 1358), (664, 1338), (656, 1316)], 20)
        + eval_cubic([(656, 1316), (672, 1330), (688, 1348), (708, 1370)], 20)
    )
    cv2.fillPoly(layer, [to_px(l_blade, scale)], 255, lineType=cv2.LINE_AA)

    # Left bud + stem
    bud_stem = eval_cubic([(710, 1370), (702, 1342), (690, 1318), (675, 1304)], 20)
    draw_tapered_stroke(layer, bud_stem, 3.5, 2.2, scale=scale)
    draw_leaf(layer, (682, 1314), (660, 1286), half_w=7.5, curve=0.05, scale=scale)

    # Left tulip stem & head
    lt_stem = eval_cubic([(714, 1370), (710, 1336), (703, 1306), (696, 1282)], 20)
    draw_tapered_stroke(layer, lt_stem, 3.8, 2.6, scale=scale)
    draw_tulip(layer, (690, 1265), scale_t=0.92, tilt_deg=-15.0, scale=scale)

    # Central tall tulip grass blades flanking center stem
    blade_cl = (
        eval_cubic([(736, 1370), (722, 1344), (716, 1314), (719, 1286)], 20)
        + eval_cubic([(719, 1286), (729, 1312), (736, 1342), (745, 1370)], 20)
    )
    cv2.fillPoly(layer, [to_px(blade_cl, scale)], 255, lineType=cv2.LINE_AA)

    blade_cr = (
        eval_cubic([(748, 1370), (750, 1342), (754, 1316), (756, 1296)], 20)
        + eval_cubic([(756, 1296), (762, 1320), (760, 1346), (755, 1370)], 20)
    )
    cv2.fillPoly(layer, [to_px(blade_cr, scale)], 255, lineType=cv2.LINE_AA)

    # Small inner-right accent blade
    draw_leaf(layer, (758, 1370), (776, 1336), half_w=5.0, curve=-0.06, scale=scale)

    # Center tall tulip stem & head
    ct_stem = eval_cubic([(744, 1370), (742, 1334), (743, 1300), (744, 1274)], 20)
    draw_tapered_stroke(layer, ct_stem, 4.0, 2.8, scale=scale)
    draw_tulip(layer, (744, 1252), scale_t=1.06, tilt_deg=2.0, scale=scale)

    def _cubic_pt_tan(ctrl, t: float):
        p0, p1, p2, p3 = ctrl
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
        dx = 3 * u**2 * (p1[0] - p0[0]) + 6 * u * t * (p2[0] - p1[0]) + 3 * t**2 * (p3[0] - p2[0])
        dy = 3 * u**2 * (p1[1] - p0[1]) + 6 * u * t * (p2[1] - p1[1]) + 3 * t**2 * (p3[1] - p2[1])
        L = max(1e-6, math.hypot(dx, dy))
        return (x, y), (dx / L, dy / L)

    def _draw_drooping_bell(ctrl, t: float, dx_drop: float, dy_drop: float, size: float, tilt_deg: float, w_base: float = 2.5):
        """Attach a pedicel tangentially at parameter t along ctrl so it grows smoothly out of the stem."""
        (sx, sy), (tx, ty) = _cubic_pt_tan(ctrl, t)
        end = (sx + dx_drop, sy + dy_drop)
        # First control point leaves along the stem's forward tangent; second drops straight into bell crown
        c1 = (sx + tx * 8.0, sy + ty * 8.0)
        c2 = (end[0], end[1] - max(4.0, dy_drop * 0.45))
        ped = eval_cubic([ (sx, sy), c1, c2, end ], 18)
        draw_tapered_stroke(layer, ped, w_base, 1.9, scale=scale)
        draw_lily_bell(layer, (end[0], end[1] - 1.5), size=size, tilt_deg=tilt_deg, scale=scale)

    # --- Lily-of-the-valley main arch & 4 drooping bells ---
    arch1_ctrl = [(760, 1370), (762, 1306), (776, 1244), (816, 1245)]
    arch1 = eval_cubic(arch1_ctrl, 48)
    draw_tapered_stroke(layer, arch1, 3.6, 2.2, scale=scale)

    # Smooth terminal droop at tip of arch1 + 3 tangential side pedicels
    _draw_drooping_bell(arch1_ctrl, 0.99, 6.0, 9.0, size=0.90, tilt_deg=-7.0, w_base=2.2)
    _draw_drooping_bell(arch1_ctrl, 0.72, 11.0, 13.0, size=0.96, tilt_deg=-6.0, w_base=2.4)
    _draw_drooping_bell(arch1_ctrl, 0.49, 13.0, 13.0, size=1.00, tilt_deg=-5.0, w_base=2.5)
    _draw_drooping_bell(arch1_ctrl, 0.29, 14.0, 13.0, size=0.98, tilt_deg=-4.0, w_base=2.6)

    # --- Lily-of-the-valley secondary right arch & 2 drooping bells (safely inside egg_clip) ---
    arch2_ctrl = [(796, 1370), (796, 1326), (804, 1294), (819, 1295)]
    arch2 = eval_cubic(arch2_ctrl, 40)
    draw_tapered_stroke(layer, arch2, 3.2, 2.0, scale=scale)

    _draw_drooping_bell(arch2_ctrl, 0.99, 4.0, 9.0, size=0.84, tilt_deg=-5.0, w_base=2.0)
    _draw_drooping_bell(arch2_ctrl, 0.56, 9.0, 11.0, size=0.84, tilt_deg=-4.0, w_base=2.2)

    # Right-side sweeping grass blades at bottom (clear of all bells and egg_clip)
    draw_leaf(layer, (792, 1370), (784, 1350), half_w=4.4, curve=0.04, scale=scale)
    r_blade = (
        eval_cubic([(798, 1370), (812, 1358), (822, 1346), (826, 1334)], 20)
        + eval_cubic([(826, 1334), (818, 1348), (808, 1359), (792, 1370)], 20)
    )
    cv2.fillPoly(layer, [to_px(r_blade, scale)], 255, lineType=cv2.LINE_AA)

    # Remove tiny leftover specks right of the secondary arch (between bell 5 and the egg rim)
    cv2.circle(gold_mask, (int(round(838 * scale)), int(round(1297 * scale))), int(round(5 * scale)), 0, -1)
    cv2.line(gold_mask, (int(round(839 * scale)), int(round(1316 * scale))),
             (int(round(832 * scale)), int(round(1346 * scale))), 0, max(1, int(round(6 * scale))))

    # --- Clean bottom beaded/dotted band (continuous rim-to-rim, zero end blobs) ---
    xs_clr = np.linspace(640, 859, 80)
    band_top_pts = [(x, 1373.5 - 12.0 * ((x - 749.5) / 100.0) ** 2) for x in xs_clr]
    band_bot_pts = [(x, 1395.5 - 12.0 * ((x - 749.5) / 100.0) ** 2) for x in xs_clr]
    band_clear = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(band_clear, [to_px(band_top_pts + list(reversed(band_bot_pts)), scale)], 255)
    band_clear = cv2.bitwise_and(band_clear, band_clip)
    gold_mask[band_clear > 0] = 0
    layer[band_clear > 0] = 0

    # Composite floral layer clipped to egg_clip onto gold_mask
    layer = cv2.bitwise_and(layer, egg_clip)
    gold_mask[layer > 0] = 255

    # Upper & lower smooth curved rails + 9 crisp dots clipped to wider band_clip
    band_layer = np.zeros((h, w), dtype=np.uint8)
    xs_rail = np.linspace(640, 859, 80)
    rail_top = [(x, 1375.5 - 12.0 * ((x - 749.5) / 100.0) ** 2) for x in xs_rail]
    rail_bot = [(x, 1393.5 - 12.0 * ((x - 749.5) / 100.0) ** 2) for x in xs_rail]
    draw_polyline(band_layer, rail_top, thickness=4.0, scale=scale, value=255)
    draw_polyline(band_layer, rail_bot, thickness=4.0, scale=scale, value=255)
    # 9 crisp, evenly spaced dots with clean breathing room from the inner egg rim
    for k in range(9):
        u = -0.74 + 1.48 * (k / 8.0)
        x = 749.5 + u * 96.0
        y = 1384.5 - 12.0 * ((x - 749.5) / 100.0) ** 2
        draw_dot(band_layer, (x, y), 3.6, scale=scale, value=255)
    band_layer = cv2.bitwise_and(band_layer, band_clip)
    gold_mask[band_layer > 0] = 255


# ---------------------------------------------------------------------------
# 3. True parametric ovoid egg engine (complete rim + seamless interior bands)
# ---------------------------------------------------------------------------
def _egg_frame(cx, cy, ang_deg, bend=0.0):
    rad = math.radians(ang_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def pt(u, v):
        # Local (u along width, v along height) with gentle upward arch
        vb = v - bend * (u * u)
        return (cx + u * ca - vb * sa, cy + u * sa + vb * ca)

    return pt


def _egg_outline_pts(cx, cy, rx, ry, tilt_deg, taper=0.13, n=120):
    """True ovoid egg curve: narrower at the crown (v<0), fuller at the base (v>0)."""
    rad = math.radians(tilt_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    pts = []
    for i in range(n):
        th = 2.0 * math.pi * i / n
        s = math.sin(th)
        c = math.cos(th)
        u = rx * c * (1.0 + taper * s)
        v = ry * s
        pts.append((cx + u * ca - v * sa, cy + u * sa + v * ca))
    return pts


def _draw_egg_zigzag_band(canvas: np.ndarray, pt_fn, u_min, u_max, v_top, v_bot,
                          n_peaks: int, rail_w: float, zig_w: float, scale: float = 2.0):
    us = np.linspace(u_min, u_max, 60)
    draw_polyline(canvas, [pt_fn(u, v_top) for u in us], thickness=rail_w, scale=scale, value=255)
    draw_polyline(canvas, [pt_fn(u, v_bot) for u in us], thickness=rail_w, scale=scale, value=255)
    zig = []
    steps = n_peaks * 2
    for i in range(steps + 1):
        u = u_min + (u_max - u_min) * (i / steps)
        v = (v_top + 1.5) if (i % 2 == 0) else (v_bot - 1.5)
        zig.append(pt_fn(u, v))
    draw_polyline(canvas, zig, thickness=zig_w, scale=scale, value=255)


def _draw_crown_petal_fan(canvas: np.ndarray, pt_fn, v_anchor: float, direction: float,
                          n_petals: int, length: float, half_w: float, spread_deg: float,
                          scale: float = 2.0, value: int = 255):
    """Draw a crisp radiating fan of pointed/rounded petals at an egg's top (direction=+1) or bottom (direction=-1)."""
    base = pt_fn(0.0, v_anchor)
    for k in range(n_petals):
        frac = -1.0 + 2.0 * k / max(1, n_petals - 1)
        ang = math.radians(frac * spread_deg)
        # Central petal slightly longer than outer petals
        L = length * (1.0 - 0.18 * (frac * frac))
        u_tip = math.sin(ang) * L
        v_tip = v_anchor + direction * math.cos(ang) * L
        draw_leaf(canvas, base, pt_fn(u_tip, v_tip), half_w=half_w * (1.0 - 0.12 * abs(frac)), scale=scale, value=value)
        # Subtle dark inner slit on the larger petals for engraved look
        if L >= 20.0:
            s_b = pt_fn(u_tip * 0.22, v_anchor + direction * math.cos(ang) * L * 0.22)
            s_t = pt_fn(u_tip * 0.65, v_anchor + direction * math.cos(ang) * L * 0.65)
            draw_polyline(canvas, [s_b, s_t], thickness=1.8, scale=scale, value=0)


def redraw_hip_eggs(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0):
    """Complete parametric ovoid redraw (rim + all bands + crown cap) for both large hip eggs."""
    h, w = gold_mask.shape

    def _one(flip: bool):
        cx, cy = (mirror_pt((457.0, 1597.0))[0], 1597.0) if flip else (457.0, 1597.0)
        ang = 16.5 if flip else -16.5
        rx, ry, taper = 74.0, 97.0, 0.13
        rim_w = 5.6
        pt = _egg_frame(cx, cy, ang, bend=0.0022)

        # 1. Cleanly erase entire old egg (interior + old jagged rim) without touching bow/lace
        clear_pts = _egg_outline_pts(cx, cy - 2.0, rx + 7.5, ry + 8.5, ang, taper=taper)
        cv2.fillPoly(gold_mask, [to_px(clear_pts, scale)], 0)
        cv2.fillPoly(white_mask, [to_px(clear_pts, scale)], 0)

        # Exact inner egg clip mask so every band meets the rim seamlessly with zero gaps
        inner_pts = _egg_outline_pts(cx, cy, rx - 1.5, ry - 1.5, ang, taper=taper)
        clip = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(clip, [to_px(inner_pts, scale)], 255)

        g_lay = np.zeros((h, w), dtype=np.uint8)
        w_lay = np.zeros((h, w), dtype=np.uint8)

        # 2. Crisp top petal crown cap
        _draw_crown_petal_fan(g_lay, pt, v_anchor=-ry + 2.0, direction=+1.0,
                              n_petals=5, length=34.0, half_w=7.2, spread_deg=56.0, scale=scale)

        # 3. Three crisp slender 8-petal white starflowers (* * *) + 2 gold accent dots
        for u_f in (-39.0, 0.0, 39.0):
            draw_rosette(w_lay, pt(u_f, -44.0), n_petals=8, r_in=2.4, r_out=11.5, petal_w=2.1,
                         center_r=2.8, rot_deg=ang, scale=scale, value=255)
        for u_d in (-19.5, 19.5):
            draw_dot(g_lay, pt(u_d, -44.0), 2.5, scale=scale, value=255)

        # 4. Crisp continuous gold chevron/zigzag band (extends past rim, clipped cleanly!)
        _draw_egg_zigzag_band(g_lay, pt, -84.0, 84.0, -24.5, -9.5, n_peaks=11, rail_w=4.0, zig_w=2.8, scale=scale)

        # 5. Crisp gold floral vine (center 6-petal rosette + 2 side 5-petal flowers + stem & leaves)
        vine_us = np.linspace(-62.0, 62.0, 44)
        draw_polyline(g_lay, [pt(u, 17.5 + 2.5 * math.sin(u * 0.055)) for u in vine_us], thickness=2.8, scale=scale)
        for u_l, dv, side in [(-32, -14, -1), (-25, 14, 1), (27, -14, -1), (33, 14, 1)]:
            b = pt(u_l, 17.5)
            t = pt(u_l + (-11 if u_l < 0 else 11), 17.5 + dv)
            draw_leaf(g_lay, b, t, half_w=4.5, curve=0.04 * side, scale=scale)
        draw_rosette(g_lay, pt(0.0, 17.0), n_petals=6, r_in=4.5, r_out=16.5, petal_w=5.0,
                     center_r=5.2, center_hole_r=2.2, rot_deg=ang, scale=scale, value=255)
        for u_s in (-52.0, 52.0):
            draw_rosette(g_lay, pt(u_s, 17.0), n_petals=5, r_in=3.0, r_out=11.0, petal_w=3.5,
                         center_r=3.5, center_hole_r=1.5, rot_deg=ang, scale=scale, value=255)

        # 6. Crisp bottom white dotted band (extends past rim, clipped cleanly! 7 symmetric white dots)
        us_b = np.linspace(-84.0, 84.0, 50)
        draw_polyline(g_lay, [pt(u, 48.0) for u in us_b], thickness=4.0, scale=scale)
        draw_polyline(g_lay, [pt(u, 65.0) for u in us_b], thickness=4.0, scale=scale)
        for u_dot in np.linspace(-50.0, 50.0, 7):
            draw_dot(w_lay, pt(u_dot, 56.5), 3.2, scale=scale, value=255)

        g_lay = cv2.bitwise_and(g_lay, clip)
        w_lay = cv2.bitwise_and(w_lay, clip)
        gold_mask[g_lay > 0] = 255
        white_mask[w_lay > 0] = 255

        # 7. Draw crisp continuous outer gold ovoid rim on top so every join is watertight
        rim_pts = _egg_outline_pts(cx, cy, rx, ry, ang, taper=taper)
        cv2.polylines(gold_mask, [to_px(rim_pts, scale)], True, 255,
                      thickness=max(1, int(round(rim_w * scale))), lineType=cv2.LINE_AA)

    _one(False)
    _one(True)


def redraw_side_eggs(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0):
    """Complete parametric ovoid redraw (rim + all bands + crisp floral vine) for both chest side eggs."""
    h, w = gold_mask.shape

    def _one(flip: bool):
        cx, cy = (mirror_pt((521.0, 1332.0))[0], 1332.0) if flip else (521.0, 1332.0)
        ang = 15.0 if flip else -15.0
        rx, ry, taper = 48.5, 64.5, 0.13
        rim_w = 4.8
        pt = _egg_frame(cx, cy, ang, bend=0.0026)

        # 1. Cleanly erase entire old egg (interior + old rim) without nicking scroll curl below
        clear_pts = _egg_outline_pts(cx, cy - 4.5, rx + 6.5, ry + 8.0, ang, taper=taper)
        cv2.fillPoly(gold_mask, [to_px(clear_pts, scale)], 0)
        cv2.fillPoly(white_mask, [to_px(clear_pts, scale)], 0)

        inner_pts = _egg_outline_pts(cx, cy, rx - 1.2, ry - 1.2, ang, taper=taper)
        clip = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(clip, [to_px(inner_pts, scale)], 255)

        g_lay = np.zeros((h, w), dtype=np.uint8)
        w_lay = np.zeros((h, w), dtype=np.uint8)

        # 2. Clean top white scalloped crown (v=-50..-37) + gold separator rail + gold scallop
        us_cap = np.linspace(-34.0, 34.0, 40)
        cap_wave = [pt(u, -44.0 + 4.8 * abs(math.sin((u + 34.0) * math.pi / 13.6))) for u in us_cap]
        draw_polyline(w_lay, cap_wave, thickness=3.0, scale=scale)
        draw_polyline(g_lay, [pt(u, -32.0) for u in np.linspace(-52, 52, 40)], thickness=3.2, scale=scale)

        # 3. Clean white scalloped wave band (v=-24..-12) extending smoothly to both rims
        us_w = np.linspace(-52.0, 52.0, 60)
        wave_pts = [pt(u, -19.0 + 4.8 * abs(math.sin((u + 52.0) * math.pi / 14.8))) for u in us_w]
        draw_polyline(w_lay, wave_pts, thickness=3.2, scale=scale)

        # 4. Crisp gold floral vine (well-separated leaves & side flowers so nothing merges!)
        draw_polyline(g_lay, [pt(u, 8.5) for u in np.linspace(-36, 36, 30)], thickness=2.4, scale=scale)
        for u_l, dv in [(-18.5, -10.5), (-18.5, 10.5), (18.5, -10.5), (18.5, 10.5)]:
            draw_leaf(g_lay, pt(u_l, 8.5), pt(u_l + (-7.5 if u_l < 0 else 7.5), 8.5 + dv), half_w=3.2, scale=scale)
        draw_rosette(g_lay, pt(0.0, 8.5), n_petals=6, r_in=3.0, r_out=10.8, petal_w=3.3,
                     center_r=3.4, center_hole_r=1.4, rot_deg=ang, scale=scale)
        for u_s in (-33.5, 33.5):
            draw_rosette(g_lay, pt(u_s, 8.5), n_petals=5, r_in=2.0, r_out=7.0, petal_w=2.2,
                         center_r=2.3, center_hole_r=1.0, rot_deg=ang, scale=scale)

        # 5. Crisp lower gold zigzag band extending to both rims + 3 symmetric gold dots below
        _draw_egg_zigzag_band(g_lay, pt, -54.0, 54.0, 27.0, 39.0, n_peaks=9, rail_w=3.2, zig_w=2.4, scale=scale)
        for u_d in (-15.0, 0.0, 15.0):
            draw_dot(g_lay, pt(u_d, 48.0), 2.4, scale=scale)

        g_lay = cv2.bitwise_and(g_lay, clip)
        w_lay = cv2.bitwise_and(w_lay, clip)
        gold_mask[g_lay > 0] = 255
        white_mask[w_lay > 0] = 255

        # 6. Draw crisp continuous outer gold ovoid rim
        rim_pts = _egg_outline_pts(cx, cy, rx, ry, ang, taper=taper)
        cv2.polylines(gold_mask, [to_px(rim_pts, scale)], True, 255,
                      thickness=max(1, int(round(rim_w * scale))), lineType=cv2.LINE_AA)

    _one(False)
    _one(True)


def redraw_ear_eggs(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0):
    """Complete parametric ovoid redraw (rim + crown/base caps + all bands + floral vine) for both ear eggs."""
    h, w = gold_mask.shape

    def _one(flip: bool):
        cx, cy = (mirror_pt((534.0, 433.0))[0], 433.0) if flip else (534.0, 433.0)
        ang = 16.0 if flip else -16.0
        rx, ry, taper = 69.0, 88.0, 0.13
        rim_w = 5.4
        pt = _egg_frame(cx, cy, ang, bend=0.0023)

        # 1. Cleanly erase entire old egg (interior + old rim) without touching white lace border
        clear_pts = _egg_outline_pts(cx, cy - 1.0, rx + 7.0, ry + 8.5, ang, taper=taper)
        clear_gold_outer = _egg_outline_pts(cx + (-2.0 if flip else 2.0), cy + 1.5, rx + 8.5, ry + 10.5, ang, taper=taper)
        cv2.fillPoly(gold_mask, [to_px(clear_pts, scale)], 0)
        cv2.fillPoly(gold_mask, [to_px(clear_gold_outer, scale)], 0)
        cv2.fillPoly(white_mask, [to_px(clear_pts, scale)], 0)

        inner_pts = _egg_outline_pts(cx, cy, rx - 1.5, ry - 1.5, ang, taper=taper)
        clip = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(clip, [to_px(inner_pts, scale)], 255)

        g_lay = np.zeros((h, w), dtype=np.uint8)
        w_lay = np.zeros((h, w), dtype=np.uint8)

        # 2. Crisp top petal crown cap
        _draw_crown_petal_fan(g_lay, pt, v_anchor=-ry + 2.0, direction=+1.0,
                              n_petals=5, length=31.0, half_w=6.8, spread_deg=55.0, scale=scale)

        # 3. Evenly spaced white dots above the zigzag band (v=-43)
        for u_d in np.linspace(-45.0, 45.0, 7):
            draw_dot(w_lay, pt(u_d, -42.0), 2.9, scale=scale)

        # 4. Crisp continuous gold zigzag band extending to both rims (v=-33..-19)
        _draw_egg_zigzag_band(g_lay, pt, -78.0, 78.0, -33.0, -19.0, n_peaks=11, rail_w=3.6, zig_w=2.6, scale=scale)

        # 5. Crisp gold floral vine (v=-10..+24)
        draw_polyline(g_lay, [pt(u, 6.0) for u in np.linspace(-56, 56, 36)], thickness=2.6, scale=scale)
        for u_l, dv, side in [(-25, -12, -1), (-21, 12, 1), (23, -12, -1), (27, 12, 1)]:
            draw_leaf(g_lay, pt(u_l, 6.0), pt(u_l + (-10 if u_l < 0 else 10), 6.0 + dv), half_w=4.0, curve=0.04 * side, scale=scale)
        draw_rosette(g_lay, pt(0.0, 6.0), n_petals=6, r_in=4.0, r_out=15.0, petal_w=4.6,
                     center_r=4.8, center_hole_r=2.0, rot_deg=ang, scale=scale)
        for u_s in (-46.0, 46.0):
            draw_rosette(g_lay, pt(u_s, 6.0), n_petals=5, r_in=2.8, r_out=10.0, petal_w=3.2,
                         center_r=3.2, center_hole_r=1.3, rot_deg=ang, scale=scale)

        # 6. Lower gold scalloped lace band (v=+31..+42) + subtle white accent dots
        us_sc = np.linspace(-76.0, 76.0, 64)
        draw_polyline(g_lay, [pt(u, 32.0) for u in us_sc], thickness=3.4, scale=scale)
        sc_wave = [pt(u, 32.5 + 8.0 * abs(math.sin((u + 76.0) * math.pi / 15.2))) for u in us_sc]
        draw_polyline(g_lay, sc_wave, thickness=3.0, scale=scale)
        for u_wd in (-42.0, -31.0, 31.0, 42.0):
            draw_dot(w_lay, pt(u_wd, 49.0), 2.5, scale=scale)

        # 7. Crisp bottom petal crown cap
        _draw_crown_petal_fan(g_lay, pt, v_anchor=ry - 2.0, direction=-1.0,
                              n_petals=5, length=31.0, half_w=6.8, spread_deg=55.0, scale=scale)

        g_lay = cv2.bitwise_and(g_lay, clip)
        w_lay = cv2.bitwise_and(w_lay, clip)
        gold_mask[g_lay > 0] = 255
        white_mask[w_lay > 0] = 255

        # 8. Draw crisp continuous outer gold ovoid rim
        rim_pts = _egg_outline_pts(cx, cy, rx, ry, ang, taper=taper)
        cv2.polylines(gold_mask, [to_px(rim_pts, scale)], True, 255,
                      thickness=max(1, int(round(rim_w * scale))), lineType=cv2.LINE_AA)

    _one(False)
    _one(True)


# ---------------------------------------------------------------------------
# 4. Botanical polish: cheek buds, front paw buds, lower belly sprays, ankle twigs
# ---------------------------------------------------------------------------
def redraw_cheek_buds_and_berries(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0):
    """Crisp white-tipped cheek lotus buds & gold berry clusters on both cheeks."""
    def _one(flip: bool):
        def P(x, y):
            return mirror_pt((x, y)) if flip else (x, y)

        # A. Horizontal white-tipped lotus bud next to muzzle (exact measured center ~ (582, 956))
        c1 = P(582, 957)
        cv2.ellipse(white_mask, (int(round(c1[0] * scale)), int(round(c1[1] * scale))),
                    (int(round(23 * scale)), int(round(19 * scale))), 0, 0, 360, 0, -1)
        cv2.ellipse(gold_mask, (int(round(P(584, 958)[0] * scale)), int(round(958 * scale))),
                    (int(round(21 * scale)), int(round(17 * scale))), 0, 0, 360, 0, -1)

        # Short gold stem connecting from muzzle scroll
        draw_tapered_stroke(gold_mask, [P(608, 962), P(594, 959)], 3.2, 2.8, scale=scale)
        # 3 crisp white pointed petals fanning left
        draw_leaf(white_mask, P(592, 957), P(561, 955), half_w=5.0, curve=0.0, scale=scale)
        draw_leaf(white_mask, P(593, 955), P(572, 942), half_w=4.2, curve=-0.05 if not flip else 0.05, scale=scale)
        draw_leaf(white_mask, P(593, 959), P(572, 970), half_w=4.2, curve=0.05 if not flip else -0.05, scale=scale)
        # Small gold calyx cradling the base of the white petals
        draw_leaf(gold_mask, P(597, 958), P(581, 949), half_w=3.2, scale=scale)
        draw_leaf(gold_mask, P(597, 958), P(581, 967), half_w=3.2, scale=scale)

        # B. Hanging white-tipped teardrop bud by jaw (exact measured center ~ (605, 1039))
        c2 = P(605, 1039)
        cv2.circle(white_mask, (int(round(c2[0] * scale)), int(round(c2[1] * scale))), int(round(16 * scale)), 0, -1)
        cv2.ellipse(gold_mask, (int(round(P(605, 1037)[0] * scale)), int(round(1037 * scale))),
                    (int(round(13 * scale)), int(round(21 * scale))), 0, 0, 360, 0, -1)
        # Hanging stem + gold pointed outer calyx + crisp white teardrop inner bud
        draw_tapered_stroke(gold_mask, [P(609, 1012), P(607, 1025)], 3.2, 2.8, scale=scale)
        draw_leaf(gold_mask, P(607, 1022), P(603, 1055), half_w=9.0, scale=scale)
        draw_leaf(white_mask, P(606, 1027), P(604, 1050), half_w=5.0, scale=scale)
        draw_leaf(gold_mask, P(606, 1027), P(604, 1050), half_w=4.4, scale=scale, value=0)

    _one(False)
    _one(True)


def redraw_paw_twig_buds(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0):
    """Replace noisy 1-2px white flecks on front-paw oval buds with crisp teardrop white bud tips."""
    buds = [
        # (base_pt, tip_pt) on left paw twig (mirrored to right) - exact measured positions
        ((543, 1416), (511, 1408)),  # outer-left horizontal bud
        ((566, 1433), (538, 1448)),  # mid-left drooping bud
        ((595, 1444), (571, 1458)),  # lower-mid drooping bud
        ((586, 1401), (588, 1372)),  # upper-mid upright bud
        ((614, 1425), (616, 1396)),  # upper-right upright bud
    ]

    def _one(flip: bool):
        def P(pt):
            return mirror_pt(pt) if flip else pt

        for b, t in buds:
            bp, tp = P(b), P(t)
            mx, my = 0.5 * (bp[0] + tp[0]), 0.5 * (bp[1] + tp[1])
            # Clear old noisy white specks & bumpy bud outline
            cv2.circle(white_mask, (int(round(mx * scale)), int(round(my * scale))), int(round(16 * scale)), 0, -1)
            cv2.circle(gold_mask, (int(round(mx * scale)), int(round(my * scale))), int(round(12 * scale)), 0, -1)
            # Crisp gold oval bud body
            draw_leaf(gold_mask, bp, tp, half_w=8.8, scale=scale)
            # Crisp white silkscreen teardrop highlight nestled at the tip
            wb = (bp[0] + 0.36 * (tp[0] - bp[0]), bp[1] + 0.36 * (tp[1] - bp[1]))
            wt = (bp[0] + 0.94 * (tp[0] - bp[0]), bp[1] + 0.94 * (tp[1] - bp[1]))
            draw_leaf(white_mask, wb, wt, half_w=4.8, scale=scale)
            # Remove gold underneath white highlight so silkscreen sits cleanly
            draw_leaf(gold_mask, wb, wt, half_w=4.2, scale=scale, value=0)

    _one(False)
    _one(True)


def redraw_lower_belly_sprays(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0):
    """Replace blobby auto-traced gold floral sprays flanking the bottom-center white daisy."""
    # Clear old left & right gold sprays (strictly INSIDE the bottom-center border curve and
    # right of the foot border arc + open gold ring at (620, 1743); widened at top-inner edge
    # to erase leftover sliced bud fragments beside the upright inner buds and the top dot)
    clear_left = np.array([
        [633, 1705], [740, 1705], [740, 1776], [724, 1822],
        [700, 1818], [670, 1810], [646, 1801], [633, 1791], [633, 1765],
    ], dtype=np.float32)

    for flip in (False, True):
        pts = [mirror_pt(p) if flip else p for p in clear_left]
        cv2.fillPoly(gold_mask, [to_px(pts, scale)], 0)

    def _one(flip: bool):
        def P(x, y):
            return mirror_pt((x, y)) if flip else (x, y)

        def draw_mini_tulip_bud(base, tip, hw=7.5):
            """Crisp 3-lobed small gold bud (no mushroom blobs!)."""
            dx, dy = tip[0] - base[0], tip[1] - base[1]
            L = math.hypot(dx, dy)
            ux, uy = dx / L, dy / L
            nx, ny = -uy, ux
            # Center petal + two slight side petals
            draw_leaf(gold_mask, base, tip, half_w=hw * 0.58, scale=scale)
            draw_leaf(gold_mask, base, (tip[0] - ux * 2.5 + nx * hw * 0.65, tip[1] - uy * 2.5 + ny * hw * 0.65),
                      half_w=hw * 0.42, scale=scale)
            draw_leaf(gold_mask, base, (tip[0] - ux * 2.5 - nx * hw * 0.65, tip[1] - uy * 2.5 - ny * hw * 0.65),
                      half_w=hw * 0.42, scale=scale)

        # 1. Main sweeping stem from daisy edge (731, 1796) arching up-left to (690, 1726)
        stem_main = eval_cubic([P(731, 1796), P(716, 1784), P(703, 1760), P(692, 1730)], 32)
        draw_tapered_stroke(gold_mask, stem_main, 3.8, 2.2, scale=scale)
        # Top bud flowing cleanly outward/upward along main stem
        draw_mini_tulip_bud(P(694, 1735), P(686, 1713), hw=7.6)

        # Small upper-right inner bud standing cleanly upright near center
        draw_tapered_stroke(gold_mask, eval_quad([P(723, 1789), P(725, 1773), P(725, 1758)], 14), 2.8, 2.0, scale=scale)
        draw_mini_tulip_bud(P(725, 1762), P(725, 1742), hw=7.0)

        # 2. Upper-left arching branch from (704, 1766) to (640, 1742) with crisp separated leaves
        br_top = eval_cubic([P(704, 1766), P(684, 1752), P(662, 1744), P(640, 1740)], 24)
        draw_tapered_stroke(gold_mask, br_top, 3.2, 2.0, scale=scale)
        draw_leaf(gold_mask, P(686, 1754), P(674, 1730), half_w=4.2, scale=scale)
        draw_leaf(gold_mask, P(664, 1746), P(649, 1727), half_w=3.8, scale=scale)

        # Mid-left branch with tulip bud at tip and a single clean outward leaf
        br_mid = eval_cubic([P(708, 1773), P(684, 1768), P(662, 1762), P(648, 1757)], 20)
        draw_tapered_stroke(gold_mask, br_mid, 3.0, 2.0, scale=scale)
        draw_mini_tulip_bud(P(656, 1760), P(636, 1754), hw=7.6)
        draw_leaf(gold_mask, P(684, 1768), P(664, 1756), half_w=3.6, scale=scale)

        # 3. Lower-left arching branch from (718, 1785) out to (646, 1786)
        br_low = eval_cubic([P(718, 1785), P(692, 1779), P(668, 1780), P(648, 1786)], 24)
        draw_tapered_stroke(gold_mask, br_low, 3.2, 2.0, scale=scale)
        draw_mini_tulip_bud(P(656, 1783), P(636, 1791), hw=7.6)

        # Hanging small 5-petal blossom from lower branch at (668, 1802)
        draw_tapered_stroke(gold_mask, eval_quad([P(684, 1781), P(675, 1788), P(670, 1796)], 12), 2.4, 1.8, scale=scale)
        draw_rosette(gold_mask, P(668, 1802), n_petals=5, r_in=2.8, r_out=9.5, petal_w=3.2,
                     center_r=3.2, center_hole_r=1.5, scale=scale)

        # Bottom horizontal leaves hugging above the scalloped border
        draw_leaf(gold_mask, P(724, 1796), P(695, 1794), half_w=4.6, scale=scale)
        draw_leaf(gold_mask, P(728, 1805), P(698, 1811), half_w=4.6, scale=scale)

    _one(False)
    _one(True)

    # Re-stamp bottom-center white daisy cleanly so zero stray gold/white touches it
    dc = (749.5, 1801.0)
    c_px = (int(round(dc[0] * scale)), int(round(dc[1] * scale)))
    cv2.circle(white_mask, c_px, int(round(27.0 * scale)), 0, -1)
    cv2.circle(gold_mask, c_px, int(round(25.0 * scale)), 0, -1)
    draw_rosette(white_mask, dc, n_petals=8, r_in=7.0, r_out=22.5, petal_w=5.8, scale=scale, value=255)
    draw_dot(gold_mask, dc, 6.2, scale=scale, value=255)


def redraw_ankle_white_twigs(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0):
    """Clear all broken remnants in the ankle pocket and draw a harmonic white-stemmed sprig + crisp gold rings."""
    # Surgical clear polygon strictly between hip egg rim, outer white lace, foot top bar, and lower rosette
    clear_left = np.array([
        [423, 1702], [452, 1706], [488, 1704], [520, 1684], [543, 1662],
        [578, 1696], [568, 1744], [536, 1752], [462, 1750], [451, 1734]
    ], dtype=np.float32)

    for flip in (False, True):
        pts = [mirror_pt(p) if flip else p for p in clear_left]
        cv2.fillPoly(gold_mask, [to_px(pts, scale)], 0)
        cv2.fillPoly(white_mask, [to_px(pts, scale)], 0)
        for fleck, r in [((434.0, 1700.0), 7.5), ((540.0, 1664.0), 8.5)]:
            fp = mirror_pt(fleck) if flip else fleck
            cv2.circle(gold_mask, (int(round(fp[0] * scale)), int(round(fp[1] * scale))), int(round(r * scale)), 0, -1)

    def _one(flip: bool):
        def P(x, y):
            return mirror_pt((x, y)) if flip else (x, y)

        # 1. Three crisp, graduated open gold rings nestled cleanly along the hip egg curve
        draw_open_ring(gold_mask, P(438.0, 1712.0), r_out=4.6, r_in=1.8, scale=scale, clear_r=5.2)
        draw_open_ring(gold_mask, P(456.0, 1718.0), r_out=5.4, r_in=2.2, scale=scale, clear_r=6.0)
        draw_open_ring(gold_mask, P(536.0, 1679.0), r_out=5.8, r_in=2.4, scale=scale, clear_r=6.5)

        # 2. Single continuous, gracefully curving white silkscreen main stem (zero detached dashes!)
        stem = eval_cubic([P(566, 1706), P(538, 1722), P(506, 1732), P(474, 1735)], 32)
        draw_tapered_stroke(white_mask, stem, 2.2, 3.0, scale=scale)

        # 3. Balanced alternating crisp white petioles + plump gold oval leaves cleanly anchored
        petioles_and_leaves = [
            (P(545, 1718), P(535, 1708), P(523, 1699)),  # upper-right leaf
            (P(520, 1728), P(510, 1719), P(498, 1712)),  # upper-mid leaf
            (P(494, 1733), P(485, 1726), P(475, 1721)),  # upper-left leaf
            (P(536, 1722), P(530, 1734), P(524, 1745)),  # lower-right leaf
            (P(511, 1731), P(504, 1741), P(497, 1749)),  # lower-mid leaf
        ]
        for s_pt, p_end, l_tip in petioles_and_leaves:
            draw_tapered_stroke(white_mask, [s_pt, p_end], 2.4, 2.0, scale=scale)
            draw_leaf(gold_mask, p_end, l_tip, half_w=5.0, scale=scale)
        # Terminal gold leaf cleanly continuing stem axis, well clear of the foot bar
        draw_leaf(gold_mask, P(476, 1735), P(459, 1734), half_w=4.8, scale=scale)

    _one(False)
    _one(True)


def apply_ornaments_polish(gold_mask: np.ndarray, white_mask: np.ndarray, scale: float = 2.0) -> None:
    """Run all ornament & botanical polish passes on gold_mask and white_mask."""
    fix_hanging_ring_and_specks(gold_mask, white_mask, scale=scale)
    fix_pupils_and_open_rings(gold_mask, white_mask, scale=scale)
    redraw_center_egg_flora_and_bands(gold_mask, white_mask, scale=scale)
    redraw_hip_eggs(gold_mask, white_mask, scale=scale)
    redraw_side_eggs(gold_mask, white_mask, scale=scale)
    redraw_ear_eggs(gold_mask, white_mask, scale=scale)
    redraw_cheek_buds_and_berries(gold_mask, white_mask, scale=scale)
    redraw_paw_twig_buds(gold_mask, white_mask, scale=scale)
    redraw_lower_belly_sprays(gold_mask, white_mask, scale=scale)
    redraw_ankle_white_twigs(gold_mask, white_mask, scale=scale)

#!/usr/bin/env python3
"""True parametric ovoid egg redrawer for all 5 patterned Easter eggs + smooth nest eggs
on bunny-side-purple-gold.

Rebuilds every egg with a silky-smooth ovoid rim and razor-crisp, balanced interior bands
(shamrocks, 4-petal flowers, openwork 6-petal daisies, hollow scallop eyelets, double waves,
zigzags, and evenly spaced dot rows) — matching each egg's original position, size, tilt,
and motif faithfully.
"""

import math
import cv2
import numpy as np


def _to_px(pts, scale: float = 2.0) -> np.ndarray:
    return np.array([[int(round(x * scale)), int(round(y * scale))] for x, y in pts], dtype=np.int32)


def _egg_frame(cx: float, cy: float, tilt_deg: float, bend: float = 0.0):
    rad = math.radians(tilt_deg)
    ca, sa = math.cos(rad), math.sin(rad)

    def pt(u: float, v: float) -> tuple[float, float]:
        vb = v + bend * (u * u)
        return (cx + u * ca - vb * sa, cy + u * sa + vb * ca)

    return pt


def _egg_outline_pts(cx: float, cy: float, rx: float, ry: float, tilt_deg: float, taper: float = 0.13, n: int = 160):
    rad = math.radians(tilt_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    pts = []
    for i in range(n):
        th = (2.0 * math.pi * i) / n
        st = math.sin(th)
        ct = math.cos(th)
        # Narrower at crown (st < 0), fuller at base (st > 0)
        u = rx * ct * (1.0 + taper * st)
        v = ry * st
        pts.append((cx + u * ca - v * sa, cy + u * sa + v * ca))
    return pts


def _make_egg_interior_mask(shape, cx, cy, rx, ry, tilt_deg, taper=0.13, scale=2.0, inset=2.2):
    mask = np.zeros(shape, dtype=np.uint8)
    pts = _egg_outline_pts(cx, cy, rx - inset, ry - inset, tilt_deg, taper=taper)
    cv2.fillPoly(mask, [_to_px(pts, scale)], 255, lineType=cv2.LINE_AA)
    return mask


def _draw_ovoid_base(gold_mask: np.ndarray, cx, cy, rx, ry, tilt_deg, taper=0.13, rim_w=5.2, scale=2.0, clear_pad=8.5):
    """Clear old auto-traced egg and stamp a razor-smooth hollow ovoid rim; return interior clip mask."""
    clear_pts = _egg_outline_pts(cx, cy, rx + clear_pad, ry + clear_pad, tilt_deg, taper=taper)
    cv2.fillPoly(gold_mask, [_to_px(clear_pts, scale)], 0)

    outer_pts = _egg_outline_pts(cx, cy, rx, ry, tilt_deg, taper=taper)
    inner_pts = _egg_outline_pts(cx, cy, rx - rim_w, ry - rim_w, tilt_deg, taper=taper)
    cv2.fillPoly(gold_mask, [_to_px(outer_pts, scale)], 255, lineType=cv2.LINE_AA)
    cv2.fillPoly(gold_mask, [_to_px(inner_pts, scale)], 0, lineType=cv2.LINE_AA)

    return _make_egg_interior_mask(gold_mask.shape, cx, cy, rx, ry, tilt_deg, taper=taper, scale=scale, inset=rim_w - 1.2)


def _draw_clipped_polyline(gold_mask, clip, pts, thickness: float, scale: float = 2.0, value: int = 255):
    tmp = np.zeros_like(gold_mask)
    px = _to_px(pts, scale)
    cv2.polylines(tmp, [px], False, 255, max(1, int(round(thickness * scale))), lineType=cv2.LINE_AA)
    gold_mask[(tmp > 0) & (clip > 0)] = value


def _draw_clipped_dot(gold_mask, clip, pt, radius: float, scale: float = 2.0, value: int = 255):
    tmp = np.zeros_like(gold_mask)
    cv2.circle(tmp, (int(round(pt[0] * scale)), int(round(pt[1] * scale))),
               max(1, int(round(radius * scale))), 255, -1, lineType=cv2.LINE_AA)
    gold_mask[(tmp > 0) & (clip > 0)] = value


def _draw_open_ring(gold_mask, clip, pt, r_out: float, r_in: float, scale: float = 2.0):
    _draw_clipped_dot(gold_mask, clip, pt, r_out, scale=scale, value=255)
    _draw_clipped_dot(gold_mask, clip, pt, r_in, scale=scale, value=0)


def _draw_wave(gold_mask, clip, F, v0: float, amp: float, cycles: float, u_span: float, thick: float, scale: float = 2.0):
    us = np.linspace(-u_span, u_span, 120)
    pts = [F(u, v0 + amp * math.sin(cycles * math.pi * (u / u_span))) for u in us]
    _draw_clipped_polyline(gold_mask, clip, pts, thick, scale=scale, value=255)


def _draw_zigzag(gold_mask, clip, F, v0: float, amp: float, n_peaks: int, u_span: float, thick: float, scale: float = 2.0):
    pts = []
    steps = n_peaks * 2
    for i in range(steps + 1):
        t = i / steps
        u = -u_span + 2.0 * u_span * t
        v = v0 + (amp if i % 2 == 0 else -amp)
        pts.append(F(u, v))
    _draw_clipped_polyline(gold_mask, clip, pts, thick, scale=scale, value=255)


def _draw_shamrock(gold_mask, clip, F, u0: float, v0: float, size: float, scale: float = 2.0):
    """Sculpted 3-leaf clover with delicate downward stem."""
    tmp = np.zeros_like(gold_mask)
    r = size * 0.42
    for ang_deg in (-90, 22, 158):
        rad = math.radians(ang_deg)
        p = F(u0 + math.cos(rad) * (size * 0.56), v0 + math.sin(rad) * (size * 0.56))
        cv2.circle(tmp, (int(round(p[0] * scale)), int(round(p[1] * scale))),
                   max(1, int(round(r * scale))), 255, -1, lineType=cv2.LINE_AA)
    # Center fill & stem
    pc = F(u0, v0)
    cv2.circle(tmp, (int(round(pc[0] * scale)), int(round(pc[1] * scale))),
               max(1, int(round(size * 0.25 * scale))), 255, -1, lineType=cv2.LINE_AA)
    stem_pts = [F(u0, v0 + size * 0.15), F(u0 - size * 0.10, v0 + size * 1.15)]
    cv2.polylines(tmp, [_to_px(stem_pts, scale)], False, 255,
                  max(1, int(round(size * 0.18 * scale))), lineType=cv2.LINE_AA)
    gold_mask[(tmp > 0) & (clip > 0)] = 255


def _draw_4petal_flower(gold_mask, clip, F, u0: float, v0: float, size: float, scale: float = 2.0):
    """Plump symmetrical 4-petal flower with crisp dark separation between petals."""
    tmp = np.zeros_like(gold_mask)
    for k in range(4):
        ang = math.radians(45 + 90 * k)
        p = F(u0 + math.cos(ang) * size * 0.56, v0 + math.sin(ang) * size * 0.56)
        cv2.circle(tmp, (int(round(p[0] * scale)), int(round(p[1] * scale))),
                   max(1, int(round(size * 0.30 * scale))), 255, -1, lineType=cv2.LINE_AA)
    # Tiny crisp hollow center dot
    pc = F(u0, v0)
    cv2.circle(tmp, (int(round(pc[0] * scale)), int(round(pc[1] * scale))),
               max(1, int(round(size * 0.14 * scale))), 0, -1, lineType=cv2.LINE_AA)
    gold_mask[(tmp > 0) & (clip > 0)] = 255


def _draw_openwork_daisy(gold_mask, clip, F, u0: float, v0: float, r_out: float, n_petals: int = 6, scale: float = 2.0):
    """Delicate openwork gold-outlined daisy with crisp purple petal interiors & hollow center."""
    tmp_add = np.zeros_like(gold_mask)
    tmp_cut = np.zeros_like(gold_mask)
    ang_base = math.radians(15)
    for k in range(n_petals):
        ang = ang_base + (2.0 * math.pi * k) / n_petals
        ca, sa = math.cos(ang), math.sin(ang)
        ux, uy = ca, sa
        nx, ny = -sa, ca
        # Outer petal oval
        cx_p = u0 + ux * r_out * 0.58
        cy_p = v0 + uy * r_out * 0.58
        p_out = F(cx_p, cy_p)
        ang_img = math.degrees(math.atan2(
            F(u0 + ux * 10, v0 + uy * 10)[1] - F(u0, v0)[1],
            F(u0 + ux * 10, v0 + uy * 10)[0] - F(u0, v0)[0],
        ))
        cv2.ellipse(tmp_add, (int(round(p_out[0] * scale)), int(round(p_out[1] * scale))),
                    (max(2, int(round(r_out * 0.48 * scale))), max(2, int(round(r_out * 0.28 * scale)))),
                    ang_img, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        cv2.ellipse(tmp_cut, (int(round(p_out[0] * scale)), int(round(p_out[1] * scale))),
                    (max(1, int(round(r_out * 0.28 * scale))), max(1, int(round(r_out * 0.13 * scale)))),
                    ang_img, 0, 360, 255, -1, lineType=cv2.LINE_AA)

    pc = F(u0, v0)
    cv2.circle(tmp_add, (int(round(pc[0] * scale)), int(round(pc[1] * scale))),
               max(1, int(round(r_out * 0.24 * scale))), 255, -1, lineType=cv2.LINE_AA)
    cv2.circle(tmp_cut, (int(round(pc[0] * scale)), int(round(pc[1] * scale))),
               max(1, int(round(r_out * 0.11 * scale))), 255, -1, lineType=cv2.LINE_AA)

    gold_mask[(tmp_add > 0) & (clip > 0)] = 255
    gold_mask[(tmp_cut > 0) & (clip > 0)] = 0


def _draw_dot_floret(gold_mask, clip, F, u0: float, v0: float, spread: float, r_dot: float, scale: float = 2.0):
    """4-dot diamond floret with airy center."""
    for du, dv in ((0, -spread), (spread, 0), (0, spread), (-spread, 0)):
        _draw_clipped_dot(gold_mask, clip, F(u0 + du, v0 + dv), r_dot, scale=scale, value=255)


def _draw_scallop_band(gold_mask, clip, F, v_top: float, v_bot: float, n_arches: int, u_span: float, rail_w: float = 3.2, scale: float = 2.0):
    """Solid curved band with crisp hollow semi-circular purple eyelets along the inner curve."""
    us = np.linspace(-u_span, u_span, 80)
    pts_t = [F(u, v_top) for u in us]
    pts_b = [F(u, v_bot) for u in us]
    tmp = np.zeros_like(gold_mask)
    cv2.polylines(tmp, [_to_px(pts_t, scale)], False, 255, max(1, int(round(rail_w * scale))), lineType=cv2.LINE_AA)
    cv2.polylines(tmp, [_to_px(pts_b, scale)], False, 255, max(1, int(round(rail_w * scale))), lineType=cv2.LINE_AA)

    # Scalloped bridge arcs between top and bottom rails
    step = (2.0 * u_span) / n_arches
    mid_v = 0.5 * (v_top + v_bot)
    rx_arch = step * 0.44
    ry_arch = abs(v_bot - v_top) * 0.44
    for i in range(n_arches):
        uc = -u_span + step * (i + 0.5)
        arc_pts = [
            F(uc + rx_arch * math.cos(th), v_bot - 1.2 - ry_arch * math.sin(th) * 1.45)
            for th in np.linspace(0.0, math.pi, 20)
        ]
        cv2.polylines(tmp, [_to_px(arc_pts, scale)], False, 255,
                      max(1, int(round(2.8 * scale))), lineType=cv2.LINE_AA)
        # Tiny eyelet dot nestled inside each arch
        _draw_clipped_dot(gold_mask, clip, F(uc, mid_v + 1.0), 1.9, scale=scale, value=0)

    gold_mask[(tmp > 0) & (clip > 0)] = 255


def _draw_dot_row(gold_mask, clip, F, v0: float, n_dots: int, u_span: float, r_dot: float, scale: float = 2.0):
    if n_dots <= 1:
        _draw_clipped_dot(gold_mask, clip, F(0, v0), r_dot, scale=scale)
        return
    for i in range(n_dots):
        u = -u_span + (2.0 * u_span * i) / (n_dots - 1)
        _draw_clipped_dot(gold_mask, clip, F(u, v0), r_dot, scale=scale)


# ---------------------------------------------------------------------------
# The 5 Patterned Eggs of bunny-side-purple-gold
# ---------------------------------------------------------------------------
def draw_chest_egg(gold_mask: np.ndarray, scale: float = 2.0):
    """Chest egg: shamrocks, 4-dot diamond florets, double waves, and dot rows."""
    cx, cy, rx, ry, tilt = 618.0, 1433.5, 60.5, 84.5, 3.5
    clip = _draw_ovoid_base(gold_mask, cx, cy, rx, ry, tilt, taper=0.14, rim_w=5.2, scale=scale)
    F = _egg_frame(cx, cy, tilt, bend=0.0018)

    # Crown dotted row
    _draw_clipped_polyline(gold_mask, clip, [F(u, -53) for u in np.linspace(-58, 58, 40)], 3.2, scale=scale)
    _draw_dot_row(gold_mask, clip, F, -62.5, 5, 25.0, 2.8, scale=scale)

    # Upper 4-dot diamond floret row
    for u in (-38, -13, 13, 38):
        _draw_dot_floret(gold_mask, clip, F, u, -37.5, spread=5.0, r_dot=2.3, scale=scale)

    # Upper smooth wave band
    _draw_wave(gold_mask, clip, F, -23.5, 3.2, 3.0, 56, 3.0, scale=scale)
    _draw_wave(gold_mask, clip, F, -15.5, 3.2, 3.0, 56, 3.0, scale=scale)

    # Center 3 sculpted shamrocks
    for u in (-34, 0, 34):
        _draw_shamrock(gold_mask, clip, F, u, 2.5, size=14.5, scale=scale)

    # Lower smooth wave band
    _draw_wave(gold_mask, clip, F, 24.5, 3.2, 3.0, 58, 3.0, scale=scale)
    _draw_wave(gold_mask, clip, F, 32.5, 3.2, 3.0, 58, 3.0, scale=scale)

    # Lower 4-dot diamond floret row
    for u in (-38, -13, 13, 38):
        _draw_dot_floret(gold_mask, clip, F, u, 47.0, spread=5.0, r_dot=2.3, scale=scale)

    # Base dotted row
    _draw_clipped_polyline(gold_mask, clip, [F(u, 61) for u in np.linspace(-52, 52, 40)], 3.2, scale=scale)
    _draw_dot_row(gold_mask, clip, F, 70.5, 6, 30.0, 2.8, scale=scale)


def draw_back_left_egg(gold_mask: np.ndarray, scale: float = 2.0):
    """Upper-left back egg: 4-petal flowers, open mini rings, double waves, dot arcs."""
    cx, cy, rx, ry, tilt = 879.5, 1125.0, 63.5, 86.0, -15.0
    clip = _draw_ovoid_base(gold_mask, cx, cy, rx, ry, tilt, taper=0.14, rim_w=5.2, scale=scale)
    F = _egg_frame(cx, cy, tilt, bend=0.0020)

    # Crown dots
    _draw_dot_row(gold_mask, clip, F, -67.0, 7, 30.0, 2.8, scale=scale)

    # Upper double wave band
    _draw_wave(gold_mask, clip, F, -53.0, 3.8, 3.0, 54, 3.0, scale=scale)
    _draw_wave(gold_mask, clip, F, -41.0, 4.2, 3.0, 58, 3.2, scale=scale)
    _draw_wave(gold_mask, clip, F, -29.0, 3.8, 3.0, 60, 3.0, scale=scale)

    # Center 3 sculpted 4-petal flowers + 2 hollow mini rings
    for u in (-38, 0, 38):
        _draw_4petal_flower(gold_mask, clip, F, u, -1.0, size=18.5, scale=scale)
    for u in (-19, 19):
        _draw_open_ring(gold_mask, clip, F(u, -1.0), r_out=4.6, r_in=2.0, scale=scale)

    # Lower double wave band
    _draw_wave(gold_mask, clip, F, 27.0, 3.8, 3.0, 62, 3.0, scale=scale)
    _draw_wave(gold_mask, clip, F, 39.0, 4.2, 3.0, 60, 3.2, scale=scale)
    _draw_wave(gold_mask, clip, F, 51.0, 3.8, 3.0, 54, 3.0, scale=scale)

    # Base dots
    _draw_dot_row(gold_mask, clip, F, 65.5, 7, 32.0, 2.8, scale=scale)


def draw_back_right_egg(gold_mask: np.ndarray, scale: float = 2.0):
    """Upper-right back egg: 4-petal flowers, eyelet chevron band, dot row, zigzag."""
    cx, cy, rx, ry, tilt = 1027.0, 1192.0, 65.5, 86.8, 27.4
    clip = _draw_ovoid_base(gold_mask, cx, cy, rx, ry, tilt, taper=0.14, rim_w=5.2, scale=scale)
    F = _egg_frame(cx, cy, tilt, bend=0.0020)

    # Crown dot arc + rail
    _draw_dot_row(gold_mask, clip, F, -65.0, 5, 22.0, 2.8, scale=scale)
    _draw_scallop_band(gold_mask, clip, F, -56.0, -45.0, 5, 42.0, rail_w=2.8, scale=scale)

    # Upper 3 sculpted 4-petal flowers + 2 hollow mini rings
    for u in (-38, 0, 38):
        _draw_4petal_flower(gold_mask, clip, F, u, -22.0, size=16.5, scale=scale)
    for u in (-19, 19):
        _draw_open_ring(gold_mask, clip, F(u, -22.0), r_out=4.4, r_in=1.9, scale=scale)

    # Middle eyelet-chevron band
    _draw_clipped_polyline(gold_mask, clip, [F(u, 0.5) for u in np.linspace(-62, 62, 40)], 3.0, scale=scale)
    _draw_zigzag(gold_mask, clip, F, 12.0, 8.0, 6, 58.0, 3.0, scale=scale)
    for i in range(6):
        u = -48.3 + i * 19.3
        _draw_open_ring(gold_mask, clip, F(u, 11.5), r_out=3.6, r_in=1.5, scale=scale)
    _draw_clipped_polyline(gold_mask, clip, [F(u, 23.5) for u in np.linspace(-62, 62, 40)], 3.0, scale=scale)

    # Lower dot row
    _draw_dot_row(gold_mask, clip, F, 37.5, 7, 42.0, 3.0, scale=scale)

    # Base crisp zigzag band
    _draw_clipped_polyline(gold_mask, clip, [F(u, 48.0) for u in np.linspace(-58, 58, 40)], 2.8, scale=scale)
    _draw_zigzag(gold_mask, clip, F, 58.0, 6.2, 7, 48.0, 3.0, scale=scale)


def draw_hip_left_egg(gold_mask: np.ndarray, scale: float = 2.0):
    """Lower-left hip egg: crown wave, hollow scallop eyelet bands, 3 shamrocks, base dots."""
    cx, cy, rx, ry, tilt = 856.0, 1572.0, 63.0, 83.5, -24.0
    clip = _draw_ovoid_base(gold_mask, cx, cy, rx, ry, tilt, taper=0.14, rim_w=5.2, scale=scale)
    F = _egg_frame(cx, cy, tilt, bend=0.0020)

    # Crown delicate wave
    _draw_wave(gold_mask, clip, F, -62.5, 4.0, 3.5, 36, 3.0, scale=scale)

    # Upper hollow scallop eyelet band
    _draw_scallop_band(gold_mask, clip, F, -51.0, -33.0, 5, 52.0, rail_w=3.2, scale=scale)

    # Center 3 sculpted shamrocks
    for u in (-34, 0, 34):
        _draw_shamrock(gold_mask, clip, F, u, -1.0, size=15.0, scale=scale)

    # Lower hollow scallop eyelet band
    _draw_scallop_band(gold_mask, clip, F, 24.0, 42.0, 5, 56.0, rail_w=3.2, scale=scale)

    # Base dots
    _draw_dot_row(gold_mask, clip, F, 59.5, 6, 34.0, 3.0, scale=scale)


def draw_hip_right_egg(gold_mask: np.ndarray, scale: float = 2.0):
    """Lower-right hip egg: openwork scallop lace, dot rows, waves, 3 openwork 6-petal daisies."""
    cx, cy, rx, ry, tilt = 1086.0, 1624.5, 65.5, 88.0, 23.9
    clip = _draw_ovoid_base(gold_mask, cx, cy, rx, ry, tilt, taper=0.14, rim_w=5.2, scale=scale)
    F = _egg_frame(cx, cy, tilt, bend=0.0020)

    # Crown openwork scallop lace band
    _draw_scallop_band(gold_mask, clip, F, -67.0, -52.0, 5, 42.0, rail_w=2.8, scale=scale)

    # Upper dot row
    _draw_dot_row(gold_mask, clip, F, -41.5, 6, 38.0, 3.0, scale=scale)

    # Upper double wave band
    _draw_wave(gold_mask, clip, F, -31.0, 3.4, 3.0, 58, 2.9, scale=scale)
    _draw_wave(gold_mask, clip, F, -22.5, 3.4, 3.0, 60, 2.9, scale=scale)

    # Center 3 openwork 6-petal daisies (hollow purple petal interiors + hollow center!)
    for u in (-38, 0, 38):
        _draw_openwork_daisy(gold_mask, clip, F, u, 3.0, r_out=15.0, n_petals=6, scale=scale)

    # Lower double wave band
    _draw_wave(gold_mask, clip, F, 28.0, 3.4, 3.0, 60, 2.9, scale=scale)
    _draw_wave(gold_mask, clip, F, 36.5, 3.4, 3.0, 58, 2.9, scale=scale)

    # Lower dot row
    _draw_dot_row(gold_mask, clip, F, 49.0, 6, 40.0, 3.0, scale=scale)

    # Base crisp zigzag lattice band
    _draw_clipped_polyline(gold_mask, clip, [F(u, 59.5) for u in np.linspace(-52, 52, 40)], 2.8, scale=scale)
    _draw_zigzag(gold_mask, clip, F, 67.5, 5.5, 7, 44.0, 2.8, scale=scale)


def smooth_nest_eggs(gold_mask: np.ndarray, scale: float = 2.0):
    """Rebuild the 4 plump golden eggs nestled inside the twig nest with silky ovoid edges
    and crisp thin purple separation outlines, leaving the woven twigs untouched."""
    # Exact OpenCV-measured centroids inside the twig nest pocket (back-to-front order)
    nest_eggs = [
        (979.7, 1396.3, 23.5, 29.0,   4.0),  # center-top egg
        (932.4, 1416.3, 23.5, 28.5, -20.0),  # left egg
        (1021.3, 1420.1, 23.5, 28.5, 24.0),  # right egg
        (973.1, 1436.6, 28.0, 22.0,  -3.0),  # front-center egg
    ]
    # Clear old auto-traced egg rims strictly inside the egg cluster cavity
    for cx, cy, rx, ry, tilt in nest_eggs:
        pts_clr = _egg_outline_pts(cx, cy, rx + 4.0, ry + 4.0, tilt, taper=0.12, n=96)
        cv2.fillPoly(gold_mask, [_to_px(pts_clr, scale)], 0, lineType=cv2.LINE_AA)
    sep_px = 2.4
    for cx, cy, rx, ry, tilt in nest_eggs:
        # Crisp thin purple separation outline between overlapping eggs
        pts_gap = _egg_outline_pts(cx, cy, rx + sep_px, ry + sep_px, tilt, taper=0.12, n=96)
        pts_egg = _egg_outline_pts(cx, cy, rx, ry, tilt, taper=0.12, n=96)
        cv2.fillPoly(gold_mask, [_to_px(pts_gap, scale)], 0, lineType=cv2.LINE_AA)
        cv2.fillPoly(gold_mask, [_to_px(pts_egg, scale)], 255, lineType=cv2.LINE_AA)


def apply_eggs_polish_purple(gold_mask: np.ndarray, scale: float = 2.0) -> None:
    """Rebuild all 5 patterned eggs + 4 smooth nest eggs on bunny-side-purple-gold."""
    draw_chest_egg(gold_mask, scale=scale)
    draw_back_left_egg(gold_mask, scale=scale)
    draw_back_right_egg(gold_mask, scale=scale)
    draw_hip_left_egg(gold_mask, scale=scale)
    draw_hip_right_egg(gold_mask, scale=scale)
    smooth_nest_eggs(gold_mask, scale=scale)

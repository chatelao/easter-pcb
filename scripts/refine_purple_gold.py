#!/usr/bin/env python3
"""High-precision, crisp multilayer SVG vectorization for bunny-side-purple-gold.

Improvements adapted from the black-bunny refinement pipeline:
  1. Clean 1x silhouette extraction tightly rejecting light-gray studio drop shadow,
     plus exact circular hanging hole cutout concentric with the gold pad.
  2. 2x cubic upscale + edge-preserving bilateral denoise for silky-smooth Bezier curves.
  3. Warm-chroma gold separation so bright gold highlights stay copper-gold and glossy
     purple relief speculars never leak into silkscreen-white as stray scratches.
  4. Dedicated buried copper-under-mask relief layer for authentic 3D reflections under
     translucent purple soldermask in KiCad 8 ray tracing.
"""

import os
import re
import subprocess
import tempfile

import cv2
import numpy as np


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask)
    out[labels == largest] = 255
    return out


def potrace_mask(mask: np.ndarray, turdsize: int = 8, alphamax: float = 1.0, opttolerance: float = 0.15):
    if np.count_nonzero(mask) == 0:
        return "", []
    inv = np.where(mask > 127, 0, 255).astype(np.uint8)
    with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f_in, \
         tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f_out:
        in_path, out_path = f_in.name, f_out.name
    try:
        cv2.imwrite(in_path, inv)
        subprocess.run(
            [
                "potrace", in_path, "--svg", "--output", out_path,
                "--turdsize", str(turdsize),
                "--alphamax", str(alphamax),
                "--opttolerance", str(opttolerance),
                "--flat",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        svg_text = open(out_path, "r", encoding="utf-8").read()
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.remove(p)

    m_tf = re.search(r'<g\s+transform="([^"]+)"', svg_text)
    tf = m_tf.group(1) if m_tf else ""
    paths = re.findall(r'<path\s+d="([^"]+)"', svg_text)
    return tf, paths


def scale_transform_half(tf: str) -> str:
    m_t = re.search(r"translate\(\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*\)", tf)
    m_s = re.search(r"scale\(\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*\)", tf)
    if not m_t or not m_s:
        return tf
    tx, ty = float(m_t.group(1)) / 2.0, float(m_t.group(2)) / 2.0
    sx, sy = float(m_s.group(1)) / 2.0, float(m_s.group(2)) / 2.0
    return f"translate({tx:.6f},{ty:.6f}) scale({sx:.6f},{sy:.6f})"


def write_multilayer_svg(out_path: str, w: int, h: int, layers: list[dict], edge_tf: str, edge_paths: list[str], edge_color: str = "#ffdd55") -> None:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg"',
        '     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"',
        '     xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd"',
        f'     width="{w}px" height="{h}px" viewBox="0 0 {w} {h}"',
        '     version="1.1">',
        f'  <title>{os.path.splitext(os.path.basename(out_path))[0]}</title>',
    ]
    for lay in layers:
        if not lay["paths"]:
            continue
        lines.append(f'  <g id="{lay["id"]}" inkscape:groupmode="layer" inkscape:label="{lay["label"]}">')
        lines.append(f'    <g transform="{lay["transform"]}" fill="{lay["fill"]}" stroke="none">')
        for d in lay["paths"]:
            lines.append(f'      <path d="{d}"/>')
        lines.append("    </g>")
        lines.append("  </g>")
    if edge_paths:
        lines.append('  <g id="layer-edge-cuts" inkscape:groupmode="layer" inkscape:label="Edge.Cuts">')
        lines.append(f'    <g transform="{edge_tf}" fill="none" stroke="{edge_color}" stroke-width="30" stroke-linejoin="round">')
        for d in edge_paths:
            lines.append(f'      <path d="{d}"/>')
        lines.append("    </g>")
        lines.append("  </g>")
    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    name = "bunny-side-purple-gold"
    bgr = cv2.imread(f"Images/{name}.jpg")
    rgb1 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h1, w1, _ = rgb1.shape

    # 1. Clean 1x silhouette extraction against light-gray background
    hsv1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2HSV)
    lab1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2LAB).astype(np.float32)
    L1, a1, b1_lab = lab1[:, :, 0], lab1[:, :, 1], lab1[:, :, 2]
    sat1 = hsv1[:, :, 1]
    r1, bl1 = rgb1[:, :, 0].astype(np.int16), rgb1[:, :, 2].astype(np.int16)

    # PCB body is saturated purple (sat > 38), dark (L < 145), or warm gold bevel (b* > 136)
    raw_fg = ((sat1 > 38) | (L1 < 142) | (b1_lab > 137) | ((r1 - bl1) > 22)).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg1 = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, k3)
    fg1 = keep_largest_component(fg1)
    fg1 = cv2.morphologyEx(fg1, cv2.MORPH_CLOSE, k5)

    # Fill all interior holes (hanging hole punched explicitly below for razor precision)
    inv1 = cv2.bitwise_not(fg1)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(inv1, connectivity=8)
    clean_fg1 = np.full((h1, w1), 255, dtype=np.uint8)
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if x == 0 or y == 0 or x + bw == w1 or y + bh == h1:
            clean_fg1[labels == i] = 0

    hole_cx, hole_cy, hole_r, pad_r = 740.2, 248.9, 19.5, 38.5

    # Constant-margin outline: the photo shows the board's side thickness + contact shadow along
    # the bottom/left edges (~30 px), which the colour threshold swallows as an extra purple band.
    # Rebuild the outline as a uniform offset of the gold dotted border (11 px = clean top/right margin).
    inner1 = cv2.erode(clean_fg1, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    border_gold = ((L1 >= 80) & (b1_lab >= 140) & (inner1 > 0)).astype(np.uint8) * 255
    border_gold = cv2.morphologyEx(border_gold, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4)))
    border_gold = remove_small_components(border_gold, 60)
    art_hull = cv2.morphologyEx(border_gold, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    hull_cs, _ = cv2.findContours(art_hull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    art_fill = np.zeros_like(art_hull)
    cv2.drawContours(art_fill, [max(hull_cs, key=cv2.contourArea)], -1, 255, -1)
    art_fill = cv2.morphologyEx(art_fill, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    margin = 13
    offset = cv2.dilate(art_fill, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)))
    tab = np.zeros_like(offset)
    cv2.circle(tab, (int(round(hole_cx)), int(round(hole_cy))), int(round(pad_r + 12)), 255, -1)
    offset = cv2.bitwise_or(offset, tab)
    offset = cv2.morphologyEx(offset, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    # Fill ALL internal holes in offset (prevents the triangular belly hole between front paw & hind leg!)
    off_cs, _ = cv2.findContours(offset, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    offset_filled = np.zeros_like(offset)
    cv2.drawContours(offset_filled, [max(off_cs, key=cv2.contourArea)], -1, 255, -1)
    clean_fg1 = cv2.bitwise_and(clean_fg1, offset_filled)
    clean_fg1 = cv2.morphologyEx(clean_fg1, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    clean_fg1 = keep_largest_component(clean_fg1)

    # Smooth Gaussian contour at 2x + exact circular hanging hole cutout concentric with gold pad
    fg2 = cv2.resize(clean_fg1, (w1 * 2, h1 * 2), interpolation=cv2.INTER_CUBIC)
    cv2.circle(fg2, (int(round(hole_cx * 2)), int(round(hole_cy * 2))), int(round(hole_r * 2)), 0, thickness=-1)
    fg2 = cv2.GaussianBlur(fg2, (9, 9), 2.0)
    fg2 = (fg2 > 127).astype(np.uint8) * 255

    # 2. Upscale RGB 2x with edge-preserving bilateral denoise for silky curves
    rgb2 = cv2.resize(rgb1, (w1 * 2, h1 * 2), interpolation=cv2.INTER_CUBIC)
    rgb2 = cv2.bilateralFilter(rgb2, d=5, sigmaColor=16, sigmaSpace=16)

    hsv2 = cv2.cvtColor(rgb2, cv2.COLOR_RGB2HSV)
    lab2 = cv2.cvtColor(rgb2, cv2.COLOR_RGB2LAB).astype(np.float32)
    L2, a2, b2 = lab2[:, :, 0], lab2[:, :, 1], lab2[:, :, 2]
    S2 = hsv2[:, :, 1].astype(np.int16)
    r2 = rgb2[:, :, 0].astype(np.int16)
    bl2 = rgb2[:, :, 2].astype(np.int16)
    warmth = r2 - bl2

    in_fg = fg2 > 127

    # 3. Warm-chroma separation:
    #    - GOLD (ENIG copper-gold): warm (b* >= 137 or R-B >= 20) and clearly lit above deep shadow
    is_gold = in_fg & (L2 >= 80) & ((b2 >= 137) | (warmth >= 20))
    # Bright metallic gold speculars on hanging ring & crocuses
    is_bright_gold = in_fg & (L2 >= 185) & ((b2 >= 133) | (warmth >= 12))
    gold_m = (is_gold | is_bright_gold).astype(np.uint8) * 255

    #    - WHITE (silkscreen-white): strictly bright neutral/cool white (NOT warm gold, NOT glossy purple!)
    is_white = in_fg & (~(is_gold | is_bright_gold)) & (L2 >= 158) & (S2 < 72) & (b2 < 135) & (a2 < 144)
    white_m = is_white.astype(np.uint8) * 255

    # 4. Gentle 2x morphological cleanup & despeckling
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    gold_m = cv2.morphologyEx(gold_m, cv2.MORPH_OPEN, k2)
    gold_m = cv2.morphologyEx(gold_m, cv2.MORPH_CLOSE, k2)
    gold_m = remove_small_components(gold_m, min_area=42)

    # Remove tiny stray glossy purple specular dots/scratches from white silkscreen
    white_m = cv2.morphologyEx(white_m, cv2.MORPH_OPEN, k2)
    white_m = cv2.morphologyEx(white_m, cv2.MORPH_CLOSE, k2)
    white_m = remove_small_components(white_m, min_area=50)

    # Keep artwork cleanly inside the board rim without clipping outermost gold scallops
    fg2_inner = cv2.erode(fg2, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    gold_m = cv2.bitwise_and(gold_m, fg2_inner)
    white_m = cv2.bitwise_and(white_m, fg2_inner)
    white_m[gold_m > 0] = 0

    # 4b. Modular polish passes (non-destructive pinholes, parametric eggs, eye & white cleanup)
    from leaves_polish_purple_bunny import apply_leaves_polish_purple
    from eggs_polish_purple_bunny import apply_eggs_polish_purple
    from ornaments_polish_purple_bunny import apply_ornaments_polish_purple
    from buried_ornaments_purple_bunny import build_buried_relief_purple

    apply_leaves_polish_purple(gold_m, scale=2.0)
    apply_eggs_polish_purple(gold_m, scale=2.0)
    apply_ornaments_polish_purple(gold_m, white_m, scale=2.0)
    gold_m = cv2.bitwise_and(gold_m, fg2_inner)
    white_m = cv2.bitwise_and(white_m, fg2_inner)
    white_m[gold_m > 0] = 0

    # 5. Perfect concentric ENIG gold pad around the circular hanging hole
    hc_px = (int(round(hole_cx * 2)), int(round(hole_cy * 2)))
    cv2.circle(white_m, hc_px, int(round((pad_r + 3.0) * 2)), 0, -1)
    cv2.circle(gold_m, hc_px, int(round((pad_r + 3.0) * 2)), 0, -1)
    cv2.circle(gold_m, hc_px, int(round(pad_r * 2)), 255, -1, lineType=cv2.LINE_AA)
    cv2.circle(gold_m, hc_px, int(round(hole_r * 2)), 0, -1, lineType=cv2.LINE_AA)
    gold_m = cv2.bitwise_and(gold_m, fg2)

    # 5b. Solid embossed purple-relief layer for authentic 3D copper-under-mask reflections
    buried_m = build_buried_relief_purple(L2, fg2_inner, gold_m, white_m, scale=2.0)

    fg_area = int(np.count_nonzero(fg2))
    print(f"2x silhouette area: {fg_area} px")
    print(f"  copper-under-mask (buried): {100.0 * np.count_nonzero(buried_m) / fg_area:.1f}%")
    print(f"  copper-gold:                {100.0 * np.count_nonzero(gold_m) / fg_area:.1f}%")
    print(f"  silkscreen-white:           {100.0 * np.count_nonzero(white_m) / fg_area:.1f}%")

    # 6. Trace each layer with potrace at 2x resolution & scale transform back to 1500x2000
    base_tf, base_paths = potrace_mask(fg2, turdsize=40, alphamax=1.0, opttolerance=0.15)
    buried_tf, buried_paths = potrace_mask(buried_m, turdsize=18, alphamax=0.95, opttolerance=0.2)
    gold_tf, gold_paths = potrace_mask(gold_m, turdsize=12, alphamax=1.0, opttolerance=0.15)
    white_tf, white_paths = potrace_mask(white_m, turdsize=10, alphamax=1.0, opttolerance=0.15)

    layers = [
        {"id": "layer-soldermask-purple", "label": "Soldermask (Purple)", "fill": "#4d2268", "transform": scale_transform_half(base_tf), "paths": base_paths},
        {"id": "layer-copper-under-mask", "label": "Copper Under Mask (Relief)", "fill": "#36144c", "transform": scale_transform_half(buried_tf), "paths": buried_paths},
        {"id": "layer-copper-gold", "label": "Copper / Gold (ENIG)", "fill": "#d4b26a", "transform": scale_transform_half(gold_tf), "paths": gold_paths},
        {"id": "layer-silkscreen-white", "label": "Silkscreen (White)", "fill": "#eceef2", "transform": scale_transform_half(white_tf), "paths": white_paths},
    ]

    out_svg = f"SVG/{name}.svg"
    write_multilayer_svg(out_svg, w1, h1, layers, scale_transform_half(base_tf), base_paths, edge_color="#ffdd55")
    print(f"Wrote {out_svg} ({os.path.getsize(out_svg)/1024:.1f} KB)")


if __name__ == "__main__":
    main()

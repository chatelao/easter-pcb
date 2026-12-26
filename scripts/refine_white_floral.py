#!/usr/bin/env python3
"""High-precision, crisp multilayer SVG vectorization for bunny-side-white-floral.

Adapted from the black-bunny refinement pipeline:
  1. Clean 1x silhouette extraction against dark slate background with exact circular
     hanging hole cutout + centered triangular ear gap, smoothed at 2x for silky Edge.Cuts.
  2. 2x cubic upscale + edge-preserving bilateral denoise before segmentation & potrace.
  3. CIE Lab + HSV chroma-aware layer separation so shadowed ENIG gold rims (paws, belly,
     tail, ears) with warm b* (>= 136) stay strictly in copper-gold instead of turning
     into muddy dark-brown silkscreen blotches!
  4. Perfect concentric ENIG gold pad around the circular hanging hole.
  5. Crisp potrace tracing at 2x resolution scaled cleanly back to 1500x2000.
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


def write_multilayer_svg(out_path: str, w: int, h: int, layers: list[dict], edge_tf: str, edge_paths: list[str], edge_color: str = "#00e5ff") -> None:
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
    name = "bunny-side-white-floral"
    bgr = cv2.imread(f"Images/{name}.jpg")
    rgb1 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h1, w1, _ = rgb1.shape

    # 1. Clean 1x silhouette extraction against dark slate background
    hsv1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2HSV)
    lab1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2LAB).astype(np.float32)
    L1, b1_lab = lab1[:, :, 0], lab1[:, :, 2]
    sat1 = hsv1[:, :, 1]
    r1, g1, bl1 = rgb1[:, :, 0].astype(np.int16), rgb1[:, :, 1].astype(np.int16), rgb1[:, :, 2].astype(np.int16)

    # White PCB body is bright (L > 118) or warm gold bevel (b* > 138 or R-B > 25)
    raw_fg = ((L1 > 118) | (b1_lab > 138) | ((r1 - bl1) > 25)).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg1 = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, k3)
    fg1 = keep_largest_component(fg1)
    fg1 = cv2.morphologyEx(fg1, cv2.MORPH_CLOSE, k5)

    # Fill all interior holes except the compact triangular ear gap between the ears
    inv1 = cv2.bitwise_not(fg1)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(inv1, connectivity=8)
    clean_fg1 = np.full((h1, w1), 255, dtype=np.uint8)
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if x == 0 or y == 0 or x + bw == w1 or y + bh == h1:
            clean_fg1[labels == i] = 0
        elif 1500 < area < 9000 and bw < 105 and bh < 185 and 580 < centroids[i][0] < 720 and 290 < centroids[i][1] < 480:
            if float(np.median(L1[labels == i])) < 115 and float(np.median(sat1[labels == i])) < 55:
                clean_fg1[labels == i] = 0

    # Smooth Gaussian contour at 2x + exact circular hanging hole cutout concentric with gold pad
    hole_cx, hole_cy, hole_r = 702.5, 273.0, 37.0
    fg2 = cv2.resize(clean_fg1, (w1 * 2, h1 * 2), interpolation=cv2.INTER_CUBIC)
    cv2.circle(fg2, (int(round(hole_cx * 2)), int(round(hole_cy * 2))), int(round(hole_r * 2)), 0, thickness=-1)
    fg2 = cv2.GaussianBlur(fg2, (9, 9), 2.0)
    fg2 = (fg2 > 127).astype(np.uint8) * 255

    # 2. Upscale RGB 2x with edge-preserving bilateral denoise for silky-smooth curves
    rgb2 = cv2.resize(rgb1, (w1 * 2, h1 * 2), interpolation=cv2.INTER_CUBIC)
    rgb2 = cv2.bilateralFilter(rgb2, d=5, sigmaColor=14, sigmaSpace=14)

    hsv2 = cv2.cvtColor(rgb2, cv2.COLOR_RGB2HSV)
    lab2 = cv2.cvtColor(rgb2, cv2.COLOR_RGB2LAB).astype(np.float32)
    H2, S2, V2 = hsv2[:, :, 0].astype(np.int16), hsv2[:, :, 1].astype(np.int16), hsv2[:, :, 2].astype(np.int16)
    L2, a2, b2 = lab2[:, :, 0], lab2[:, :, 1], lab2[:, :, 2]
    r2 = rgb2[:, :, 0].astype(np.int16)
    bl2 = rgb2[:, :, 2].astype(np.int16)
    warmth = r2 - bl2

    in_fg = fg2 > 127

    # 3. CIE Lab + HSV chroma-aware layer separation
    #    - Pink (tulips, cherry blossoms, pink egg bands): rosy coral/pink
    pink = in_fg & ((H2 <= 13) | (H2 >= 158)) & (a2 >= 140) & (S2 >= 42) & (L2 >= 105)

    #    - Yellow (daffodils, baby chicks): bright vivid yellow (higher saturation & b* than metallic gold)
    yellow = in_fg & (~pink) & (H2 >= 17) & (H2 <= 34) & (S2 >= 122) & (b2 >= 168) & (L2 >= 135)

    #    - Blue (forget-me-nots, turquoise bows, blue egg motifs): cool cyan/blue
    blue = in_fg & (~pink) & (~yellow) & (H2 >= 84) & (H2 <= 122) & (S2 >= 40) & (b2 <= 125) & (L2 >= 75)

    #    - Green (stems, leaves, clovers): leafy green
    green = in_fg & (~pink) & (~yellow) & (~blue) & (H2 >= 33) & (H2 <= 86) & (S2 >= 34) & (a2 <= 124) & (L2 >= 65)

    #    - Gold (ENIG copper-gold): warm metallic tan/gold — crucially keeps shadowed gold rims
    #      on the paws, belly, tail, and ears strictly in gold (NOT dark silkscreen!)
    gold = in_fg & (~pink) & (~yellow) & (~blue) & (~green) & (
        ((b2 >= 136) & (warmth >= 16) & (L2 >= 42) & (L2 <= 232))
        | ((b2 >= 144) & (L2 >= 25))
    )

    #    - Dark ink / outlines / vias / chick eyes & beaks: strictly neutral dark (NOT warm gold!)
    dark = in_fg & (~pink) & (~yellow) & (~blue) & (~green) & (~gold) & (
        (L2 < 122) & (b2 < 138) & (S2 < 85)
    )

    # 4. Gentle 2x morphological cleanup & despeckling
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def clean(m: np.ndarray, min_area: int, do_close: bool = True, do_open: bool = True) -> np.ndarray:
        out = m.astype(np.uint8) * 255
        if do_close:
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k2)
        if do_open:
            out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k2)
        out = remove_small_components(out, min_area=min_area)
        return cv2.bitwise_and(out, fg2)

    yellow_m = clean(yellow, min_area=40)
    pink_m = clean(pink, min_area=36)
    blue_m = clean(blue, min_area=36)
    green_m = clean(green, min_area=36)
    gold_m = clean(gold, min_area=40)
    dark_m = clean(dark, min_area=20, do_close=False, do_open=True)

    # Enforce strict non-overlap in priority order so colors stay crisp on PCB
    # (gold outer frame wins over accidental dark shadow specs; colored flowers stay pure)
    dark_m[gold_m > 0] = 0
    yellow_m[gold_m > 0] = 0
    green_m[gold_m > 0] = 0
    pink_m[green_m > 0] = 0
    blue_m[green_m > 0] = 0
    yellow_m[pink_m > 0] = 0
    dark_m[pink_m > 0] = 0
    dark_m[blue_m > 0] = 0
    dark_m[green_m > 0] = 0
    dark_m[yellow_m > 0] = 0

    # 5. Perfect concentric ENIG gold pad around the circular hanging hole
    hc_px = (int(round(hole_cx * 2)), int(round(hole_cy * 2)))
    for m in (green_m, blue_m, pink_m, yellow_m, dark_m, gold_m):
        cv2.circle(m, hc_px, int(round(81.0 * 2)), 0, -1)
    cv2.circle(gold_m, hc_px, int(round(78.5 * 2)), 255, -1, lineType=cv2.LINE_AA)
    cv2.circle(gold_m, hc_px, int(round(hole_r * 2)), 0, -1, lineType=cv2.LINE_AA)
    gold_m = cv2.bitwise_and(gold_m, fg2)

    fg_area = int(np.count_nonzero(fg2))
    print(f"2x silhouette area: {fg_area} px")
    for lbl, m in [
        ("copper-gold", gold_m),
        ("silkscreen-green", green_m),
        ("silkscreen-blue", blue_m),
        ("silkscreen-pink", pink_m),
        ("silkscreen-yellow", yellow_m),
        ("silkscreen-dark", dark_m),
    ]:
        print(f"  {lbl:18s}: {100.0 * np.count_nonzero(m) / fg_area:.1f}%")

    # 6. Trace each layer with potrace at 2x resolution & scale transform back to 1500x2000
    base_tf, base_paths = potrace_mask(fg2, turdsize=40, alphamax=1.0, opttolerance=0.15)
    gold_tf, gold_paths = potrace_mask(gold_m, turdsize=12, alphamax=1.0, opttolerance=0.15)
    green_tf, green_paths = potrace_mask(green_m, turdsize=12, alphamax=1.0, opttolerance=0.15)
    blue_tf, blue_paths = potrace_mask(blue_m, turdsize=12, alphamax=1.0, opttolerance=0.15)
    pink_tf, pink_paths = potrace_mask(pink_m, turdsize=12, alphamax=1.0, opttolerance=0.15)
    yellow_tf, yellow_paths = potrace_mask(yellow_m, turdsize=12, alphamax=1.0, opttolerance=0.15)
    dark_tf, dark_paths = potrace_mask(dark_m, turdsize=8, alphamax=0.95, opttolerance=0.15)

    layers = [
        {"id": "layer-soldermask-white", "label": "Soldermask (White)", "fill": "#f0f0ec", "transform": scale_transform_half(base_tf), "paths": base_paths},
        {"id": "layer-copper-gold", "label": "Copper / Gold (ENIG)", "fill": "#c9a45c", "transform": scale_transform_half(gold_tf), "paths": gold_paths},
        {"id": "layer-silkscreen-green", "label": "Silkscreen (Green)", "fill": "#6c9159", "transform": scale_transform_half(green_tf), "paths": green_paths},
        {"id": "layer-silkscreen-blue", "label": "Silkscreen (Blue)", "fill": "#5fa4cc", "transform": scale_transform_half(blue_tf), "paths": blue_paths},
        {"id": "layer-silkscreen-pink", "label": "Silkscreen (Pink)", "fill": "#df877c", "transform": scale_transform_half(pink_tf), "paths": pink_paths},
        {"id": "layer-silkscreen-yellow", "label": "Silkscreen (Yellow)", "fill": "#e4c45a", "transform": scale_transform_half(yellow_tf), "paths": yellow_paths},
        {"id": "layer-silkscreen-dark", "label": "Silkscreen (Dark/Outline)", "fill": "#2d2822", "transform": scale_transform_half(dark_tf), "paths": dark_paths},
    ]

    out_svg = f"SVG/{name}.svg"
    write_multilayer_svg(out_svg, w1, h1, layers, scale_transform_half(base_tf), base_paths, edge_color="#00e5ff")
    print(f"Wrote {out_svg} ({os.path.getsize(out_svg)/1024:.1f} KB)")


if __name__ == "__main__":
    main()

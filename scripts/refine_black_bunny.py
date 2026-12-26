#!/usr/bin/env python3
"""High-precision, crisp multilayer SVG vectorization for bunny-front-black-gold.

Improvements over the generic pipeline:
  1. 2x Lanczos upscale before segmentation & potrace tracing for ultra-smooth Bezier curves.
  2. Warm-chroma (R-B, CIE Lab b*) separation so bright specular highlights on the gold ear
     rims & hanging ring stay strictly in copper-gold instead of blotching into silkscreen-white.
  3. Rejects dim glossy black-on-black relief reflections so zero stray gold scratches appear
     between the eyes, on the chest, or above the feet.
  4. Tighter silhouette + exact circular hanging hole & triangular ear gap cutouts with zero
     drop-shadow overhang below the feet.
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
    """Trace a binary mask (255 = fg) using potrace and return (transform, paths) scaled back to 1x."""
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
    """Convert a potrace 2x (3000x4000) transform back to 1x (1500x2000) coordinates."""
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
        # Scale stroke-width for 0.05 scale (2x downscaled potrace coords -> 30 = 1.5px)
        lines.append(f'    <g transform="{edge_tf}" fill="none" stroke="{edge_color}" stroke-width="30" stroke-linejoin="round">')
        for d in edge_paths:
            lines.append(f'      <path d="{d}"/>')
        lines.append("    </g>")
        lines.append("  </g>")
    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    name = "bunny-front-black-gold"
    bgr = cv2.imread(f"Images/{name}.jpg")
    rgb1 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h1, w1, _ = rgb1.shape

    # 1. Build clean 1x silhouette mask (outer contour + exact circular hole + triangular ear gap)
    hsv1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2HSV)
    lab1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2LAB).astype(np.float32)
    sat1, L1 = hsv1[:, :, 1], lab1[:, :, 0]
    r1, g1, b1 = rgb1[:, :, 0].astype(np.int16), rgb1[:, :, 1].astype(np.int16), rgb1[:, :, 2].astype(np.int16)

    # Actual PCB body is either very dark (black soldermask, L < 105) or warm gold bevel (R-B > 18)
    # Tightly rejects neutral light-gray studio drop shadow along the bottom feet!
    raw_fg = ((L1 < 108) | ((r1 - b1) > 18)).astype(np.uint8) * 255
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg1 = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, k3)
    fg1 = keep_largest_component(fg1)
    fg1 = cv2.morphologyEx(fg1, cv2.MORPH_CLOSE, k5)

    # Fill all interior holes, keep only compact centered triangular ear gap
    inv1 = cv2.bitwise_not(fg1)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(inv1, connectivity=8)
    clean_fg1 = np.full((h1, w1), 255, dtype=np.uint8)
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if x == 0 or y == 0 or x + bw == w1 or y + bh == h1:
            clean_fg1[labels == i] = 0
        elif 2000 < area < 9000 and bw < 90 and bh < 180 and abs(centroids[i][0] - w1 / 2.0) < 40 and 400 < centroids[i][1] < 600:
            if float(np.median(L1[labels == i])) > 145 and float(np.median(sat1[labels == i])) < 35:
                clean_fg1[labels == i] = 0

    # Punch exact circular hanging hole inside gold ring (centered at 750, 324, r=32 px)
    cv2.circle(clean_fg1, (750, 324), 32, 0, thickness=-1)

    # Slight smooth Gaussian contour at 2x so outer edge has zero pixel staircasing
    fg2 = cv2.resize(clean_fg1, (w1 * 2, h1 * 2), interpolation=cv2.INTER_CUBIC)
    fg2 = cv2.GaussianBlur(fg2, (5, 5), 1.2)
    fg2 = (fg2 > 127).astype(np.uint8) * 255

    # 2. Upscale RGB 2x with edge-preserving bilateral denoise for silky-smooth curves
    rgb2 = cv2.resize(rgb1, (w1 * 2, h1 * 2), interpolation=cv2.INTER_CUBIC)
    rgb2 = cv2.bilateralFilter(rgb2, d=5, sigmaColor=16, sigmaSpace=16)

    lab2 = cv2.cvtColor(rgb2, cv2.COLOR_RGB2LAB).astype(np.float32)
    L2 = lab2[:, :, 0]
    b_ch = lab2[:, :, 2]  # >128 = warm yellow/gold, ~128 = neutral gray/white
    r2 = rgb2[:, :, 0].astype(np.int16)
    g2 = rgb2[:, :, 1].astype(np.int16)
    bl2 = rgb2[:, :, 2].astype(np.int16)
    warmth = r2 - bl2

    in_fg = fg2 > 127

    # 3. Crisp chroma-aware separation:
    #    - GOLD (copper-gold): warm (R-B >= 20 OR b* >= 137) AND clearly brighter than glossy black relief (L >= 102)
    #      Crucially captures shiny bright gold specular highlights on the ear rims & ring!
    gold_mask = np.zeros_like(fg2)
    is_gold = in_fg & (L2 >= 102) & ((warmth >= 20) | (b_ch >= 137))
    # Also catch very bright warm metallic highlights (top of ring/ear rims)
    is_bright_gold = in_fg & (L2 >= 185) & ((warmth >= 12) | (b_ch >= 133))
    gold_mask[is_gold | is_bright_gold] = 255

    #    - WHITE (silkscreen-white): strictly neutral (NOT warm!) AND bright (L >= 138)
    white_mask = np.zeros_like(fg2)
    is_white = in_fg & (~(is_gold | is_bright_gold)) & (L2 >= 138) & (warmth < 18) & (b_ch < 136)
    white_mask[is_white] = 255

    # 4. Gentle 2x morphological smoothing to heal JPEG ringing & remove tiny specular specks
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # Clean stray black-on-black relief scratches (at 2x scale, 1px^2 = 4px^2)
    gold_mask = cv2.morphologyEx(gold_mask, cv2.MORPH_OPEN, k2)
    gold_mask = cv2.morphologyEx(gold_mask, cv2.MORPH_CLOSE, k2)
    gold_mask = remove_small_components(gold_mask, min_area=55)

    # Crisp continuous lace on white silkscreen
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, k2)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, k2)
    white_mask = remove_small_components(white_mask, min_area=35)

    # Never let gold or white leak outside fg2 or into the hanging hole
    gold_mask = cv2.bitwise_and(gold_mask, fg2)
    white_mask = cv2.bitwise_and(white_mask, fg2)
    # Prevent overlap where white might have closed onto gold
    white_mask[gold_mask > 0] = 0

    # 5. Extract buried copper-under-mask relief traces via FFT directional heightfield integration
    #    In the original photo, top-left lighting produces shading S ~ -(lx*dZ/dx + ly*dZ/dy).
    #    Inverting this PDE in Fourier space turns noisy highlight/shadow pairs into smooth, solid
    #    botanical domes, and bilateral symmetry averaging removes directional lighting asymmetry.
    gray1 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gw1 = cv2.resize(cv2.bitwise_or(gold_mask, white_mask), (w1, h1), interpolation=cv2.INTER_AREA)
    gw1 = (gw1 > 40).astype(np.uint8) * 255

    k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    k_gw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    black_zone1 = cv2.erode(clean_fg1, k_edge) & cv2.bitwise_not(cv2.dilate(gw1, k_gw))

    # Exclude upper ear bevels & forehead top rim (y < 670) and the two smooth matte eyeballs
    black_zone1[:670, :] = 0
    cv2.ellipse(black_zone1, (608, 835), (46, 66), -10, 0, 360, 0, -1)
    cv2.ellipse(black_zone1, (892, 835), (46, 66), 10, 0, 360, 0, -1)

    bz_f = (black_zone1 > 0).astype(np.float32)
    g_smooth1 = cv2.GaussianBlur(gray1, (3, 3), 0.8)
    local_mean1 = cv2.GaussianBlur(g_smooth1 * bz_f, (0, 0), 16.0) / (cv2.GaussianBlur(bz_f, (0, 0), 16.0) + 1e-6)
    shading1 = np.clip((g_smooth1 - local_mean1) * bz_f, -18.0, 24.0)

    Fy = np.fft.fftfreq(h1)[:, None] * 2.0 * np.pi
    Fx = np.fft.fftfreq(w1)[None, :] * 2.0 * np.pi
    F2 = Fx * Fx + Fy * Fy

    lx, ly = -0.28, -0.96
    proj = lx * Fx + ly * Fy
    denom = proj * proj + 0.015 + 0.08 * (F2 * F2)
    Z_fft = (1j * proj * np.fft.fft2(shading1)) / denom
    Z_fft *= F2 / (F2 + 0.002)
    Z_pos = np.clip(np.real(np.fft.ifft2(Z_fft)).astype(np.float32), 0.0, None) * bz_f

    # Bilateral symmetry average around exact bunny vertical centerline
    xs_fg = np.where(clean_fg1 > 0)[1]
    x0 = 0.5 * (xs_fg.min() + xs_fg.max())
    Z_flip = cv2.flip(Z_pos, 1)
    dx_shift = int(round(2.0 * x0 - w1))
    if dx_shift != 0:
        Z_flip = cv2.warpAffine(Z_flip, np.float32([[1, 0, dx_shift], [0, 1, 0]]), (w1, h1))
    Z_sym = 0.5 * (Z_pos + Z_flip) * bz_f

    # Upscale smooth heightfield 2x and apply hysteresis thresholding so thin stems & spirals stay connected
    Z2 = cv2.resize(Z_sym, (w1 * 2, h1 * 2), interpolation=cv2.INTER_CUBIC)
    Z2 = cv2.GaussianBlur(Z2, (5, 5), 1.4)

    vals = Z_sym[black_zone1 > 0]
    thr_hi = float(np.percentile(vals, 87.0))
    thr_lo = float(np.percentile(vals, 78.0))
    seed_mask = (Z2 > thr_hi).astype(np.uint8)
    grow_mask = (Z2 > thr_lo).astype(np.uint8)

    # Keep only grow_mask components that contain a strong seed peak
    num_g, labels_g, stats_g, _ = cv2.connectedComponentsWithStats(grow_mask, connectivity=8)
    buried2 = np.zeros_like(fg2)
    for i in range(1, num_g):
        if stats_g[i, cv2.CC_STAT_AREA] < 140:
            continue
        comp = labels_g == i
        if np.any(seed_mask[comp]):
            buried2[comp] = 255

    k5_2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    buried2 = cv2.morphologyEx(buried2, cv2.MORPH_OPEN, k5_2)
    buried2 = cv2.morphologyEx(buried2, cv2.MORPH_CLOSE, k5_2)
    buried2 = remove_small_components(buried2, min_area=180)
    buried2 = cv2.bitwise_and(buried2, fg2)
    buried2[gold_mask > 0] = 0
    buried2[white_mask > 0] = 0

    fg_area = int(np.count_nonzero(fg2))
    print(f"2x silhouette area: {fg_area} px")
    print(f"  copper-under-mask (buried): {100.0 * np.count_nonzero(buried2) / fg_area:.1f}%")
    print(f"  copper-gold: {100.0 * np.count_nonzero(gold_mask) / fg_area:.1f}%")
    print(f"  silkscreen-white: {100.0 * np.count_nonzero(white_mask) / fg_area:.1f}%")

    # 6. Trace each layer with potrace at 2x resolution & scale transform back to 1500x2000
    base_tf, base_paths = potrace_mask(fg2, turdsize=40, alphamax=1.0, opttolerance=0.15)
    buried_tf, buried_paths = potrace_mask(buried2, turdsize=45, alphamax=1.2, opttolerance=0.35)
    gold_tf, gold_paths = potrace_mask(gold_mask, turdsize=12, alphamax=1.0, opttolerance=0.15)
    white_tf, white_paths = potrace_mask(white_mask, turdsize=10, alphamax=1.0, opttolerance=0.15)

    base_tf = scale_transform_half(base_tf)
    buried_tf = scale_transform_half(buried_tf)
    gold_tf = scale_transform_half(gold_tf)
    white_tf = scale_transform_half(white_tf)

    layers = [
        {"id": "layer-soldermask-black", "label": "Soldermask (Black)", "fill": "#1a1a1d", "transform": base_tf, "paths": base_paths},
        {"id": "layer-copper-under-mask", "label": "Copper Under Mask (Buried Traces)", "fill": "#2d3036", "transform": buried_tf, "paths": buried_paths},
        {"id": "layer-copper-gold", "label": "Copper / Gold (ENIG)", "fill": "#d4b26a", "transform": gold_tf, "paths": gold_paths},
        {"id": "layer-silkscreen-white", "label": "Silkscreen (White)", "fill": "#e9ecee", "transform": white_tf, "paths": white_paths},
    ]

    out_svg = f"SVG/{name}.svg"
    write_multilayer_svg(out_svg, w1, h1, layers, base_tf, base_paths, edge_color="#00e5ff")
    print(f"Wrote {out_svg} ({os.path.getsize(out_svg)/1024:.1f} KB)")


if __name__ == "__main__":
    main()

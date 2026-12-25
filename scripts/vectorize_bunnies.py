#!/usr/bin/env python3
"""Vectorize Easter bunny PCB images into clean multilayer SVGs."""

import os
import re
import subprocess
import tempfile
import cv2
import numpy as np
from sklearn.cluster import KMeans


def rgb_to_lab_pixel(rgb):
    arr = np.uint8([[list(rgb)]])
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)


def rgb_to_hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def remove_small_components(mask, min_area):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def keep_largest_component(mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return mask
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    out = np.zeros_like(mask, dtype=np.uint8)
    out[labels == largest] = 255
    return out


def fill_small_holes(mask, max_hole_area):
    inv = cv2.bitwise_not(mask)
    h, w = mask.shape
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    out = mask.copy()
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        # Skip exterior background touching image border
        if x == 0 or y == 0 or x + bw == w or y + bh == h:
            continue
        if area < max_hole_area:
            out[labels == i] = 255
    return out


def extract_silhouette(rgb, bg_type):
    """Extract clean PCB silhouette including hanging hole & ear cutouts."""
    h, w, _ = rgb.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    sat = hsv[:, :, 1]
    L = lab[:, :, 0]

    # Estimate border background color
    border = np.concatenate([
        rgb[:30, :].reshape(-1, 3),
        rgb[-30:, :].reshape(-1, 3),
        rgb[:, :30].reshape(-1, 3),
        rgb[:, -30:].reshape(-1, 3),
    ])
    bg_rgb = np.median(border, axis=0)
    bg_lab = rgb_to_lab_pixel(bg_rgb)

    if bg_type == "dark_slate":
        # All three dark-slate bunnies have a crisp white/gold outer PCB edge!
        # Snap strictly to the bright PCB body (L > 160) so zero slate shadow or bevel leaks in.
        raw_fg = (L > 160).astype(np.uint8) * 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        fg = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, k3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k9)
        fg = keep_largest_component(fg)
        # Keep interior cutouts (hanging hole & ear gap) that match dark slate bg
        inv = cv2.bitwise_not(fg)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(inv, connectivity=8)
        clean_fg = np.full((h, w), 255, dtype=np.uint8)
        for i in range(1, num_labels):
            x, y, bw, bh, area = stats[i]
            cx, cy = centroids[i]
            if x == 0 or y == 0 or x + bw == w or y + bh == h:
                clean_fg[labels == i] = 0
            elif area > 1000 and cy < h * 0.30:
                hole_L = float(np.median(L[labels == i]))
                hole_S = float(np.median(sat[labels == i]))
                if hole_L < 120 and hole_S < 40:
                    clean_fg[labels == i] = 0
        return clean_fg

    elif bg_type == "light_gray_bright_pcb":
        # Light studio gray bg (~208) with yellow/cream/gold bunny PCB.
        # Outer rim of PCB is colorful (yellow/gold/cream), NOT neutral gray drop shadow!
        is_bg_or_shadow = (sat < 35)
        raw_fg = (~is_bg_or_shadow).astype(np.uint8) * 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        fg = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, k3)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k7)
        fg = keep_largest_component(fg)
        inv = cv2.bitwise_not(fg)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(inv, connectivity=8)
        clean_fg = np.full((h, w), 255, dtype=np.uint8)
        for i in range(1, num_labels):
            x, y, bw, bh, area = stats[i]
            cx, cy = centroids[i]
            if x == 0 or y == 0 or x + bw == w or y + bh == h:
                clean_fg[labels == i] = 0
            elif area > 1000 and cy < h * 0.30:
                hole_L = float(np.median(L[labels == i]))
                hole_S = float(np.median(sat[labels == i]))
                if hole_L > 155 and hole_S < 35:
                    clean_fg[labels == i] = 0
        return clean_fg

    else:
        # light_gray with dark/saturated PCB (black-gold, purple-gold)
        is_shadow_or_bg = (
            (sat < 28)
            & (L > 155)
            & (L < 245)
            & (np.abs(lab[:, :, 1] - bg_lab[1]) < 10)
            & (np.abs(lab[:, :, 2] - bg_lab[2]) < 12)
        )
        raw_fg = (~is_shadow_or_bg).astype(np.uint8) * 255
        raw_fg[L < 115] = 255
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, k3)
        fg = keep_largest_component(fg)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k5)

        # Fill ALL interior holes first so white lace/borders never break Edge.Cuts
        inv = cv2.bitwise_not(fg)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(inv, connectivity=8)
        clean_fg = np.full((h, w), 255, dtype=np.uint8)
        for i in range(1, num_labels):
            x, y, bw, bh, area = stats[i]
            if x == 0 or y == 0 or x + bw == w or y + bh == h:
                clean_fg[labels == i] = 0
            elif area > 1000 and bw < 110 and bh < 180 and abs(centroids[i][0] - w / 2.0) < 90 and centroids[i][1] < h * 0.32:
                # Only allow compact centered top cutouts (hanging hole & triangular ear gap)
                hole_L = float(np.median(L[labels == i]))
                hole_S = float(np.median(sat[labels == i]))
                if hole_L > 155 and hole_S < 35:
                    clean_fg[labels == i] = 0
        return clean_fg


def potrace_mask_to_paths(mask, turdsize=2, alphamax=1.0, opttolerance=0.2):
    """Run potrace on a binary mask (255 = foreground) and return (transform, list of d strings)."""
    if np.count_nonzero(mask) == 0:
        return None, []
    h, w = mask.shape
    # Potrace traces BLACK pixels on WHITE background in PBM/BMP.
    # So foreground (255) -> 0 (black), background (0) -> 255 (white).
    inv = np.where(mask > 127, 0, 255).astype(np.uint8)

    with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as f_in, \
         tempfile.NamedTemporaryFile(suffix=".svg", delete=False) as f_out:
        in_path = f_in.name
        out_path = f_out.name

    try:
        cv2.imwrite(in_path, inv)
        cmd = [
            "potrace",
            in_path,
            "--svg",
            "--output", out_path,
            "--turdsize", str(turdsize),
            "--alphamax", str(alphamax),
            "--opttolerance", str(opttolerance),
            "--flat",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(out_path, "r", encoding="utf-8") as fh:
            svg_text = fh.read()
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.remove(p)

    m_tf = re.search(r'<g\s+transform="([^"]+)"', svg_text)
    transform = m_tf.group(1) if m_tf else ""
    paths = re.findall(r'<path\s+d="([^"]+)"', svg_text)
    return transform, paths


def write_multilayer_svg(out_path, width, height, layers, edge_mask=None, edge_color="#00ff88"):
    """Write an Inkscape-compatible multilayer SVG."""
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg"',
        '     xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"',
        '     xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd"',
        f'     width="{width}px" height="{height}px" viewBox="0 0 {width} {height}"',
        '     version="1.1">',
        f'  <title>{os.path.splitext(os.path.basename(out_path))[0]}</title>',
    ]

    for layer in layers:
        lid = layer["id"]
        label = layer["label"]
        fill = layer["fill"]
        opacity = layer.get("opacity", 1.0)
        transform = layer.get("transform", "")
        paths = layer.get("paths", [])
        if not paths:
            continue
        op_attr = f' opacity="{opacity:.2f}"' if opacity < 0.999 else ""
        lines.append(f'  <g id="{lid}" inkscape:groupmode="layer" inkscape:label="{label}"{op_attr}>')
        tf_attr = f' transform="{transform}"' if transform else ""
        lines.append(f'    <g{tf_attr} fill="{fill}" stroke="none">')
        for d in paths:
            lines.append(f'      <path d="{d}"/>')
        lines.append('    </g>')
        lines.append('  </g>')

    # Optional Edge.Cuts outline layer (exact vector PCB border + cutouts)
    if edge_mask is not None:
        tf, paths = potrace_mask_to_paths(edge_mask, turdsize=10, alphamax=1.0, opttolerance=0.25)
        if paths:
            lines.append('  <g id="layer-edge-cuts" inkscape:groupmode="layer" inkscape:label="Edge.Cuts">')
            tf_attr = f' transform="{tf}"' if tf else ""
            lines.append(f'    <g{tf_attr} fill="none" stroke="{edge_color}" stroke-width="25" stroke-linejoin="round">')
            for d in paths:
                lines.append(f'      <path d="{d}"/>')
            lines.append('    </g>')
            lines.append('  </g>')

    lines.append('</svg>')
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def classify_by_palette(rgb, fg_mask, palette_defs):
    """
    Assign every foreground pixel to the closest palette entry in CIE Lab space.
    palette_defs: list of dicts with keys:
      - id, label, color (hex), match_rgb (list of RGB tuples to match against)
    """
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w, _ = rgb.shape
    fg_y, fg_x = np.where(fg_mask > 0)
    fg_lab = lab[fg_y, fg_x]  # (N, 3)

    # Expand all match_rgb references into a flat table
    ref_labs = []
    ref_layer_idx = []
    for idx, p in enumerate(palette_defs):
        for mrgb in p["match_rgb"]:
            ref_labs.append(rgb_to_lab_pixel(mrgb))
            ref_layer_idx.append(idx)
    ref_labs = np.array(ref_labs, dtype=np.float32)  # (M, 3)
    ref_layer_idx = np.array(ref_layer_idx, dtype=np.int32)

    # Compute distances in chunks to save memory
    assigned = np.empty(len(fg_lab), dtype=np.int32)
    chunk = 100000
    for s in range(0, len(fg_lab), chunk):
        e = min(s + chunk, len(fg_lab))
        # Weighted Lab distance (slightly emphasize chromaticity a,b for color separation)
        diff = fg_lab[s:e, None, :] - ref_labs[None, :, :]
        diff[:, :, 0] *= 0.85
        d2 = np.sum(diff * diff, axis=2)
        best = np.argmin(d2, axis=1)
        assigned[s:e] = ref_layer_idx[best]

    label_map = np.full((h, w), -1, dtype=np.int32)
    label_map[fg_y, fg_x] = assigned
    return label_map


def process_bunny(name, cfg, images_dir="Images", out_dir="SVG"):
    img_path = os.path.join(images_dir, f"{name}.jpg")
    bgr = cv2.imread(img_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape

    # Gentle edge-preserving denoise to suppress JPEG ringing on flat silkscreen regions
    smooth = cv2.bilateralFilter(rgb, d=5, sigmaColor=18, sigmaSpace=18)

    fg_mask = extract_silhouette(rgb, cfg["bg_type"])
    # Ensure exact circular hanging-hole cutout for bunny-front-black-gold
    # (top shadow inside the 3D gold ring can otherwise clip the upper arc)
    if name == "bunny-front-black-gold":
        cv2.circle(fg_mask, (750, 324), 32, 0, thickness=-1)
    fg_area = int(np.count_nonzero(fg_mask))

    # Build base soldermask layer first (full silhouette with clean holes)
    base_tf, base_paths = potrace_mask_to_paths(fg_mask, turdsize=10, alphamax=1.0, opttolerance=0.25)
    layers = [
        {
            "id": cfg["base_id"],
            "label": cfg["base_label"],
            "fill": cfg["base_color"],
            "transform": base_tf,
            "paths": base_paths,
        }
    ]

    # Classify interior pixels into semantic layers
    label_map = classify_by_palette(smooth, fg_mask, cfg["palette"])

    total_paths = len(base_paths)
    for idx, p in enumerate(cfg["palette"]):
        if p.get("is_base", False):
            # Already represented by the full silhouette soldermask layer
            continue
        mask = np.where(label_map == idx, 255, 0).astype(np.uint8)
        # Optional morphological cleanup per layer
        if p.get("open", 0) > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p["open"], p["open"]))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        min_area = p.get("min_area", 10)
        mask = remove_small_components(mask, min_area=min_area)

        turd = p.get("turdsize", 4)
        opttol = p.get("opttolerance", 0.25)
        tf, paths = potrace_mask_to_paths(mask, turdsize=turd, alphamax=1.0, opttolerance=opttol)
        px_count = int(np.count_nonzero(mask))
        pct = 100.0 * px_count / max(1, fg_area)
        print(f"  [{p['label']}] {pct:5.1f}% area -> {len(paths)} path(s)")
        total_paths += len(paths)
        layers.append({
            "id": p["id"],
            "label": p["label"],
            "fill": p["color"],
            "transform": tf,
            "paths": paths,
        })

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}.svg")
    write_multilayer_svg(out_path, w, h, layers, edge_mask=fg_mask, edge_color=cfg.get("edge_color", "#00d4aa"))
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Wrote {out_path} ({len(layers)+1} layers, {total_paths} paths, {size_kb:.1f} KB)")
    return out_path


CONFIGS = {
    "bunny-front-black-gold": {
        "bg_type": "light_gray",
        "base_id": "layer-soldermask-black",
        "base_label": "Soldermask (Black)",
        "base_color": "#1a1a1d",
        "edge_color": "#00e5ff",
        "palette": [
            {
                "id": "layer-soldermask-black",
                "label": "Soldermask (Black)",
                "color": "#1a1a1d",
                "is_base": True,
                "match_rgb": [(18, 18, 20), (35, 35, 38), (55, 52, 48)],
            },
            {
                "id": "layer-copper-gold",
                "label": "Copper / Gold (ENIG)",
                "color": "#d4b26a",
                "min_area": 10,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(212, 180, 112), (185, 152, 86), (145, 118, 66), (235, 206, 138)],
            },
            {
                "id": "layer-silkscreen-white",
                "label": "Silkscreen (White)",
                "color": "#e9ecee",
                "min_area": 8,
                "turdsize": 2,
                "opttolerance": 0.22,
                "match_rgb": [(235, 238, 240), (200, 205, 208), (155, 160, 165)],
            },
        ],
    },
    "bunny-front-white-gold": {
        "bg_type": "dark_slate",
        "base_id": "layer-soldermask-white",
        "base_label": "Soldermask (White)",
        "base_color": "#f2f4f5",
        "edge_color": "#00e5ff",
        "palette": [
            {
                "id": "layer-soldermask-white",
                "label": "Soldermask (White)",
                "color": "#f2f4f5",
                "is_base": True,
                "match_rgb": [(244, 246, 248), (225, 228, 230), (202, 206, 210)],
            },
            {
                "id": "layer-fr4-exposed",
                "label": "FR4 Substrate (Ear/Eye)",
                "color": "#c9b35d",
                "min_area": 25,
                "turdsize": 6,
                "opttolerance": 0.3,
                "match_rgb": [(201, 179, 93), (178, 160, 82), (160, 146, 76)],
            },
            {
                "id": "layer-copper-gold",
                "label": "Copper / Gold (ENIG)",
                "color": "#bfa055",
                "min_area": 10,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(185, 150, 74), (150, 118, 52), (198, 168, 96)],
            },
            {
                "id": "layer-silkscreen-black",
                "label": "Silkscreen (Black)",
                "color": "#2b2b2e",
                "min_area": 6,
                "turdsize": 2,
                "opttolerance": 0.2,
                "match_rgb": [(28, 28, 30), (70, 68, 62), (112, 108, 102)],
            },
        ],
    },
    "bunny-side-purple-gold": {
        "bg_type": "light_gray",
        "base_id": "layer-soldermask-purple",
        "base_label": "Soldermask (Purple)",
        "base_color": "#5b2a78",
        "edge_color": "#ffdd55",
        "palette": [
            {
                "id": "layer-soldermask-purple",
                "label": "Soldermask (Purple)",
                "color": "#5b2a78",
                "is_base": True,
                "match_rgb": [(91, 42, 120), (105, 52, 134), (78, 34, 104)],
            },
            {
                "id": "layer-copper-under-mask",
                "label": "Copper Under Mask (Relief)",
                "color": "#3d1a52",
                "min_area": 15,
                "turdsize": 4,
                "opttolerance": 0.25,
                "match_rgb": [(52, 22, 70), (38, 15, 52), (65, 28, 86)],
            },
            {
                "id": "layer-copper-gold",
                "label": "Copper / Gold (ENIG)",
                "color": "#d8be75",
                "min_area": 10,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(216, 190, 117), (186, 158, 88), (150, 124, 64), (235, 214, 145)],
            },
            {
                "id": "layer-silkscreen-white",
                "label": "Silkscreen (White)",
                "color": "#edeef5",
                "min_area": 8,
                "turdsize": 2,
                "opttolerance": 0.22,
                "match_rgb": [(240, 240, 248), (205, 200, 220), (170, 158, 192)],
            },
        ],
    },
    "bunny-side-yellow-chicks": {
        "bg_type": "light_gray_bright_pcb",
        "base_id": "layer-soldermask-yellow",
        "base_label": "Soldermask (Yellow)",
        "base_color": "#eab626",
        "edge_color": "#222222",
        "palette": [
            {
                "id": "layer-soldermask-yellow",
                "label": "Soldermask (Yellow)",
                "color": "#eab626",
                "is_base": True,
                "match_rgb": [(236, 182, 34), (222, 168, 28), (242, 196, 52)],
            },
            {
                "id": "layer-fr4-exposed",
                "label": "FR4 Substrate (Ear/Eye)",
                "color": "#c9b560",
                "min_area": 30,
                "turdsize": 6,
                "opttolerance": 0.3,
                "match_rgb": [(198, 180, 96), (178, 160, 80), (156, 142, 74)],
            },
            {
                "id": "layer-copper-gold",
                "label": "Copper / Gold (Cream)",
                "color": "#dcc996",
                "min_area": 10,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(222, 202, 150), (205, 184, 128), (186, 162, 108), (235, 220, 175)],
            },
            {
                "id": "layer-silkscreen-black",
                "label": "Silkscreen (Dark Ink)",
                "color": "#2c2418",
                "min_area": 6,
                "turdsize": 2,
                "opttolerance": 0.2,
                "match_rgb": [(30, 24, 16), (68, 56, 38), (112, 94, 62)],
            },
        ],
    },
    "bunny-side-white-floral": {
        "bg_type": "dark_slate",
        "base_id": "layer-soldermask-white",
        "base_label": "Soldermask (White)",
        "base_color": "#f3f4f2",
        "edge_color": "#00e5ff",
        "palette": [
            {
                "id": "layer-soldermask-white",
                "label": "Soldermask (White)",
                "color": "#f3f4f2",
                "is_base": True,
                "match_rgb": [(244, 244, 242), (225, 225, 222), (206, 206, 202)],
            },
            {
                "id": "layer-copper-gold",
                "label": "Copper / Gold (ENIG)",
                "color": "#c8aa60",
                "min_area": 10,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(198, 168, 86), (170, 140, 66), (140, 112, 52), (218, 192, 118)],
            },
            {
                "id": "layer-silkscreen-green",
                "label": "Silkscreen (Green)",
                "color": "#6e9858",
                "min_area": 10,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(110, 152, 88), (82, 122, 62), (142, 174, 112)],
            },
            {
                "id": "layer-silkscreen-blue",
                "label": "Silkscreen (Blue)",
                "color": "#6daed0",
                "min_area": 10,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(102, 172, 208), (138, 194, 220), (74, 140, 178)],
            },
            {
                "id": "layer-silkscreen-pink",
                "label": "Silkscreen (Pink / Coral)",
                "color": "#de8676",
                "min_area": 10,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(222, 134, 118), (232, 166, 158), (206, 108, 92)],
            },
            {
                "id": "layer-silkscreen-yellow",
                "label": "Silkscreen (Yellow)",
                "color": "#ebd056",
                "min_area": 10,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(238, 210, 82), (242, 224, 122), (222, 184, 52)],
            },
            {
                "id": "layer-silkscreen-dark",
                "label": "Silkscreen (Dark / Vias)",
                "color": "#3d3528",
                "min_area": 6,
                "turdsize": 2,
                "opttolerance": 0.2,
                "match_rgb": [(38, 32, 24), (80, 68, 52)],
            },
        ],
    },
    "bunny-side-white-geometric": {
        "bg_type": "dark_slate",
        "base_id": "layer-soldermask-white",
        "base_label": "Soldermask (White)",
        "base_color": "#f3f4f2",
        "edge_color": "#00e5ff",
        "palette": [
            {
                "id": "layer-soldermask-white",
                "label": "Soldermask (White)",
                "color": "#f3f4f2",
                "is_base": True,
                "match_rgb": [(244, 244, 242), (224, 224, 220), (204, 204, 200)],
            },
            {
                "id": "layer-copper-gold",
                "label": "Copper / Gold (ENIG)",
                "color": "#c9aa5e",
                "min_area": 10,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(198, 168, 86), (170, 140, 66), (140, 112, 52), (220, 194, 120)],
            },
            {
                "id": "layer-silkscreen-coral",
                "label": "Silkscreen (Coral / Pink)",
                "color": "#dc8270",
                "min_area": 8,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(220, 130, 112), (234, 166, 152), (202, 106, 88)],
            },
            {
                "id": "layer-silkscreen-teal",
                "label": "Silkscreen (Teal / Sky)",
                "color": "#74b0b8",
                "min_area": 8,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(116, 176, 184), (154, 204, 206), (86, 148, 158)],
            },
            {
                "id": "layer-silkscreen-navy",
                "label": "Silkscreen (Navy Blue)",
                "color": "#384e78",
                "min_area": 8,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(52, 74, 118), (74, 98, 144), (36, 52, 86)],
            },
            {
                "id": "layer-silkscreen-yellow",
                "label": "Silkscreen (Mustard Yellow)",
                "color": "#e2bf5e",
                "min_area": 8,
                "turdsize": 3,
                "opttolerance": 0.25,
                "match_rgb": [(228, 194, 92), (238, 214, 130)],
            },
            {
                "id": "layer-silkscreen-dark",
                "label": "Silkscreen (Dark / Vias)",
                "color": "#2f2a22",
                "min_area": 6,
                "turdsize": 2,
                "opttolerance": 0.2,
                "match_rgb": [(30, 26, 20), (66, 58, 46)],
            },
        ],
    },
}


def main():
    for name, cfg in CONFIGS.items():
        print(f"Processing {name}...")
        process_bunny(name, cfg)


if __name__ == "__main__":
    main()

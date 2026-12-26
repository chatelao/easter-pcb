#!/usr/bin/env python3
"""Composite multicolor UV-printed silkscreen layers (User.1..User.5) onto real KiBot KiCad 8 3D renders.

Standard KiCad 8 `render_3d` only renders a single monochrome top silkscreen layer (`F.SilkS`),
omitting multicolor silkscreen artwork stored on `User.1`..`User.5` (e.g. green, blue, pink,
yellow, coral, teal, navy, and dark ink on `bunny-side-white-floral` and `bunny-side-white-geometric`).

This script preserves the real KiCad 8 ray-traced 3D render (soldermask lighting, beveled edges,
circular hanging hole, and metallic ENIG gold) and precisely aligns & composites the exact
`User.1`..`User.5` polygon geometry from each `.kicad_pcb` directly onto the rendered PCB board
using the orthographic `Edge.Cuts` bounding box.
"""

import glob
import os
import re
import sys

import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw

SVG_NS = "http://www.w3.org/2000/svg"
INK_NS = "http://www.inkscape.org/namespaces/inkscape"


def load_bunny_user_colors(bunny_name: str) -> dict[str, str]:
    """Read User.1..User.5 silkscreen hex colors directly from SVG/<bunny-name>.svg."""
    svg_path = f"SVG/{bunny_name}.svg"
    colors: dict[str, str] = {}
    if not os.path.exists(svg_path):
        return colors
    root = ET.parse(svg_path).getroot()
    user_idx = 1
    for g in root:
        if g.tag == f"{{{SVG_NS}}}g" and g.attrib.get(f"{{{INK_NS}}}groupmode") == "layer":
            lid = g.attrib.get("id", "")
            inner = next((c for c in g if c.tag == f"{{{SVG_NS}}}g"), None)
            if inner is None:
                continue
            col = inner.attrib.get("fill", "none")
            if col == "none":
                continue
            if "silkscreen" in lid:
                colors[f"User.{user_idx}"] = col
                user_idx += 1
    return colors


def parse_pcb_geometry(pcb_path: str) -> tuple[list[tuple[str, list[tuple[float, float]]]], list[tuple[float, float, float, float]]]:
    """Extract User.* gr_poly polygons and Edge.Cuts gr_line segments from a .kicad_pcb file."""
    text = open(pcb_path, "r", encoding="utf-8").read()
    polys: list[tuple[str, list[tuple[float, float]]]] = []
    for b in text.split("(gr_poly")[1:]:
        m_pts = re.search(r"\(pts\s+(.*?)\)\s*\(stroke", b, re.S)
        m_lay = re.search(r'\(layer "([^"]+)"\)', b)
        if not m_pts or not m_lay:
            continue
        lay = m_lay.group(1)
        if not lay.startswith("User."):
            continue
        xy = [(float(x), float(y)) for x, y in re.findall(r"\(xy ([-\d.]+) ([-\d.]+)\)", m_pts.group(1))]
        if len(xy) >= 3:
            polys.append((lay, xy))

    edge_lines: list[tuple[float, float, float, float]] = []
    for m in re.finditer(
        r"\(gr_line\s+\(start ([-\d.]+) ([-\d.]+)\)\s+\(end ([-\d.]+) ([-\d.]+)\).*?\(layer \"Edge\.Cuts\"\)",
        text,
        re.S,
    ):
        edge_lines.append((float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    return polys, edge_lines


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def find_board_bbox(img: Image.Image) -> tuple[int, int, int, int]:
    """Find tight pixel bounding box (x0, y0, x1, y1) of the rendered PCB inside an orthographic KiBot PNG."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    px = rgb.load()

    # Sample background color from the far left/right border of each row (handles linear gradient backgrounds)
    x0, y0, x1, y1 = w, h, -1, -1
    for y in range(h):
        # Ignore 1px black viewport frame some KiCad builds add
        bx = 3 if (px[0, y][0] + px[0, y][1] + px[0, y][2] < 15) else 0
        br, bg, bb = px[bx, y]
        for x in range(bx, w - bx):
            r, g, b = px[x, y]
            # Ignore pure black 1px frame at edges
            if (x < 3 or x >= w - 3 or y < 3 or y >= h - 3) and (r + g + b < 15):
                continue
            if abs(r - br) + abs(g - bg) + abs(b - bb) > 36:
                if x < x0:
                    x0 = x
                if x > x1:
                    x1 = x
                if y < y0:
                    y0 = y
                if y > y1:
                    y1 = y
    if x1 <= x0 or y1 <= y0:
        raise RuntimeError("Could not detect PCB bounding box in KiBot render")
    return (x0, y0, x1, y1)


def composite_bunny(bunny_name: str, render_path: str, pcb_path: str) -> bool:
    if not (os.path.exists(render_path) and os.path.exists(pcb_path)):
        return False

    polys, edge_lines = parse_pcb_geometry(pcb_path)
    user_polys = [(lay, pts) for lay, pts in polys if lay.startswith("User.")]
    if not user_polys or not edge_lines:
        return False

    colors = load_bunny_user_colors(bunny_name)

    # Exact Edge.Cuts bounding box in mm
    exs = [x for seg in edge_lines for x in (seg[0], seg[2])]
    eys = [y for seg in edge_lines for y in (seg[1], seg[3])]
    mm_x0, mm_x1 = min(exs), max(exs)
    mm_y0, mm_y1 = min(eys), max(eys)
    mm_w, mm_h = mm_x1 - mm_x0, mm_y1 - mm_y0
    if mm_w <= 0 or mm_h <= 0:
        return False

    base_img = Image.open(render_path).convert("RGBA")
    rw, rh = base_img.size

    # Find PCB pixel bbox in the real KiCad 8 render
    bx0, by0, bx1, by1 = find_board_bbox(base_img)
    bw = bx1 - bx0 + 1
    bh = by1 - by0 + 1

    # Map mm -> pixels using uniform orthographic scale centered in the detected board box
    scale = min(bw / mm_w, bh / mm_h)
    ox = bx0 + (bw - mm_w * scale) / 2.0
    oy = by0 + (bh - mm_h * scale) / 2.0

    # 2x supersampled overlay for crisp anti-aliased multicolor silkscreen curves
    ss = 2
    overlay = Image.new("RGBA", (rw * ss, rh * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    layer_order = ["User.1", "User.2", "User.3", "User.4", "User.5"]
    by_layer: dict[str, list[list[tuple[float, float]]]] = {}
    for lay, pts in user_polys:
        by_layer.setdefault(lay, []).append(pts)

    drawn_count = 0
    for lay in layer_order:
        if lay not in by_layer or lay not in colors:
            continue
        cr, cg, cb = hex_to_rgb(colors[lay])
        for pts in by_layer[lay]:
            if len(pts) < 3:
                continue
            spts = [((ox + (x - mm_x0) * scale) * ss, (oy + (y - mm_y0) * scale) * ss) for x, y in pts]
            draw.polygon(spts, fill=(cr, cg, cb, 255))
            drawn_count += 1

    if drawn_count == 0:
        return False

    overlay_1x = overlay.resize((rw, rh), Image.Resampling.LANCZOS)

    # Blend gently with underlying KiCad 3D luminance so UV-printed inks inherit realistic 3D shading
    # and never overwrite dark background outside the board cutout.
    base_px = base_img.load()
    ov_px = overlay_1x.load()
    for y in range(rh):
        for x in range(rw):
            or_, og_, ob_, oa = ov_px[x, y]
            if oa == 0:
                continue
            br, bg, bb, ba = base_px[x, y]
            # Preserve subtle KiCad 3D shading: keep ~92% ink color modulated by local brightness
            lum = (0.299 * br + 0.587 * bg + 0.114 * bb) / 255.0
            shade = min(1.06, max(0.72, 0.78 + 0.28 * lum))
            tr = min(255, int(round(or_ * shade)))
            tg = min(255, int(round(og_ * shade)))
            tb = min(255, int(round(ob_ * shade)))
            a = oa / 255.0
            base_px[x, y] = (
                int(round(br * (1.0 - a) + tr * a)),
                int(round(bg * (1.0 - a) + tg * a)),
                int(round(bb * (1.0 - a) + tb * a)),
                255,
            )

    base_img.convert("RGB").save(render_path, format="PNG")
    print(f"Composited {drawn_count} multicolor silkscreen polygons onto {render_path} (bbox={bx0},{by0}..{bx1},{by1})")
    return True


def main() -> None:
    renders_root = sys.argv[1] if len(sys.argv) > 1 else "KiCad/kibot-renders"
    count = 0
    for d in sorted(glob.glob(os.path.join(renders_root, "bunny-*"))):
        name = os.path.basename(d)
        top_png = os.path.join(d, f"{name}-top.png")
        pcb_path = os.path.join("KiCad", name, f"{name}.kicad_pcb")
        if composite_bunny(name, top_png, pcb_path):
            count += 1
    print(f"Done. Composited multicolor silkscreen on {count} bunny render(s).")


if __name__ == "__main__":
    main()

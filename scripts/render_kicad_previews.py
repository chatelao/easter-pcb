#!/usr/bin/env python3
"""Render color-accurate PNG & SVG previews directly from each KiCad .kicad_pcb file.

Outputs:
  KiCad/previews/<bunny-name>.svg
  KiCad/previews/<bunny-name>.png

Also validates JSON (.kicad_pro) and balanced S-expressions (.kicad_sch, .kicad_pcb).
"""

import glob
import json
import os
import re
import xml.etree.ElementTree as ET

import cairosvg

SVG_NS = "http://www.w3.org/2000/svg"
INK_NS = "http://www.inkscape.org/namespaces/inkscape"

# Per-bunny soldermask + artwork palette derived from the matching SVG layers
DEFAULT_COLORS = {
    "Eco1.User": "#1e2a22",
    "F.Cu": "#d4b26a",
    "F.Mask": "#d4b26a",
    "F.SilkS": "#f0f2f4",
    "User.1": "#6e9858",
    "User.2": "#6daed0",
    "User.3": "#de8676",
    "User.4": "#ebd056",
    "User.5": "#3d3528",
}

EDGE_COLORS = {
    "bunny-side-purple-gold": "#ffdd55",
    "bunny-side-yellow-chicks": "#222222",
}


def load_bunny_layer_colors(bunny_name: str) -> dict[str, str]:
    """Read exact layer colors from SVG/<bunny-name>.svg and map them to KiCad layers."""
    svg_path = f"SVG/{bunny_name}.svg"
    colors = dict(DEFAULT_COLORS)
    if not os.path.exists(svg_path):
        return colors

    tree = ET.parse(svg_path)
    root = tree.getroot()
    next_user = 1

    for g in root:
        if g.tag != f"{{{SVG_NS}}}g" or g.attrib.get(f"{{{INK_NS}}}groupmode") != "layer":
            continue
        lid = g.attrib.get("id", "").removeprefix("layer-")
        inner = next((c for c in g if c.tag == f"{{{SVG_NS}}}g"), None)
        if inner is None:
            continue
        col = inner.attrib.get("fill", "none")
        if col == "none":
            col = inner.attrib.get("stroke", "#00e5ff")

        if lid.startswith("soldermask-"):
            colors["Eco1.User"] = col
        elif lid == "copper-under-mask":
            colors["F.Cu"] = col
        elif lid == "copper-gold":
            colors["F.Cu"] = col
            colors["F.Mask"] = col
        elif lid == "fr4-exposed":
            colors["F.Mask"] = col
        elif lid in ("silkscreen-white", "silkscreen-black"):
            colors["F.SilkS"] = col
        elif lid.startswith("silkscreen-"):
            colors[f"User.{next_user}"] = col
            next_user += 1
        elif lid == "edge-cuts":
            colors["Edge.Cuts"] = col

    return colors


def validate_sexpr(path: str, expected_root: str) -> str:
    text = open(path, "r", encoding="utf-8").read()
    depth = 0
    in_str = False
    esc = False
    for ch in text:
        if esc:
            esc = False
            continue
        if in_str:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"{path}: negative paren depth")
    if in_str:
        raise ValueError(f"{path}: unterminated string")
    if depth != 0:
        raise ValueError(f"{path}: unbalanced parentheses (depth={depth})")
    if not text.lstrip().startswith(f"({expected_root} "):
        raise ValueError(f"{path}: missing expected root ({expected_root})")
    return text


def render_pcb(bunny_name: str, out_dir: str = "KiCad/previews", width_px: int = 750) -> tuple[str, str]:
    bdir = f"KiCad/{bunny_name}"
    pro_path = f"{bdir}/{bunny_name}.kicad_pro"
    sch_path = f"{bdir}/{bunny_name}.kicad_sch"
    pcb_path = f"{bdir}/{bunny_name}.kicad_pcb"

    # Validate project files
    pro = json.load(open(pro_path, "r", encoding="utf-8"))
    assert pro["meta"]["filename"] == f"{bunny_name}.kicad_pro"
    validate_sexpr(sch_path, "kicad_sch")
    pcb_text = validate_sexpr(pcb_path, "kicad_pcb")

    colors = load_bunny_layer_colors(bunny_name)
    edge_color = colors.get("Edge.Cuts", EDGE_COLORS.get(bunny_name, "#00e5ff"))

    # Parse every gr_poly block reliably
    blocks = pcb_text.split("(gr_poly")[1:]
    by_layer: dict[str, list[str]] = {}
    all_x: list[float] = []
    all_y: list[float] = []

    for b in blocks:
        m_pts = re.search(r"\(pts\s+(.*?)\)\s*\(stroke", b, re.S)
        m_lay = re.search(r'\(layer "([^"]+)"\)', b)
        if not m_pts or not m_lay:
            continue
        xy = re.findall(r"\(xy ([-\d.]+) ([-\d.]+)\)", m_pts.group(1))
        if not xy:
            continue
        lay = m_lay.group(1)
        d = "M " + " L ".join(f"{x} {y}" for x, y in xy) + " Z"
        by_layer.setdefault(lay, []).append(d)
        if lay == "Eco1.User":
            for x, y in xy:
                all_x.append(float(x))
                all_y.append(float(y))

    lines = re.findall(
        r'\(gr_line \(start ([-\d.]+) ([-\d.]+)\) \(end ([-\d.]+) ([-\d.]+)\).*?\(layer "([^"]+)"\)',
        pcb_text,
        re.S,
    )
    edge_segs = []
    for x1, y1, x2, y2, lay in lines:
        if lay == "Edge.Cuts":
            edge_segs.append(f"M {x1} {y1} L {x2} {y2}")
            all_x.extend([float(x1), float(x2)])
            all_y.extend([float(y1), float(y2)])

    # Tight padded viewBox around the board geometry
    if all_x and all_y:
        pad = 3.5
        vx = min(all_x) - pad
        vy = min(all_y) - pad
        vw = (max(all_x) - min(all_x)) + 2 * pad
        vh = (max(all_y) - min(all_y)) + 2 * pad
    else:
        vx, vy, vw, vh = 64, 56, 72, 88

    # Keep consistent 3:4 portrait aspect ratio for clean side-by-side comparison
    target_ratio = 3.0 / 4.0
    cur_ratio = vw / vh
    if cur_ratio < target_ratio:
        new_vw = vh * target_ratio
        vx -= (new_vw - vw) / 2.0
        vw = new_vw
    else:
        new_vh = vw / target_ratio
        vy -= (new_vh - vh) / 2.0
        vh = new_vh

    height_px = int(round(width_px / target_ratio))

    # Draw copper-under-mask / exposed-FR4 / ENIG gold / silkscreen / User layers in realistic stack order
    # Note: for boards with BOTH fr4-exposed and copper-gold, F.Mask has FR4 windows too — draw F.Cu beneath F.Mask
    # for purple-gold (relief) and white-gold / yellow-chicks.
    if bunny_name in ("bunny-front-white-gold", "bunny-side-yellow-chicks"):
        # For white-gold & yellow-chicks, F.Mask contains both FR4 windows and copper-gold openings.
        # Drawing F.Mask first (FR4 tint) then F.Cu (gold) preserves exact visual contrast!
        order = ["Eco1.User", "F.Mask", "F.Cu", "F.SilkS", "User.1", "User.2", "User.3", "User.4", "User.5"]
    else:
        order = ["Eco1.User", "F.Cu", "F.Mask", "F.SilkS", "User.1", "User.2", "User.3", "User.4", "User.5"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vx:.2f} {vy:.2f} {vw:.2f} {vh:.2f}" width="{width_px}" height="{height_px}">',
        f'  <title>{bunny_name} — Rendered KiCad PCB</title>',
        f'  <rect x="{vx:.2f}" y="{vy:.2f}" width="{vw:.2f}" height="{vh:.2f}" fill="#1a2026"/>',
    ]

    for lay in order:
        if lay in by_layer and lay in colors:
            col = colors[lay]
            d_all = " ".join(by_layer[lay])
            parts.append(f'  <path d="{d_all}" fill="{col}" fill-rule="nonzero" stroke="none"/>')

    if edge_segs:
        parts.append(
            f'  <path d="{" ".join(edge_segs)}" fill="none" stroke="{edge_color}" stroke-width="0.22" stroke-linejoin="round"/>'
        )
    parts.append("</svg>")

    os.makedirs(out_dir, exist_ok=True)
    svg_out = os.path.join(out_dir, f"{bunny_name}.svg")
    png_out = os.path.join(out_dir, f"{bunny_name}.png")
    svg_bytes = "\n".join(parts).encode("utf-8")
    with open(svg_out, "wb") as fh:
        fh.write(svg_bytes)
    cairosvg.svg2png(bytestring=svg_bytes, write_to=png_out, output_width=width_px, output_height=height_px)
    print(f"Rendered {png_out} ({os.path.getsize(png_out)/1024:.1f} KB, {len(blocks)} polys, {len(edge_segs)} edge lines)")
    return svg_out, png_out


def main() -> None:
    bdirs = sorted(glob.glob("KiCad/bunny-*"))
    if not bdirs:
        raise SystemExit("No KiCad/bunny-* directories found.")
    for bdir in bdirs:
        render_pcb(os.path.basename(bdir))


if __name__ == "__main__":
    main()

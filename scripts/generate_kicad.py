#!/usr/bin/env python3
"""Generate KiCad 7/8/9 projects (.kicad_pro, .kicad_sch, .kicad_pcb) for each Easter bunny SVG.

Each bunny gets its own self-contained folder:
  KiCad/<bunny-name>/
    <bunny-name>.kicad_pro
    <bunny-name>.kicad_sch
    <bunny-name>.kicad_pcb

Layer mapping from SVG/layers/<bunny-name>/*.svg to KiCad PCB layers:
  - edge-cuts          -> Edge.Cuts (closed gr_line loops)
  - copper-gold        -> F.Cu + F.Mask (exposed ENIG gold copper)
  - copper-under-mask  -> F.Cu (raised relief copper under soldermask)
  - fr4-exposed        -> F.Mask (exposed FR4 substrate window)
  - silkscreen-white / silkscreen-black -> F.SilkS
  - additional UV-print silkscreen colors -> User.1..User.5 (labeled in layers table)
"""

import glob
import json
import math
import os
import re
import uuid
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import Polygon, MultiPolygon, LinearRing
from shapely.ops import unary_union
from svgpathtools import parse_path

SVG_NS = "http://www.w3.org/2000/svg"
INK_NS = "http://www.inkscape.org/namespaces/inkscape"

# Target board height in millimeters (ornament size)
TARGET_HEIGHT_MM = 80.0
BOARD_CENTER_X = 100.0
BOARD_CENTER_Y = 100.0


def det_uuid(seed: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chatelao/easter-pcb/{seed}"))


def parse_potrace_transform(tf_str: str):
    """Parse potrace SVG transform like: translate(0.000000,2000.000000) scale(0.100000,-0.100000)"""
    tx, ty = 0.0, 0.0
    sx, sy = 1.0, 1.0
    m_t = re.search(r"translate\(\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*\)", tf_str)
    if m_t:
        tx, ty = float(m_t.group(1)), float(m_t.group(2))
    m_s = re.search(r"scale\(\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*\)", tf_str)
    if m_s:
        sx, sy = float(m_s.group(1)), float(m_s.group(2))
    return tx, ty, sx, sy


def sample_continuous_subpath(subpath, tx, ty, sx, sy, seg_len_px: float = 4.0) -> list[tuple[float, float]]:
    """Sample a continuous svgpathtools Path into a list of (x, y) pixel coordinates."""
    pts = []
    for seg in subpath:
        try:
            length = seg.length()
        except Exception:
            length = 0.0
        px_len = length * max(abs(sx), abs(sy))
        if seg.__class__.__name__ == "Line":
            n = 1
        else:
            n = max(2, min(14, int(math.ceil(px_len / seg_len_px))))
        for i in range(n):
            t = i / n
            z = seg.point(t)
            x = z.real * sx + tx
            y = z.imag * sy + ty
            pts.append((x, y))
    if len(pts) < 3:
        return []
    return pts


def extract_evenodd_polygons(svg_path: str, min_area_px: float = 4.0, simplify_tol_px: float = 0.7):
    """Parse a single-layer SVG file into a list of (outer_ring_pts, [hole_ring_pts, ...]) in pixel coords."""
    tree = ET.parse(svg_path)
    root = tree.getroot()

    # Find inner <g transform="..."> containing <path>
    rings = []
    for g in root.iter(f"{{{SVG_NS}}}g"):
        tf_str = g.attrib.get("transform", "")
        if not tf_str and not any(c.tag == f"{{{SVG_NS}}}path" for c in g):
            continue
        tx, ty, sx, sy = parse_potrace_transform(tf_str)
        for p in g.findall(f"{{{SVG_NS}}}path"):
            d_str = p.attrib.get("d", "")
            if not d_str.strip():
                continue
            try:
                full_path = parse_path(d_str)
                subpaths = full_path.continuous_subpaths()
            except Exception:
                continue
            for sp in subpaths:
                pts = sample_continuous_subpath(sp, tx, ty, sx, sy)
                if len(pts) < 3:
                    continue
                try:
                    poly = Polygon(pts)
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    if poly.is_empty:
                        continue
                    geoms = list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]
                    for gm in geoms:
                        if isinstance(gm, Polygon) and gm.area >= min_area_px:
                            rings.append((gm.area, gm))
                except Exception:
                    continue

    if not rings:
        return []

    # Build even-odd hierarchy: sort rings by area descending, check point-in-polygon parity
    rings.sort(key=lambda t: t[0], reverse=True)
    # Track parent index and depth
    depths = [0] * len(rings)
    parents = [-1] * len(rings)
    for i in range(len(rings)):
        rep = rings[i][1].representative_point()
        for j in range(i - 1, -1, -1):
            if rings[j][0] <= rings[i][0]:
                continue
            if rings[j][1].contains(rep):
                parents[i] = j
                depths[i] = depths[j] + 1
                break

    # Even depth = filled exterior; odd depth = hole inside its parent exterior
    exteriors = {}
    for i, (_, gm) in enumerate(rings):
        simp = gm.simplify(simplify_tol_px, preserve_topology=True)
        if simp.is_empty:
            continue
        if isinstance(simp, MultiPolygon):
            simp = max(simp.geoms, key=lambda g: g.area)
        if not isinstance(simp, Polygon) or simp.area < min_area_px:
            continue
        if depths[i] % 2 == 0:
            exteriors[i] = (list(simp.exterior.coords)[:-1], [])
        else:
            p_idx = parents[i]
            if p_idx in exteriors:
                exteriors[p_idx][1].append(list(simp.exterior.coords)[:-1])

    return list(exteriors.values())


def bridge_holes_into_simple_poly(outer_pts, hole_rings):
    """Connect interior hole rings to outer shell with hairline slits so KiCad gr_poly renders holes cleanly."""
    if not hole_rings:
        return outer_pts

    # Ensure outer ring is CCW and holes are CW for clean bridge orientation
    def signed_area(pts):
        s = 0.0
        n = len(pts)
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            s += (x1 * y2 - x2 * y1)
        return 0.5 * s

    shell = list(outer_pts)
    if signed_area(shell) < 0:
        shell.reverse()

    holes = []
    for hr in hole_rings:
        h = list(hr)
        if len(h) < 3:
            continue
        if signed_area(h) > 0:
            h.reverse()
        # Sort holes by rightmost X coordinate descending (standard ear-cut keyhole heuristic)
        max_x_idx = max(range(len(h)), key=lambda k: h[k][0])
        holes.append((h[max_x_idx][0], h, max_x_idx))

    holes.sort(key=lambda t: t[0], reverse=True)

    for _, hole, h_idx in holes:
        hx, hy = hole[h_idx]
        # Find nearest vertex on current shell
        best_s_idx = min(
            range(len(shell)),
            key=lambda k: (shell[k][0] - hx) ** 2 + (shell[k][1] - hy) ** 2,
        )
        # Splice hole into shell: shell[:best+1] + hole[h_idx:] + hole[:h_idx+1] + shell[best:]
        rotated_hole = hole[h_idx:] + hole[:h_idx]
        shell = (
            shell[: best_s_idx + 1]
            + rotated_hole
            + [hole[h_idx]]
            + [shell[best_s_idx]]
            + shell[best_s_idx + 1 :]
        )
    return shell


def compute_board_transform(edge_polys):
    """Return (cx_px, cy_px, scale_mm_per_px, width_mm, height_mm) to center board at (100, 100) mm."""
    all_x, all_y = [], []
    for outer, _ in edge_polys:
        for x, y in outer:
            all_x.append(x)
            all_y.append(y)
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    bw = max_x - min_x
    bh = max_y - min_y
    scale = TARGET_HEIGHT_MM / bh
    return (min_x + max_x) / 2.0, (min_y + max_y) / 2.0, scale, bw * scale, bh * scale


def to_mm(pt, cx, cy, scale):
    x = BOARD_CENTER_X + (pt[0] - cx) * scale
    y = BOARD_CENTER_Y + (pt[1] - cy) * scale
    return round(x, 3), round(y, 3)


def format_gr_poly(pts_mm, layer_name: str, seed: str, stroke_width: float = 0.0) -> str:
    xy_str = " ".join(f"(xy {x:.3f} {y:.3f})" for x, y in pts_mm)
    return (
        f"  (gr_poly\n"
        f"    (pts {xy_str})\n"
        f"    (stroke (width {stroke_width}) (type solid))\n"
        f"    (fill solid)\n"
        f"    (layer \"{layer_name}\")\n"
        f"    (tstamp {det_uuid(seed)})\n"
        f"  )"
    )


def format_gr_lines_loop(pts_mm, layer_name: str, seed_prefix: str, width: float = 0.15) -> list[str]:
    lines = []
    n = len(pts_mm)
    for i in range(n):
        x1, y1 = pts_mm[i]
        x2, y2 = pts_mm[(i + 1) % n]
        if abs(x1 - x2) < 1e-4 and abs(y1 - y2) < 1e-4:
            continue
        lines.append(
            f"  (gr_line (start {x1:.3f} {y1:.3f}) (end {x2:.3f} {y2:.3f})\n"
            f"    (stroke (width {width}) (type solid)) (layer \"{layer_name}\") (tstamp {det_uuid(f'{seed_prefix}-{i}')}))"
        )
    return lines


def build_kicad_pro(bunny_name: str) -> str:
    pro = {
        "board": {
            "design_settings": {
                "defaults": {
                    "board_outline_line_width": 0.15,
                    "silk_line_width": 0.12,
                }
            },
            "layer_presets": [],
        },
        "meta": {
            "filename": f"{bunny_name}.kicad_pro",
            "version": 1,
        },
        "net_settings": {
            "classes": [
                {
                    "name": "Default",
                    "clearance": 0.2,
                    "track_width": 0.25,
                    "via_diameter": 0.6,
                    "via_drill": 0.3,
                }
            ]
        },
        "schematic": {
            "drawing": {
                "default_line_thickness": 6.0,
                "default_text_size": 50.0,
            }
        },
        "text_variables": {
            "PROJECT": "easter-pcb",
            "BUNNY": bunny_name,
        },
    }
    return json.dumps(pro, indent=2) + "\n"


def build_kicad_sch(bunny_name: str, title: str, layer_notes: list[str], w_mm: float, h_mm: float) -> str:
    """Build a valid KiCad 7/8/9 schematic documenting the PCB art board and its hanging mounting hole."""
    root_uuid = det_uuid(f"sch-root/{bunny_name}")
    sym_uuid = det_uuid(f"sch-h1/{bunny_name}")
    pwr_uuid = det_uuid(f"sch-tp1/{bunny_name}")

    notes_lines = [
        f"Easter PCB Bunny: {title}",
        f"Board Size: ~{w_mm:.1f} mm x {h_mm:.1f} mm (1.6 mm FR4, ENIG finish)",
        f"Source Repo: https://github.com/chatelao/easter-pcb",
        "",
        "PCB Layer Stack Mapping:",
    ] + [f"  - {n}" for n in layer_notes]
    notes_text = "\\n".join(notes_lines).replace('"', '\\"')

    sch = f"""(kicad_sch (version 20230121) (generator eeschema)

  (uuid {root_uuid})

  (paper "A4")

  (title_block
    (title "{title} — Easter PCB Bunny")
    (date "2026-12-25")
    (rev "1.0")
    (company "easter-pcb")
    (comment 1 "Decorative PCB ornament with multi-layer vector artwork")
    (comment 2 "Generated from SVG/layers/{bunny_name}/")
  )

  (lib_symbols
    (symbol "Mechanical:MountingHole" (pin_names (offset 1.016)) (in_bom no) (on_board yes)
      (property "Reference" "H" (at 0 5.08 0)
        (effects (font (size 1.27 1.27)))
      )
      (property "Value" "MountingHole" (at 0 3.175 0)
        (effects (font (size 1.27 1.27)))
      )
      (property "Footprint" "MountingHole:MountingHole_3.2mm_M3" (at 0 0 0)
        (effects (font (size 1.27 1.27)) hide)
      )
      (property "Datasheet" "~" (at 0 0 0)
        (effects (font (size 1.27 1.27)) hide)
      )
      (symbol "MountingHole_0_1"
        (circle (center 0 0) (radius 1.27)
          (stroke (width 1.27) (type default))
          (fill (type none))
        )
      )
    )
    (symbol "Connector:TestPoint" (pin_names (offset 0.762) hide) (in_bom no) (on_board yes)
      (property "Reference" "TP" (at 0 3.175 0)
        (effects (font (size 1.27 1.27)))
      )
      (property "Value" "TestPoint" (at 0 1.27 0)
        (effects (font (size 1.27 1.27)))
      )
      (property "Footprint" "" (at 0 0 0)
        (effects (font (size 1.27 1.27)) hide)
      )
      (property "Datasheet" "~" (at 0 0 0)
        (effects (font (size 1.27 1.27)) hide)
      )
      (symbol "TestPoint_0_1"
        (circle (center 0 0) (radius 0.762)
          (stroke (width 0.254) (type default))
          (fill (type none))
        )
      )
      (symbol "TestPoint_1_1"
        (pin passive line (at 0 -2.54 90) (length 1.778)
          (name "1" (effects (font (size 1.27 1.27))))
          (number "1" (effects (font (size 1.27 1.27))))
        )
      )
    )
  )

  (text "{notes_text}" (at 38.1 50.8 0)
    (effects (font (size 2.0 2.0)) (justify left top))
    (uuid {det_uuid(f'sch-note/{bunny_name}')})
  )

  (symbol (lib_id "Mechanical:MountingHole") (at 76.2 127 0) (unit 1)
    (in_bom no) (on_board yes) (dnp no)
    (uuid {sym_uuid})
    (property "Reference" "H1" (at 76.2 121.92 0)
      (effects (font (size 1.27 1.27)))
    )
    (property "Value" "Hanging_Hole" (at 76.2 132.08 0)
      (effects (font (size 1.27 1.27)))
    )
    (property "Footprint" "" (at 76.2 127 0)
      (effects (font (size 1.27 1.27)) hide)
    )
    (property "Datasheet" "~" (at 76.2 127 0)
      (effects (font (size 1.27 1.27)) hide)
    )
  )

  (symbol (lib_id "Connector:TestPoint") (at 114.3 127 0) (unit 1)
    (in_bom no) (on_board yes) (dnp no)
    (uuid {pwr_uuid})
    (property "Reference" "TP1" (at 114.3 121.92 0)
      (effects (font (size 1.27 1.27)))
    )
    (property "Value" "Artwork_Anchor" (at 114.3 132.08 0)
      (effects (font (size 1.27 1.27)))
    )
    (property "Footprint" "" (at 114.3 127 0)
      (effects (font (size 1.27 1.27)) hide)
    )
    (property "Datasheet" "~" (at 114.3 127 0)
      (effects (font (size 1.27 1.27)) hide)
    )
    (pin "1" (uuid {det_uuid(f'sch-tp1-pin/{bunny_name}')}))
  )

  (sheet_instances
    (path "/" (page "1"))
  )
)
"""
    return sch


def assign_kicad_layers(layer_entries: list[dict]) -> tuple[list[tuple[dict, list[str]]], list[str], dict]:
    """
    Map each SVG layer postfix to one or more KiCad PCB layers.
    Returns (mappings, note_lines, user_layer_aliases).
    """
    mappings = []
    notes = []
    user_aliases = {}
    next_user = 1

    for le in layer_entries:
        lid = le["id"]
        label = le["label"]
        if lid == "edge-cuts":
            k_layers = ["Edge.Cuts"]
            notes.append(f"Edge.Cuts  ← {label} (board outline & cutouts)")
        elif lid.startswith("soldermask-"):
            # Reference outline of full soldermask on Eco1.User (optional fab reference)
            k_layers = ["Eco1.User"]
            notes.append(f"Eco1.User  ← {label} (soldermask body reference)")
        elif lid == "copper-gold":
            k_layers = ["F.Cu", "F.Mask"]
            notes.append(f"F.Cu + F.Mask ← {label} (exposed ENIG gold copper)")
        elif lid == "copper-under-mask":
            k_layers = ["F.Cu"]
            notes.append(f"F.Cu       ← {label} (raised relief copper under mask)")
        elif lid == "fr4-exposed":
            k_layers = ["F.Mask"]
            notes.append(f"F.Mask     ← {label} (exposed FR4 substrate window)")
        elif lid in ("silkscreen-white", "silkscreen-black"):
            k_layers = ["F.SilkS"]
            notes.append(f"F.SilkS    ← {label}")
        elif lid.startswith("silkscreen-"):
            u_name = f"User.{next_user}"
            short = lid.replace("silkscreen-", "").title()
            user_aliases[u_name] = f"Silk.{short}"
            next_user += 1
            k_layers = [u_name]
            notes.append(f"{u_name} (Silk.{short}) ← {label}")
        else:
            k_layers = ["Eco2.User"]
            notes.append(f"Eco2.User  ← {label}")
        mappings.append((le, k_layers))

    return mappings, notes, user_aliases


def build_bunny_kicad(bunny_name: str, out_root: str = "KiCad") -> dict:
    svg_path = f"SVG/{bunny_name}.svg"
    tree = ET.parse(svg_path)
    root = tree.getroot()

    layer_entries = []
    for g in root:
        if g.tag == f"{{{SVG_NS}}}g" and g.attrib.get(f"{{{INK_NS}}}groupmode") == "layer":
            lid = g.attrib.get("id", "").removeprefix("layer-")
            label = g.attrib.get(f"{{{INK_NS}}}label", lid)
            lpath = f"SVG/layers/{bunny_name}/{bunny_name}__{lid}.svg"
            if os.path.exists(lpath):
                layer_entries.append({"id": lid, "label": label, "path": lpath})

    # Compute scale & centering from edge-cuts silhouette
    edge_entry = next(le for le in layer_entries if le["id"] == "edge-cuts")
    edge_tol = 0.65
    edge_polys = extract_evenodd_polygons(edge_entry["path"], min_area_px=150.0, simplify_tol_px=edge_tol)
    cx, cy, scale, w_mm, h_mm = compute_board_transform(edge_polys)

    mappings, notes, user_aliases = assign_kicad_layers(layer_entries)

    # Generate geometry primitives
    gfx_blocks = []
    poly_count = 0
    line_count = 0

    for le, k_layers in mappings:
        lid = le["id"]
        if lid == "edge-cuts":
            # Emit outer contour and interior cutouts as closed gr_line loops on Edge.Cuts
            for p_idx, (outer, holes) in enumerate(edge_polys):
                outer_mm = [to_mm(pt, cx, cy, scale) for pt in outer]
                lines = format_gr_lines_loop(outer_mm, "Edge.Cuts", f"{bunny_name}/edge-o-{p_idx}", width=0.15)
                gfx_blocks.extend(lines)
                line_count += len(lines)
                for h_idx, hole in enumerate(holes):
                    hole_mm = [to_mm(pt, cx, cy, scale) for pt in hole]
                    hlines = format_gr_lines_loop(hole_mm, "Edge.Cuts", f"{bunny_name}/edge-h-{p_idx}-{h_idx}", width=0.15)
                    gfx_blocks.extend(hlines)
                    line_count += len(hlines)
            continue

        # Artwork layers: tight tolerance for silky-smooth curves across all refined bunnies
        min_area = 10.0 if lid != "soldermask" else 200.0
        tol = 0.55
        polys = extract_evenodd_polygons(le["path"], min_area_px=min_area, simplify_tol_px=tol)

        is_double_sided = bunny_name in ("bunny-front-black-gold", "bunny-side-purple-gold")
        is_symmetric_back = (bunny_name == "bunny-front-black-gold")
        back_layer_map = {"F.Cu": "B.Cu", "F.Mask": "B.Mask", "F.SilkS": "B.SilkS"}

        for p_idx, (outer, holes) in enumerate(polys):
            merged_pts = bridge_holes_into_simple_poly(outer, holes)
            pts_mm = [to_mm(pt, cx, cy, scale) for pt in merged_pts]
            if len(pts_mm) < 3:
                continue
            pts_mm_back = (
                [(2.0 * BOARD_CENTER_X - x, y) for x, y in pts_mm] if is_symmetric_back else pts_mm
            ) if is_double_sided else None
            for kl in k_layers:
                gfx_blocks.append(format_gr_poly(pts_mm, kl, f"{bunny_name}/{lid}/{kl}/{p_idx}", stroke_width=0.0))
                poly_count += 1
                if is_double_sided and kl in back_layer_map:
                    bkl = back_layer_map[kl]
                    gfx_blocks.append(format_gr_poly(pts_mm_back, bkl, f"{bunny_name}/{lid}/{bkl}/{p_idx}", stroke_width=0.0))
                    poly_count += 1

    # Add neat credit label on B.SilkS (mirrored for bottom side) unless board is double-sided artwork
    title = bunny_name.replace("bunny-", "").replace("-", " ").title()
    if bunny_name not in ("bunny-front-black-gold", "bunny-side-purple-gold"):
        gfx_blocks.append(
            f'  (gr_text "easter-pcb\\n{bunny_name}" (at {BOARD_CENTER_X:.2f} {BOARD_CENTER_Y + h_mm * 0.12:.2f} 0)'
            f' (layer "B.SilkS") (tstamp {det_uuid(f"back-text/{bunny_name}")})\n'
            f'    (effects (font (size 1.5 1.5) (thickness 0.25)) (justify mirror))\n'
            f'  )'
        )

    def user_layer_line(idx: int) -> str:
        uname = f"User.{idx}"
        alias = user_aliases.get(uname)
        if alias:
            return f'    ({38 + idx} "{uname}" user "{alias}")'
        return f'    ({38 + idx} "{uname}" user)'

    layers_block = "\n".join([
        '    (0 "F.Cu" signal)',
        '    (31 "B.Cu" signal)',
        '    (32 "B.Adhes" user "B.Adhesive")',
        '    (33 "F.Adhes" user "F.Adhesive")',
        '    (34 "B.Paste" user)',
        '    (35 "F.Paste" user)',
        '    (36 "B.SilkS" user "B.Silkscreen")',
        '    (37 "F.SilkS" user "F.Silkscreen")',
        '    (38 "B.Mask" user)',
        '    (39 "F.Mask" user)',
        '    (40 "Dwgs.User" user "User.Drawings")',
        '    (41 "Cmts.User" user "User.Comments")',
        '    (42 "Eco1.User" user "User.Eco1")',
        '    (43 "Eco2.User" user "User.Eco2")',
        '    (44 "Edge.Cuts" user)',
        '    (45 "Margin" user)',
        '    (46 "B.CrtYd" user "B.Courtyard")',
        '    (47 "F.CrtYd" user "F.Courtyard")',
        '    (48 "B.Fab" user)',
        '    (49 "F.Fab" user)',
    ] + [
        f'    ({49 + i} "User.{i}" user "{user_aliases[f"User.{i}"]}")'
        if f"User.{i}" in user_aliases
        else f'    ({49 + i} "User.{i}" user)'
        for i in range(1, 6)
    ])

    stackup_block = ""
    if bunny_name == "bunny-front-black-gold":
        stackup_block = """    (stackup
      (layer "F.SilkS" (type "Top Silk Screen") (color "#e8ebee"))
      (layer "F.Paste" (type "Top Solder Paste"))
      (layer "F.Mask" (type "Top Solder Mask") (color "#0c0c10cc") (thickness 0.01))
      (layer "F.Cu" (type "copper") (thickness 0.07))
      (layer "dielectric 1" (type "core") (thickness 1.46) (material "FR4") (epsilon_r 4.5) (loss_tangent 0.02))
      (layer "B.Cu" (type "copper") (thickness 0.07))
      (layer "B.Mask" (type "Bottom Solder Mask") (color "#0c0c10cc") (thickness 0.01))
      (layer "B.Paste" (type "Bottom Solder Paste"))
      (layer "B.SilkS" (type "Bottom Silk Screen") (color "#e8ebee"))
      (copper_finish "ENIG")
    )
"""

    elif bunny_name in ("bunny-side-white-floral", "bunny-side-white-geometric"):
        stackup_block = """    (stackup
      (layer "F.SilkS" (type "Top Silk Screen") (color "#2d2822"))
      (layer "F.Paste" (type "Top Solder Paste"))
      (layer "F.Mask" (type "Top Solder Mask") (color "#e6e8e4") (thickness 0.01))
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "core") (thickness 1.51) (material "FR4") (epsilon_r 4.5) (loss_tangent 0.02))
      (layer "B.Cu" (type "copper") (thickness 0.035))
      (layer "B.Mask" (type "Bottom Solder Mask") (color "#e6e8e4") (thickness 0.01))
      (layer "B.Paste" (type "Bottom Solder Paste"))
      (layer "B.SilkS" (type "Bottom Silk Screen") (color "#2d2822"))
      (copper_finish "ENIG")
    )
"""
    elif bunny_name == "bunny-side-purple-gold":
        stackup_block = """    (stackup
      (layer "F.SilkS" (type "Top Silk Screen") (color "#e6e8f0"))
      (layer "F.Paste" (type "Top Solder Paste"))
      (layer "F.Mask" (type "Top Solder Mask") (color "#3d1a56cc") (thickness 0.01))
      (layer "F.Cu" (type "copper") (thickness 0.07))
      (layer "dielectric 1" (type "core") (thickness 1.46) (material "FR4") (epsilon_r 4.5) (loss_tangent 0.02))
      (layer "B.Cu" (type "copper") (thickness 0.07))
      (layer "B.Mask" (type "Bottom Solder Mask") (color "#3d1a56cc") (thickness 0.01))
      (layer "B.Paste" (type "Bottom Solder Paste"))
      (layer "B.SilkS" (type "Bottom Silk Screen") (color "#e6e8f0"))
      (copper_finish "ENIG")
    )
"""

    pcb = f"""(kicad_pcb (version 20221018) (generator pcbnew)

  (general
    (thickness 1.6)
  )

  (paper "A4")
  (title_block
    (title "{title} — Easter PCB Bunny")
    (date "2026-12-25")
    (rev "1.0")
    (company "easter-pcb")
    (comment 1 "Board size: {w_mm:.1f} x {h_mm:.1f} mm | 1.6 mm FR4")
    (comment 2 "Generated from SVG/layers/{bunny_name}/")
  )

  (layers
{layers_block}
  )

  (setup
{stackup_block}    (pad_to_mask_clearance 0)
    (pcbplotparams
      (layerselection 0x00010fc_ffffffff)
      (plot_on_all_layers_selection 0x0000000_00000000)
      (disableapertmacros false)
      (usegerberextensions false)
      (usegerberattributes true)
      (usegerberadvancedattributes true)
      (creategerberjobfile true)
      (dashed_line_dash_ratio 12.000000)
      (dashed_line_gap_ratio 3.000000)
      (svgprecision 4)
      (plotframeref false)
      (viasonmask false)
      (mode 1)
      (useauxorigin false)
      (hpglpennumber 1)
      (hpglpenspeed 20)
      (hpglpendiameter 15.000000)
      (dxfpolygonmode true)
      (dxfimperialunits true)
      (dxfusepcbnewfont true)
      (psnegative false)
      (psa4output false)
      (plotreference true)
      (plotvalue true)
      (plotinvisibletext false)
      (sketchpadsonfab false)
      (subtractmaskfromsilk false)
      (outputformat 1)
      (mirror false)
      (drillshape 1)
      (scaleselection 1)
      (outputdirectory "")
    )
  )

  (net 0 "")

{chr(10).join(gfx_blocks)}
)
"""

    bdir = os.path.join(out_root, bunny_name)
    os.makedirs(bdir, exist_ok=True)
    pro_path = os.path.join(bdir, f"{bunny_name}.kicad_pro")
    sch_path = os.path.join(bdir, f"{bunny_name}.kicad_sch")
    pcb_path = os.path.join(bdir, f"{bunny_name}.kicad_pcb")

    with open(pro_path, "w", encoding="utf-8") as fh:
        fh.write(build_kicad_pro(bunny_name))
    with open(sch_path, "w", encoding="utf-8") as fh:
        fh.write(build_kicad_sch(bunny_name, title, notes, w_mm, h_mm))
    with open(pcb_path, "w", encoding="utf-8") as fh:
        fh.write(pcb)

    pcb_kb = os.path.getsize(pcb_path) / 1024.0
    print(f"Built {bdir}/ ({w_mm:.1f}x{h_mm:.1f} mm, {poly_count} polys, {line_count} edge lines, PCB={pcb_kb:.0f} KB)")
    return {
        "name": bunny_name,
        "w_mm": round(w_mm, 1),
        "h_mm": round(h_mm, 1),
        "polys": poly_count,
        "edge_lines": line_count,
        "pcb_kb": round(pcb_kb, 1),
        "notes": notes,
    }


def main():
    names = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob("SVG/*.svg"))
    for name in names:
        build_bunny_kicad(name)


if __name__ == "__main__":
    main()

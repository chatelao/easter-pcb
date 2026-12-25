#!/usr/bin/env python3
"""Inject real KiCad (stackup ...) colors into each .kicad_pcb and generate per-bunny KiBot configs."""

import re

PALETTES = {
    "bunny-front-black-gold": {
        "mask": "#18181b", "mask_name": "Black",
        "silk": "#e4e7ea", "silk_name": "White",
        "copper": "#a87c24", "board": "#332b16",
    },
    "bunny-front-white-gold": {
        "mask": "#d8dce0", "mask_name": "White",
        "silk": "#1e1e22", "silk_name": "Black",
        "copper": "#9e7320", "board": "#a88d3a",
    },
    "bunny-side-purple-gold": {
        "mask": "#421c5c", "mask_name": "Purple",
        "silk": "#e6e8f0", "silk_name": "White",
        "copper": "#b08428", "board": "#2c113d",
    },
    "bunny-side-white-floral": {
        "mask": "#d8dbd6", "mask_name": "White",
        "silk": "#1e1e22", "silk_name": "Black",
        "copper": "#9a7020", "board": "#8e7634",
    },
    "bunny-side-white-geometric": {
        "mask": "#d8dbd6", "mask_name": "White",
        "silk": "#1e1e22", "silk_name": "Black",
        "copper": "#9a7020", "board": "#8e7634",
    },
    "bunny-side-yellow-chicks": {
        "mask": "#c99612", "mask_name": "Yellow",
        "silk": "#221a10", "silk_name": "Black",
        "copper": "#b09040", "board": "#a48636",
    },
}


def main() -> None:
    for name, p in PALETTES.items():
        mask = p["mask"]
        mask_name = p["mask_name"]
        silk = p["silk"]
        silk_name = p["silk_name"]
        copper = p["copper"]
        board = p["board"]

        # 1. Inject real KiCad (stackup ...) into .kicad_pcb
        pcb_path = f"KiCad/{name}/{name}.kicad_pcb"
        text = open(pcb_path, "r", encoding="utf-8").read()
        text = re.sub(r"\n    \(stackup\b.*?\n    \)", "", text, flags=re.S)
        stackup = (
            f'    (stackup\n'
            f'      (layer "F.SilkS" (type "Top Silk Screen") (color "{silk}"))\n'
            f'      (layer "F.Paste" (type "Top Solder Paste"))\n'
            f'      (layer "F.Mask" (type "Top Solder Mask") (thickness 0.01) (color "{mask}"))\n'
            f'      (layer "F.Cu" (type "copper") (thickness 0.035))\n'
            f'      (layer "dielectric 1" (type "core") (thickness 1.51) (material "FR4") (epsilon_r 4.5) (loss_tangent 0.02) (color "{board}"))\n'
            f'      (layer "B.Cu" (type "copper") (thickness 0.035))\n'
            f'      (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0.01) (color "{mask}"))\n'
            f'      (layer "B.Paste" (type "Bottom Solder Paste"))\n'
            f'      (layer "B.SilkS" (type "Bottom Silk Screen") (color "{silk}"))\n'
            f'      (copper_finish "ENIG")\n'
            f'      (dielectric_constraints no)\n'
            f'    )'
        )
        assert "  (setup\n" in text, f"Missing (setup ...) in {pcb_path}"
        text = text.replace("  (setup\n", f"  (setup\n{stackup}\n", 1)
        open(pcb_path, "w", encoding="utf-8").write(text)

        # 2. Write per-bunny KiBot config with explicit render_3d colors
        kibot_cfg = f"""kibot:
  version: 1

global:
  out_dir: .

outputs:
  - name: render_top_png
    comment: "Real KiCad 3D top render ({mask_name} mask, {silk_name} silk, ENIG gold)"
    type: render_3d
    dir: .
    options:
      output: "%f-top.png"
      view: top
      orthographic: true
      width: 900
      height: 1200
      auto_crop: true
      ray_tracing: false
      no_virtual: true
      solder_mask: "{mask}"
      silk: "{silk}"
      copper: "{copper}"
      board: "{board}"
      background1: "#1a2026"
      background2: "#1a2026"

  - name: render_bottom_png
    comment: "Real KiCad 3D bottom render ({mask_name} mask, {silk_name} silk, ENIG gold)"
    type: render_3d
    dir: .
    options:
      output: "%f-bottom.png"
      view: bottom
      orthographic: true
      width: 900
      height: 1200
      auto_crop: true
      ray_tracing: false
      no_virtual: true
      solder_mask: "{mask}"
      silk: "{silk}"
      copper: "{copper}"
      board: "{board}"
      background1: "#1a2026"
      background2: "#1a2026"

  - name: sch_svg
    comment: "Real KiCad schematic SVG export"
    type: svg_sch_print
    dir: .
    options:
      output: "%f-sch.svg"

  - name: pcb_svg
    comment: "Real KiCad PCB SVG export"
    type: svg_pcb_print
    dir: .
    options:
      output: "%f-pcb.svg"
    layers:
      - layer: F.Cu
      - layer: F.Mask
      - layer: F.SilkS
      - layer: B.SilkS
      - layer: Edge.Cuts
"""
        out_cfg = f"KiBot/{name}.kibot.yaml"
        open(out_cfg, "w", encoding="utf-8").write(kibot_cfg)
        print(f"Updated {pcb_path} + {out_cfg} (mask={mask}, silk={silk}, copper={copper}, board={board})")


if __name__ == "__main__":
    main()

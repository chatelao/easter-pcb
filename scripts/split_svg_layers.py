#!/usr/bin/env python3
"""Split each multilayer bunny SVG in SVG/ into independent per-layer SVG files.

Output layout:
  SVG/layers/<bunny-name>/<bunny-name>__<layer-postfix>.svg

where <layer-postfix> is derived directly from the layer's `id` attribute
(stripping the leading `layer-` prefix), keeping a consistent postfix naming
convention across all bunnies.
"""

import glob
import os
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
INKSCAPE_NS = "http://www.inkscape.org/namespaces/inkscape"
SODIPODI_NS = "http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd"

ET.register_namespace("", SVG_NS)
ET.register_namespace("inkscape", INKSCAPE_NS)
ET.register_namespace("sodipodi", SODIPODI_NS)


def split_svg(svg_path: str, out_root: str = "SVG/layers") -> list[str]:
    bunny_name = os.path.splitext(os.path.basename(svg_path))[0]
    bunny_dir = os.path.join(out_root, bunny_name)
    os.makedirs(bunny_dir, exist_ok=True)

    tree = ET.parse(svg_path)
    root = tree.getroot()
    width = root.attrib.get("width", "")
    height = root.attrib.get("height", "")
    viewbox = root.attrib.get("viewBox", "")
    version = root.attrib.get("version", "1.1")

    created = []
    groupmode_attr = f"{{{INKSCAPE_NS}}}groupmode"
    label_attr = f"{{{INKSCAPE_NS}}}label"

    for child in root:
        if child.tag != f"{{{SVG_NS}}}g":
            continue
        if child.attrib.get(groupmode_attr) != "layer":
            continue

        layer_id = child.attrib.get("id", "layer")
        postfix = layer_id.removeprefix("layer-")
        layer_label = child.attrib.get(label_attr, postfix)

        new_root = ET.Element(
            f"{{{SVG_NS}}}svg",
            {
                "width": width,
                "height": height,
                "viewBox": viewbox,
                "version": version,
            },
        )
        title_el = ET.SubElement(new_root, f"{{{SVG_NS}}}title")
        title_el.text = f"{bunny_name} - {layer_label}"
        new_root.append(child)

        out_path = os.path.join(bunny_dir, f"{bunny_name}__{postfix}.svg")
        ET.ElementTree(new_root).write(
            out_path,
            encoding="UTF-8",
            xml_declaration=True,
        )
        created.append(out_path)

    return created


def main() -> None:
    svg_files = sorted(glob.glob("SVG/*.svg"))
    total = 0
    for svg_path in svg_files:
        created = split_svg(svg_path)
        total += len(created)
        print(f"{os.path.basename(svg_path)} -> {len(created)} layer SVG(s)")
        for p in created:
            print(f"  - {p}")
    print(f"\nTotal exported: {total} independent layer SVG files.")


if __name__ == "__main__":
    main()

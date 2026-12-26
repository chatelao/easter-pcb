#!/usr/bin/env python3
"""Generate a standalone GitHub Pages gallery (index.html) for easter-pcb."""

import glob
import json
import os
import xml.etree.ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
INK_NS = "http://www.inkscape.org/namespaces/inkscape"


def is_light_hex(hex_color: str) -> bool:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return False
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return lum > 145


PREFERRED_ORDER = [
    "bunny-front-black-gold",
    "bunny-side-white-floral",
    "bunny-side-purple-gold",
    "bunny-side-white-geometric",
    "bunny-side-yellow-chicks",
]


def collect_data() -> list[dict]:
    data = []
    imgs = sorted(
        glob.glob("Images/*.jpg"),
        key=lambda p: (
            PREFERRED_ORDER.index(os.path.splitext(os.path.basename(p))[0])
            if os.path.splitext(os.path.basename(p))[0] in PREFERRED_ORDER
            else len(PREFERRED_ORDER),
            p,
        ),
    )
    for img in imgs:
        name = os.path.splitext(os.path.basename(img))[0]
        svg = f"SVG/{name}.svg"
        if not os.path.exists(svg):
            continue
        tree = ET.parse(svg)
        root = tree.getroot()
        layers = []
        for g in root:
            if g.tag == f"{{{SVG_NS}}}g" and g.attrib.get(f"{{{INK_NS}}}groupmode") == "layer":
                lid = g.attrib.get("id", "")
                postfix = lid.removeprefix("layer-")
                label = g.attrib.get(f"{{{INK_NS}}}label", postfix)
                inner = next((c for c in g if c.tag == f"{{{SVG_NS}}}g"), None)
                color = "#00e5ff"
                if inner is not None:
                    c = inner.attrib.get("fill", "none")
                    if c == "none":
                        c = inner.attrib.get("stroke", "#00e5ff")
                    color = c
                lpath = f"SVG/layers/{name}/{name}__{postfix}.svg"
                if not os.path.exists(lpath):
                    continue
                layers.append({
                    "id": postfix,
                    "label": label,
                    "path": lpath,
                    "filename": os.path.basename(lpath),
                    "color": color,
                    "light": is_light_hex(color),
                    "kb": round(os.path.getsize(lpath) / 1024, 1),
                })
        kicad_dir = f"KiCad/{name}"
        kicad_preview = f"KiCad/previews/{name}.png"
        kibot_dir = f"KiCad/kibot-renders/{name}"
        kibot_top = f"{kibot_dir}/{name}-top.png"
        kibot_bottom = f"{kibot_dir}/{name}-bottom.png"
        kibot_pcb_svg = f"{kibot_dir}/{name}-pcb.svg"
        kibot_sch_svg = f"{kibot_dir}/{name}-sch.svg"
        kicad_info = None
        if os.path.exists(f"{kicad_dir}/{name}.kicad_pcb"):
            kicad_info = {
                "preview": kibot_top if os.path.exists(kibot_top) else (kicad_preview if os.path.exists(kicad_preview) else None),
                "preview_source": "KiBot (real KiCad)" if os.path.exists(kibot_top) else "KiCad PCB preview",
                "preview_kb": round(os.path.getsize(kibot_top) / 1024, 1) if os.path.exists(kibot_top) else (round(os.path.getsize(kicad_preview) / 1024, 1) if os.path.exists(kicad_preview) else None),
                "kibot_bottom": kibot_bottom if os.path.exists(kibot_bottom) else None,
                "kibot_pcb_svg": kibot_pcb_svg if os.path.exists(kibot_pcb_svg) else None,
                "kibot_sch_svg": kibot_sch_svg if os.path.exists(kibot_sch_svg) else None,
                "pro": f"{kicad_dir}/{name}.kicad_pro",
                "sch": f"{kicad_dir}/{name}.kicad_sch",
                "pcb": f"{kicad_dir}/{name}.kicad_pcb",
                "pcb_kb": round(os.path.getsize(f"{kicad_dir}/{name}.kicad_pcb") / 1024, 1),
            }
        data.append({
            "name": name,
            "title": name.replace("bunny-", "").replace("-", " ").title(),
            "image": img,
            "image_kb": round(os.path.getsize(img) / 1024, 1),
            "svg": svg,
            "svg_kb": round(os.path.getsize(svg) / 1024, 1),
            "kicad": kicad_info,
            "layers": layers,
        })
    return data


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Easter PCB Bunnies — Multilayer SVG Gallery</title>
  <style>
    :root {
      --bg: #0f1419;
      --surface: #171f27;
      --surface-2: #1f2a35;
      --border: #2a3947;
      --text: #e8eef4;
      --muted: #93a6b8;
      --accent: #d4b26a;
      --accent-2: #3bd6b8;
      --radius: 14px;
      --shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }

    * { box-sizing: border-box; }

    html { scroll-behavior: smooth; }

    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
      background:
        radial-gradient(circle at 12% 8%, rgba(212, 178, 106, 0.08), transparent 36%),
        radial-gradient(circle at 88% 12%, rgba(59, 214, 184, 0.07), transparent 32%),
        var(--bg);
      color: var(--text);
      line-height: 1.5;
    }

    a { color: var(--accent-2); text-decoration: none; }
    a:hover { text-decoration: underline; }

    .container {
      max-width: 1320px;
      margin: 0 auto;
      padding: 0 20px;
    }

    header.hero {
      padding: 44px 0 26px;
      border-bottom: 1px solid var(--border);
    }

    .hero-top {
      display: flex;
      flex-wrap: wrap;
      align-items: flex-end;
      justify-content: space-between;
      gap: 18px;
    }

    .badge-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }

    .stat-badge {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--muted);
    }

    .stat-badge strong { color: var(--accent); }

    h1 {
      margin: 0;
      font-size: clamp(28px, 4vw, 42px);
      letter-spacing: -0.02em;
      line-height: 1.12;
    }

    .subtitle {
      margin: 10px 0 0;
      color: var(--muted);
      max-width: 68ch;
      font-size: 15px;
    }

    .repo-link {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 9px 14px;
      border-radius: 10px;
      background: var(--surface-2);
      border: 1px solid var(--border);
      color: var(--text);
      font-size: 14px;
      font-weight: 600;
      white-space: nowrap;
    }
    .repo-link:hover {
      border-color: var(--accent);
      text-decoration: none;
    }

    nav.bunny-nav {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 22px;
    }

    nav.bunny-nav a {
      padding: 7px 13px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 600;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      transition: border-color 0.15s, background 0.15s;
    }
    nav.bunny-nav a:hover {
      border-color: var(--accent);
      background: var(--surface-2);
      text-decoration: none;
    }

    main { padding: 30px 0 70px; }

    section.bunny-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: var(--shadow);
      padding: 24px;
      margin-bottom: 34px;
    }

    .bunny-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--border);
      margin-bottom: 20px;
    }

    .bunny-header h2 {
      margin: 0;
      font-size: 24px;
      letter-spacing: -0.01em;
    }

    .bunny-meta {
      font-size: 13px;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    .compare-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
    }

    @media (max-width: 1180px) {
      .compare-grid { grid-template-columns: 1fr 1fr; }
    }
    @media (max-width: 680px) {
      .compare-grid { grid-template-columns: 1fr; }
    }

    .panel {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }

    .panel-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }

    .panel-title {
      font-size: 13px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
    }

    .panel-actions {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
    }

    .btn-link {
      padding: 3px 8px;
      border-radius: 6px;
      background: rgba(255, 255, 255, 0.05);
      border: 1px solid var(--border);
      color: var(--text);
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-link:hover {
      border-color: var(--accent-2);
      text-decoration: none;
    }

    .stage {
      position: relative;
      width: 100%;
      aspect-ratio: 3 / 4;
      border-radius: 10px;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: zoom-in;
    }

    .stage.bg-dark {
      background:
        linear-gradient(45deg, #1b242e 25%, transparent 25%),
        linear-gradient(-45deg, #1b242e 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #1b242e 75%),
        linear-gradient(-45deg, transparent 75%, #1b242e 75%);
      background-size: 18px 18px;
      background-position: 0 0, 0 9px, 9px -9px, -9px 0;
      background-color: #131a22;
    }

    .stage.bg-light {
      background:
        linear-gradient(45deg, #dce1e6 25%, transparent 25%),
        linear-gradient(-45deg, #dce1e6 25%, transparent 25%),
        linear-gradient(45deg, transparent 75%, #dce1e6 75%),
        linear-gradient(-45deg, transparent 75%, #dce1e6 75%);
      background-size: 18px 18px;
      background-position: 0 0, 0 9px, 9px -9px, -9px 0;
      background-color: #eef1f4;
    }

    .stage.bg-photo {
      background: #0d1117;
    }

    .stage img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }

    .composer-stage {
      cursor: default;
    }

    .composer-stage img.layer-img {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      object-fit: contain;
      pointer-events: none;
      transition: opacity 0.15s ease;
    }

    .composer-controls {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }

    .layer-toggle {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 4px 8px;
      border-radius: 7px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      font-size: 12px;
      cursor: pointer;
      user-select: none;
      transition: opacity 0.15s, border-color 0.15s;
    }
    .layer-toggle.off {
      opacity: 0.4;
      text-decoration: line-through;
    }
    .layer-toggle:hover {
      border-color: var(--accent);
    }

    .swatch {
      width: 10px;
      height: 10px;
      border-radius: 3px;
      border: 1px solid rgba(255, 255, 255, 0.35);
      flex-shrink: 0;
    }

    .parts-section {
      margin-top: 22px;
      padding-top: 18px;
      border-top: 1px solid var(--border);
    }

    .parts-heading {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 14px;
    }

    .parts-heading h3 {
      margin: 0;
      font-size: 15px;
      color: var(--text);
    }

    .parts-heading span {
      font-size: 12px;
      color: var(--muted);
    }

    .parts-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
      gap: 12px;
    }

    .part-card {
      background: var(--surface-2);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      transition: border-color 0.15s, transform 0.15s;
    }
    .part-card:hover {
      border-color: var(--accent);
      transform: translateY(-1px);
    }

    .part-label {
      display: flex;
      align-items: center;
      gap: 6px;
      font-size: 12px;
      font-weight: 600;
      color: var(--text);
      line-height: 1.25;
    }

    .part-foot {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      font-size: 11px;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    .lightbox {
      position: fixed;
      inset: 0;
      background: rgba(6, 9, 13, 0.9);
      backdrop-filter: blur(6px);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 28px;
      z-index: 9999;
    }
    .lightbox.open { display: flex; }

    .lightbox-inner {
      max-width: min(92vw, 980px);
      max-height: 92vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 12px;
    }

    .lightbox-frame {
      max-width: 100%;
      max-height: 80vh;
      border-radius: 12px;
      border: 1px solid var(--border);
      overflow: hidden;
      padding: 10px;
    }
    .lightbox-frame.bg-dark { background: #161e26; }
    .lightbox-frame.bg-light { background: #eef1f4; }

    .lightbox-frame img {
      max-width: 85vw;
      max-height: 76vh;
      display: block;
      object-fit: contain;
    }

    .lightbox-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: center;
      gap: 12px;
      color: var(--text);
      font-size: 14px;
    }

    footer {
      border-top: 1px solid var(--border);
      padding: 24px 0 40px;
      color: var(--muted);
      font-size: 13px;
      text-align: center;
    }
  </style>
</head>
<body>
  <header class="hero">
    <div class="container">
      <div class="hero-top">
        <div>
          <div class="badge-row">
            <span class="stat-badge"><strong id="stat-bunnies">0</strong> PCB Designs</span>
            <span class="stat-badge"><strong id="stat-svgs">0</strong> Multilayer SVGs</span>
            <span class="stat-badge"><strong id="stat-parts">0</strong> Decomposed Layer Parts</span>
            <span class="stat-badge"><strong id="stat-kicad">0</strong> KiCad Projects</span>
          </div>
          <h1>Easter PCB Bunnies</h1>
          <p class="subtitle">
            Interactive gallery comparing each original Easter bunny PCB image with its vectorized multilayer SVG,
            rendered KiCad PCB preview, live layer stack composer, and every independently exported SVG layer part.
          </p>
        </div>
        <a class="repo-link" href="https://github.com/chatelao/easter-pcb" target="_blank" rel="noopener">
          View on GitHub →
        </a>
      </div>
      <nav class="bunny-nav" id="bunny-nav"></nav>
    </div>
  </header>

  <main class="container" id="gallery"></main>

  <footer>
    <div class="container">
      Generated from <code>Images/</code>, <code>SVG/</code>, and <code>SVG/layers/</code> in
      <a href="https://github.com/chatelao/easter-pcb" target="_blank" rel="noopener">chatelao/easter-pcb</a>.
    </div>
  </footer>

  <div class="lightbox" id="lightbox" role="dialog" aria-modal="true">
    <div class="lightbox-inner">
      <div class="lightbox-frame bg-dark" id="lightbox-frame">
        <img id="lightbox-img" src="" alt="" />
      </div>
      <div class="lightbox-bar">
        <span id="lightbox-caption"></span>
        <a class="btn-link" id="lightbox-download" href="#" download>Download</a>
        <button class="btn-link" type="button" id="lightbox-close">Close (Esc)</button>
      </div>
    </div>
  </div>

  <script>
    const BUNNIES = __BUNNIES_JSON__;

    const totalParts = BUNNIES.reduce((sum, b) => sum + b.layers.length, 0);
    const totalKicad = BUNNIES.filter((b) => b.kicad).length;
    document.getElementById("stat-bunnies").textContent = BUNNIES.length;
    document.getElementById("stat-svgs").textContent = BUNNIES.length;
    document.getElementById("stat-parts").textContent = totalParts;
    document.getElementById("stat-kicad").textContent = totalKicad;

    const nav = document.getElementById("bunny-nav");
    const gallery = document.getElementById("gallery");

    const lightbox = document.getElementById("lightbox");
    const lightboxFrame = document.getElementById("lightbox-frame");
    const lightboxImg = document.getElementById("lightbox-img");
    const lightboxCaption = document.getElementById("lightbox-caption");
    const lightboxDownload = document.getElementById("lightbox-download");

    function openLightbox(src, caption, bgClass) {
      lightboxImg.src = src;
      lightboxImg.alt = caption;
      lightboxCaption.textContent = caption;
      lightboxDownload.href = src;
      lightboxFrame.className = "lightbox-frame " + (bgClass || "bg-dark");
      lightbox.classList.add("open");
    }

    function closeLightbox() {
      lightbox.classList.remove("open");
      lightboxImg.src = "";
    }

    document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLightbox();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeLightbox();
    });

    BUNNIES.forEach((b) => {
      const navLink = document.createElement("a");
      navLink.href = `#${b.name}`;
      navLink.textContent = b.title;
      nav.appendChild(navLink);

      const section = document.createElement("section");
      section.className = "bunny-card";
      section.id = b.name;

      const header = document.createElement("div");
      header.className = "bunny-header";
      header.innerHTML = `
        <h2>${b.title}</h2>
        <div class="bunny-meta">${b.name} · ${b.layers.length} layers</div>
      `;
      section.appendChild(header);

      const compare = document.createElement("div");
      compare.className = "compare-grid";

      // Panel 1: Original JPG
      const pOrig = document.createElement("div");
      pOrig.className = "panel";
      pOrig.innerHTML = `
        <div class="panel-head">
          <span class="panel-title">Main Image (JPG)</span>
          <div class="panel-actions">
            <span style="color:var(--muted)">${b.image_kb} KB</span>
            <a class="btn-link" href="${b.image}" download>Download</a>
          </div>
        </div>
        <div class="stage bg-photo">
          <img loading="lazy" src="${b.image}" alt="${b.title} original image" />
        </div>
      `;
      pOrig.querySelector(".stage").addEventListener("click", () => {
        openLightbox(b.image, `${b.title} — Original Image (${b.image})`, "bg-dark");
      });
      compare.appendChild(pOrig);

      // Panel 2: Resulting Multilayer SVG
      const pSvg = document.createElement("div");
      pSvg.className = "panel";
      pSvg.innerHTML = `
        <div class="panel-head">
          <span class="panel-title">Multilayer SVG</span>
          <div class="panel-actions">
            <span style="color:var(--muted)">${b.svg_kb} KB</span>
            <a class="btn-link" href="${b.svg}" download>Download</a>
          </div>
        </div>
        <div class="stage bg-light">
          <img loading="lazy" src="${b.svg}" alt="${b.title} multilayer SVG" />
        </div>
      `;
      pSvg.querySelector(".stage").addEventListener("click", () => {
        openLightbox(b.svg, `${b.title} — Multilayer SVG (${b.svg})`, "bg-light");
      });
      compare.appendChild(pSvg);

      // Panel 3: Rendered KiCad PCB
      if (b.kicad && b.kicad.preview) {
        const pKicad = document.createElement("div");
        pKicad.className = "panel";
        const extraLinks = [
          b.kicad.kibot_bottom ? `<a class="btn-link" href="${b.kicad.kibot_bottom}" target="_blank" rel="noopener">Bottom 3D</a>` : "",
          b.kicad.kibot_pcb_svg ? `<a class="btn-link" href="${b.kicad.kibot_pcb_svg}" download>KiCad PCB SVG</a>` : "",
          b.kicad.kibot_sch_svg ? `<a class="btn-link" href="${b.kicad.kibot_sch_svg}" download>Sch SVG</a>` : "",
        ].filter(Boolean).join("");
        pKicad.innerHTML = `
          <div class="panel-head">
            <span class="panel-title">${b.kicad.preview_source || "KiCad PCB Render"}</span>
            <div class="panel-actions">
              <span style="color:var(--muted)">${b.kicad.pcb_kb} KB</span>
              <a class="btn-link" href="${b.kicad.pcb}" download>.kicad_pcb</a>
            </div>
          </div>
          <div class="stage bg-photo">
            <img loading="lazy" src="${b.kicad.preview}" alt="${b.title} rendered KiCad PCB" />
          </div>
          <div class="composer-controls">
            <a class="btn-link" href="${b.kicad.pro}" download>.kicad_pro</a>
            <a class="btn-link" href="${b.kicad.sch}" download>.kicad_sch</a>
            <a class="btn-link" href="${b.kicad.pcb}" download>.kicad_pcb</a>
            ${extraLinks}
          </div>
        `;
        pKicad.querySelector(".stage").addEventListener("click", () => {
          openLightbox(b.kicad.preview, `${b.title} — ${b.kicad.preview_source || "KiCad PCB Render"} (${b.kicad.pcb})`, "bg-dark");
        });
        compare.appendChild(pKicad);
      }

      // Panel 4: Interactive Layer Stack Composer
      const pComp = document.createElement("div");
      pComp.className = "panel";
      pComp.innerHTML = `
        <div class="panel-head">
          <span class="panel-title">Interactive Layer Stack</span>
          <div class="panel-actions">
            <button type="button" class="btn-link js-all">All</button>
            <button type="button" class="btn-link js-none">None</button>
          </div>
        </div>
        <div class="stage bg-light composer-stage"></div>
        <div class="composer-controls"></div>
      `;

      const stage = pComp.querySelector(".composer-stage");
      const controls = pComp.querySelector(".composer-controls");
      const layerEls = [];

      b.layers.forEach((layer) => {
        const img = document.createElement("img");
        img.loading = "lazy";
        img.src = layer.path;
        img.alt = layer.label;
        img.className = "layer-img";
        stage.appendChild(img);

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "layer-toggle";
        btn.title = `Toggle ${layer.label}`;
        btn.innerHTML = `<span class="swatch" style="background:${layer.color}"></span><span>${layer.id}</span>`;

        const entry = { img, btn, on: true };
        layerEls.push(entry);

        btn.addEventListener("click", () => {
          entry.on = !entry.on;
          img.style.opacity = entry.on ? "1" : "0";
          btn.classList.toggle("off", !entry.on);
        });
        controls.appendChild(btn);
      });

      pComp.querySelector(".js-all").addEventListener("click", () => {
        layerEls.forEach((e) => {
          e.on = true;
          e.img.style.opacity = "1";
          e.btn.classList.remove("off");
        });
      });
      pComp.querySelector(".js-none").addEventListener("click", () => {
        layerEls.forEach((e) => {
          e.on = false;
          e.img.style.opacity = "0";
          e.btn.classList.add("off");
        });
      });

      compare.appendChild(pComp);
      section.appendChild(compare);

      // Decomposed SVG Parts Grid
      const partsWrap = document.createElement("div");
      partsWrap.className = "parts-section";
      partsWrap.innerHTML = `
        <div class="parts-heading">
          <h3>Decomposed SVG Layer Parts (${b.layers.length})</h3>
          <span>Click any part to inspect full size</span>
        </div>
        <div class="parts-grid"></div>
      `;
      const partsGrid = partsWrap.querySelector(".parts-grid");

      b.layers.forEach((layer) => {
        const bgClass = layer.light ? "bg-dark" : "bg-light";
        const card = document.createElement("div");
        card.className = "part-card";
        card.innerHTML = `
          <div class="part-label">
            <span class="swatch" style="background:${layer.color}"></span>
            <span>${layer.label}</span>
          </div>
          <div class="stage ${bgClass}">
            <img loading="lazy" src="${layer.path}" alt="${b.title} - ${layer.label}" />
          </div>
          <div class="part-foot">
            <span>__${layer.id}.svg</span>
            <span>${layer.kb} KB</span>
          </div>
          <a class="btn-link" style="text-align:center" href="${layer.path}" download>Download SVG</a>
        `;
        card.querySelector(".stage").addEventListener("click", () => {
          openLightbox(layer.path, `${b.title} — ${layer.label} (${layer.filename})`, bgClass);
        });
        partsGrid.appendChild(card);
      });

      section.appendChild(partsWrap);
      gallery.appendChild(section);
    });
  </script>
</body>
</html>
"""


def main() -> None:
    data = collect_data()
    html = HTML_TEMPLATE.replace("__BUNNIES_JSON__", json.dumps(data, indent=2))
    with open("index.html", "w", encoding="utf-8") as fh:
        fh.write(html)
    with open(".nojekyll", "w", encoding="utf-8") as fh:
        fh.write("")
    print(f"Built index.html ({len(html)/1024:.1f} KB) for {len(data)} bunnies ({sum(len(b['layers']) for b in data)} layer parts).")


if __name__ == "__main__":
    main()

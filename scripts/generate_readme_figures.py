#!/usr/bin/env python3
"""Reproducibly generate custom vector overview SVG figures for repository READMEs.

Generates three harmonized editorial SVG figures using pure Python and standard
SVG 1.1 primitives (no external runtime dependencies, deterministic output):

  1. ``docs/images/nucleus_overview.svg``
     Overview of the Nucleus monorepo, domain coverage, shared infrastructure,
     Zatom-2 foundation model, Zevals evaluation suite, and research workflows.
  2. ``models/zatom2/docs/static/images/zatom2_overview.svg``
     Overview of Zatom-2's multiscale atomistic Transformer architecture,
     task-masked conditioning, operating modes, distogram recycling, and readouts.
  3. ``models/zevals/docs/images/zevals_overview.svg``
     Overview of the Zevals cross-domain evaluation suite: inputs and loaders,
     per-modality Hydra pipelines, isolated external oracles, and diagnostics.

Usage:
    python scripts/generate_readme_figures.py
    python scripts/generate_readme_figures.py --figure nucleus
"""

from __future__ import annotations

import argparse
import math
from html import escape
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OUTPUTS = {
    "nucleus": REPO_ROOT / "docs/images/nucleus_overview.svg",
    "zatom2": REPO_ROOT / "models/zatom2/docs/static/images/zatom2_overview.svg",
    "zevals": REPO_ROOT / "models/zevals/docs/images/zevals_overview.svg",
}

# Harmonized scientific-editorial color palette derived from the ICLR 2027
# manuscript architecture diagram (zatom2_architecture_tikz.tex) and web theme.
PALETTE = {
    "canvas_bg": "#FFFFFF",
    "canvas_border": "#DCE3E0",
    "divider": "#E4E8E6",
    "panel_warm": "#F8F7F3",
    "panel_warm_border": "#E5E2D9",
    "panel_sage": "#F2F7F5",
    "panel_sage_border": "#D4E3DE",
    "ink_strong": "#192C2E",
    "ink": "#253A3C",
    "muted": "#5A6568",
    "subtle": "#7C878A",
    "line": "#C8CCC8",
    "teal": "#387E80",
    "teal_dark": "#275E60",
    "teal_fill": "#E4F0ED",
    "teal_soft": "#F0F7F5",
    "teal_border": "#90BEC0",
    "clay": "#AE6B51",
    "clay_dark": "#8A4F39",
    "clay_fill": "#F5E8DF",
    "clay_soft": "#FBF4EF",
    "clay_border": "#D7A895",
    "ochre": "#A28038",
    "ochre_dark": "#7E6225",
    "ochre_fill": "#F4EDDA",
    "ochre_soft": "#FAF6EA",
    "ochre_border": "#D4BE88",
    "slate": "#4B6484",
    "slate_dark": "#364B66",
    "slate_fill": "#E9EFF6",
    "slate_soft": "#F3F6FA",
    "slate_border": "#A3B6CE",
    "white": "#FFFFFF",
}

FONT_SANS = "Inter, 'Helvetica Neue', Arial, 'Liberation Sans', sans-serif"
FONT_MONO = (
    "'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, 'Liberation Mono', monospace"
)


def _fmt(value: float) -> str:
    """Format floating-point SVG numbers compactly and deterministically."""
    rounded = round(float(value), 2)
    if rounded == 0:
        return "0"
    text = f"{rounded:.2f}".rstrip("0").rstrip(".")
    return text


def _attrs(mapping: dict[str, object]) -> str:
    parts = []
    for key, val in mapping.items():
        if val is None:
            continue
        svg_key = key.replace("_", "-")
        if isinstance(val, float):
            rendered = _fmt(val)
        else:
            rendered = escape(str(val), quote=True)
        parts.append(f'{svg_key}="{rendered}"')
    return " ".join(parts)


class SVGCanvas:
    """Lightweight deterministic SVG 1.1 builder with crisp vector primitives."""

    def __init__(
        self,
        width: int,
        height: int,
        title: str,
        description: str,
    ) -> None:
        self.width = width
        self.height = height
        self.title = title
        self.description = description
        self.defs: list[str] = []
        self.body: list[str] = []
        self._register_standard_markers()

    def _register_standard_markers(self) -> None:
        marker_colors = {
            "ink": PALETTE["ink"],
            "teal": PALETTE["teal"],
            "clay": PALETTE["clay"],
            "ochre": PALETTE["ochre"],
            "slate": PALETTE["slate"],
            "muted": PALETTE["muted"],
        }
        for name, color in marker_colors.items():
            self.defs.append(
                f'    <marker id="arrow-{name}" viewBox="0 0 10 10" '
                f'refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" '
                f'orient="auto-start-reverse">'
                f'<path d="M 1 1.6 L 9 5 L 1 8.4 z" fill="{color}"/>'
                f"</marker>"
            )

    def add_def(self, snippet: str) -> None:
        self.defs.append(f"    {snippet}")

    def add(self, snippet: str) -> None:
        self.body.append(f"  {snippet}")

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        rx: float = 0,
        fill: str = "none",
        stroke: str | None = None,
        stroke_width: float = 1.0,
        stroke_dasharray: str | None = None,
        fill_opacity: float | None = None,
        stroke_opacity: float | None = None,
    ) -> None:
        attrs = _attrs(
            {
                "x": x,
                "y": y,
                "width": w,
                "height": h,
                "rx": rx if rx else None,
                "ry": rx if rx else None,
                "fill": fill,
                "stroke": stroke,
                "stroke_width": stroke_width if stroke else None,
                "stroke_dasharray": stroke_dasharray,
                "fill_opacity": fill_opacity,
                "stroke_opacity": stroke_opacity,
            }
        )
        self.add(f"<rect {attrs}/>")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        stroke: str = PALETTE["ink"],
        stroke_width: float = 1.2,
        stroke_dasharray: str | None = None,
        stroke_linecap: str | None = None,
        marker_end: str | None = None,
        marker_start: str | None = None,
    ) -> None:
        attrs = _attrs(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "stroke": stroke,
                "stroke_width": stroke_width,
                "stroke_dasharray": stroke_dasharray,
                "stroke_linecap": stroke_linecap,
                "marker_end": f"url(#arrow-{marker_end})" if marker_end else None,
                "marker_start": f"url(#arrow-{marker_start})" if marker_start else None,
            }
        )
        self.add(f"<line {attrs}/>")

    def path(
        self,
        d: str,
        *,
        fill: str = "none",
        stroke: str | None = PALETTE["ink"],
        stroke_width: float = 1.2,
        stroke_dasharray: str | None = None,
        stroke_linecap: str = "round",
        stroke_linejoin: str = "round",
        marker_end: str | None = None,
        marker_start: str | None = None,
        fill_opacity: float | None = None,
        stroke_opacity: float | None = None,
    ) -> None:
        attrs = _attrs(
            {
                "d": d,
                "fill": fill,
                "stroke": stroke,
                "stroke_width": stroke_width if stroke else None,
                "stroke_dasharray": stroke_dasharray,
                "stroke_linecap": stroke_linecap if stroke else None,
                "stroke_linejoin": stroke_linejoin if stroke else None,
                "marker_end": f"url(#arrow-{marker_end})" if marker_end else None,
                "marker_start": f"url(#arrow-{marker_start})" if marker_start else None,
                "fill_opacity": fill_opacity,
                "stroke_opacity": stroke_opacity,
            }
        )
        self.add(f"<path {attrs}/>")

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        *,
        fill: str = PALETTE["teal"],
        stroke: str | None = None,
        stroke_width: float = 1.0,
        fill_opacity: float | None = None,
    ) -> None:
        attrs = _attrs(
            {
                "cx": cx,
                "cy": cy,
                "r": r,
                "fill": fill,
                "stroke": stroke,
                "stroke_width": stroke_width if stroke else None,
                "fill_opacity": fill_opacity,
            }
        )
        self.add(f"<circle {attrs}/>")

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        size: float = 12,
        weight: str | int = 500,
        fill: str = PALETTE["ink"],
        anchor: str = "start",
        mono: bool = False,
        italic: bool = False,
        letter_spacing: float | None = None,
    ) -> None:
        attrs = _attrs(
            {
                "x": x,
                "y": y,
                "font_family": FONT_MONO if mono else FONT_SANS,
                "font_size": size,
                "font_weight": weight,
                "font_style": "italic" if italic else None,
                "fill": fill,
                "text_anchor": anchor,
                "letter_spacing": letter_spacing,
            }
        )
        self.add(f"<text {attrs}>{escape(content)}</text>")

    def rich_text(
        self,
        x: float,
        y: float,
        inner_markup: str,
        *,
        size: float = 12,
        weight: str | int = 500,
        fill: str = PALETTE["ink"],
        anchor: str = "start",
        mono: bool = False,
    ) -> None:
        attrs = _attrs(
            {
                "x": x,
                "y": y,
                "font_family": FONT_MONO if mono else FONT_SANS,
                "font_size": size,
                "font_weight": weight,
                "fill": fill,
                "text_anchor": anchor,
            }
        )
        self.add(f"<text {attrs}>{inner_markup}</text>")

    def pill(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        *,
        fill: str,
        stroke: str,
        text_color: str,
        size: float = 10.5,
        weight: int = 600,
        mono: bool = False,
        rx: float | None = None,
    ) -> None:
        radius = h / 2 if rx is None else rx
        self.rect(x, y, w, h, rx=radius, fill=fill, stroke=stroke, stroke_width=1.0)
        self.text(
            x + w / 2,
            y + h / 2 + size * 0.34,
            label,
            size=size,
            weight=weight,
            fill=text_color,
            anchor="middle",
            mono=mono,
        )

    def section_panel(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        accent: str,
        *,
        bg: str = PALETTE["panel_warm"],
        border: str = PALETTE["panel_warm_border"],
        title_size: float = 13.5,
    ) -> None:
        self.rect(x, y, w, h, rx=10, fill=bg, stroke=border, stroke_width=1.0)
        self.text(
            x + w / 2,
            y + 24,
            title,
            size=title_size,
            weight=700,
            fill=PALETTE["ink_strong"],
            anchor="middle",
        )
        self.line(
            x + 16,
            y + 34,
            x + w - 16,
            y + 34,
            stroke=accent,
            stroke_width=2.0,
            stroke_linecap="round",
        )

    def card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str = PALETTE["white"],
        stroke: str = PALETTE["line"],
        stroke_width: float = 1.0,
        rx: float = 7,
        accent_left: str | None = None,
        accent_top: str | None = None,
    ) -> None:
        self.rect(
            x, y, w, h, rx=rx, fill=fill, stroke=stroke, stroke_width=stroke_width
        )
        if accent_left:
            self.rect(x + 1, y + 6, 3.6, h - 12, rx=1.8, fill=accent_left)
        if accent_top:
            self.rect(x + 8, y + 1, w - 16, 3.2, rx=1.6, fill=accent_top)

    def checkmark(self, cx: float, cy: float, color: str, scale: float = 1.0) -> None:
        x1, y1 = cx - 4.2 * scale, cy + 0.3 * scale
        x2, y2 = cx - 1.1 * scale, cy + 3.4 * scale
        x3, y3 = cx + 4.6 * scale, cy - 3.3 * scale
        self.path(
            f"M {_fmt(x1)} {_fmt(y1)} L {_fmt(x2)} {_fmt(y2)} L {_fmt(x3)} {_fmt(y3)}",
            stroke=color,
            stroke_width=1.8 * scale,
            stroke_linecap="round",
            stroke_linejoin="round",
        )

    def dash_mark(self, cx: float, cy: float, color: str, half_w: float = 4.0) -> None:
        self.line(
            cx - half_w,
            cy,
            cx + half_w,
            cy,
            stroke=color,
            stroke_width=1.6,
            stroke_linecap="round",
        )

    def render(self) -> str:
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}" '
            f'role="img" aria-labelledby="svg-title svg-desc">',
            f'  <title id="svg-title">{escape(self.title)}</title>',
            f'  <desc id="svg-desc">{escape(self.description)}</desc>',
            "  <defs>",
            *self.defs,
            "  </defs>",
            f'  <rect x="0.8" y="0.8" width="{_fmt(self.width - 1.6)}" '
            f'height="{_fmt(self.height - 1.6)}" rx="14" '
            f'fill="{PALETTE["canvas_bg"]}" stroke="{PALETTE["canvas_border"]}" '
            f'stroke-width="1.2"/>',
            *self.body,
            "</svg>",
            "",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reusable vector chemistry, materials, biology, and emblem illustrations
# ---------------------------------------------------------------------------


def draw_nucleus_emblem(svg: SVGCanvas, cx: float, cy: float, r: float = 22.0) -> None:
    """Draw the C3-symmetric Nucleus orbital emblem harmonized with the palette."""
    svg.add_def(
        '<linearGradient id="nuc-badge-bg" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#1A2E31"/>'
        '<stop offset="55%" stop-color="#28585B"/>'
        '<stop offset="100%" stop-color="#387E80"/>'
        "</linearGradient>"
    )
    svg.add_def(
        '<radialGradient id="nuc-core-grad" cx="35%" cy="35%" r="65%">'
        '<stop offset="0%" stop-color="#FFFFFF"/>'
        '<stop offset="65%" stop-color="#CFEAE6"/>'
        '<stop offset="100%" stop-color="#76B9BA"/>'
        "</radialGradient>"
    )
    size = r * 2.0
    svg.rect(
        cx - r,
        cy - r,
        size,
        size,
        rx=r * 0.44,
        fill="url(#nuc-badge-bg)",
        stroke=PALETTE["teal_border"],
        stroke_width=1.1,
    )
    rx, ry = r * 0.68, r * 0.27
    electron_fills = ["#78CDD0", "#E5987B", "#E6C275"]
    for idx, angle in enumerate((-30, 90, 210)):
        svg.add(
            f'<g transform="translate({_fmt(cx)},{_fmt(cy)}) rotate({angle})">'
            f'<ellipse cx="0" cy="0" rx="{_fmt(rx)}" ry="{_fmt(ry)}" '
            f'fill="none" stroke="#E4F0ED" stroke-opacity="0.88" stroke-width="1.65"/>'
            f'<circle cx="{_fmt(rx * 0.80)}" cy="{_fmt(-ry * 0.56)}" r="{_fmt(r * 0.125)}" '
            f'fill="{electron_fills[idx]}" stroke="#1A2E31" stroke-width="0.9"/>'
            f"</g>"
        )
    svg.circle(
        cx,
        cy,
        r * 0.20,
        fill="url(#nuc-core-grad)",
        stroke="#1A2E31",
        stroke_width=1.0,
    )


def draw_molecule_icon(
    svg: SVGCanvas, cx: float, cy: float, scale: float = 1.0
) -> None:
    """Draw a substituted aromatic heterocycle with heteroatom spheres."""
    s = scale
    ring_r = 10.5 * s
    ring_cx = cx - 6.0 * s
    pts = []
    for k in range(6):
        ang = math.radians(60 * k - 30)
        pts.append((ring_cx + ring_r * math.cos(ang), cy + ring_r * math.sin(ang)))
    # Ring bonds
    ring_d = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in pts) + " Z"
    svg.path(ring_d, stroke=PALETTE["muted"], stroke_width=1.5 * s)
    # Substituent chain off vertex 0 (upper-right)
    p0 = pts[0]
    p1 = (p0[0] + 8.5 * s, p0[1] - 4.2 * s)
    p2 = (p1[0] + 8.2 * s, p1[1] + 5.2 * s)
    p3 = (p2[0] + 7.5 * s, p2[1] - 4.2 * s)
    svg.path(
        f"M {_fmt(p0[0])} {_fmt(p0[1])} L {_fmt(p1[0])} {_fmt(p1[1])} "
        f"L {_fmt(p2[0])} {_fmt(p2[1])} L {_fmt(p3[0])} {_fmt(p3[1])}",
        stroke=PALETTE["muted"],
        stroke_width=1.5 * s,
    )
    # Ring atoms
    for idx, (px, py) in enumerate(pts):
        col = PALETTE["clay"] if idx == 3 else PALETTE["teal"]
        svg.circle(
            px, py, 2.7 * s, fill=col, stroke=PALETTE["white"], stroke_width=0.7 * s
        )
    svg.circle(
        p1[0],
        p1[1],
        2.7 * s,
        fill=PALETTE["teal"],
        stroke=PALETTE["white"],
        stroke_width=0.7 * s,
    )
    svg.circle(
        p2[0],
        p2[1],
        2.8 * s,
        fill=PALETTE["clay"],
        stroke=PALETTE["white"],
        stroke_width=0.7 * s,
    )
    svg.circle(
        p3[0],
        p3[1],
        2.9 * s,
        fill=PALETTE["ochre"],
        stroke=PALETTE["white"],
        stroke_width=0.7 * s,
    )


def draw_crystal_icon(svg: SVGCanvas, cx: float, cy: float, scale: float = 1.0) -> None:
    """Draw a 3D isometric periodic unit cell with alternating lattice sites."""
    s = scale
    # Front face (c0..c3) and back face shifted up-right (d0..d3)
    w, h = 19.0 * s, 14.0 * s
    dx, dy = 8.5 * s, -6.5 * s
    x0, y0 = cx - (w + dx) / 2, cy + (h - dy) / 2 - h
    c = [(x0, y0 + h), (x0 + w, y0 + h), (x0 + w, y0), (x0, y0)]
    d = [(px + dx, py + dy) for px, py in c]
    # Back face & connecting edges
    back_d = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in d) + " Z"
    svg.path(back_d, stroke=PALETTE["line"], stroke_width=1.25 * s)
    for ci, di in zip(c, d):
        svg.line(
            ci[0], ci[1], di[0], di[1], stroke=PALETTE["line"], stroke_width=1.2 * s
        )
    # Front face
    front_d = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in c) + " Z"
    svg.path(front_d, stroke=PALETTE["muted"], stroke_width=1.45 * s)
    # Center body atom
    svg.circle(
        (c[0][0] + d[2][0]) / 2,
        (c[0][1] + d[2][1]) / 2,
        3.0 * s,
        fill=PALETTE["ochre"],
        stroke=PALETTE["white"],
        stroke_width=0.75 * s,
    )
    # Corner atoms
    for idx, (px, py) in enumerate(d):
        col = PALETTE["slate"] if idx % 2 == 0 else PALETTE["clay"]
        svg.circle(
            px, py, 2.5 * s, fill=col, stroke=PALETTE["white"], stroke_width=0.65 * s
        )
    for idx, (px, py) in enumerate(c):
        col = PALETTE["teal"] if idx % 2 == 0 else PALETTE["clay"]
        svg.circle(
            px, py, 2.7 * s, fill=col, stroke=PALETTE["white"], stroke_width=0.7 * s
        )


def draw_protein_icon(svg: SVGCanvas, cx: float, cy: float, scale: float = 1.0) -> None:
    """Draw a smooth multi-turn cartoon protein alpha-helix ribbon."""
    s = scale
    # Three diagonal helical ribbon loops with back/front layering
    for i in range(3):
        bx = cx - 12.0 * s + i * 9.5 * s
        # Back turn (muted clay/teal shadow)
        svg.path(
            f"M {_fmt(bx - 3.5*s)} {_fmt(cy + 8.5*s)} "
            f"C {_fmt(bx - 1.5*s)} {_fmt(cy + 11.5*s)}, "
            f"{_fmt(bx + 7.5*s)} {_fmt(cy - 11.5*s)}, "
            f"{_fmt(bx + 9.5*s)} {_fmt(cy - 8.0*s)}",
            stroke=PALETTE["clay_border"],
            stroke_width=3.6 * s,
            stroke_linecap="round",
        )
    for i in range(3):
        bx = cx - 14.0 * s + i * 9.5 * s
        # Front turn (rich clay ribbon with outline)
        svg.path(
            f"M {_fmt(bx)} {_fmt(cy - 8.2*s)} "
            f"C {_fmt(bx + 3.2*s)} {_fmt(cy - 10.5*s)}, "
            f"{_fmt(bx + 5.8*s)} {_fmt(cy + 10.5*s)}, "
            f"{_fmt(bx + 9.0*s)} {_fmt(cy + 8.2*s)}",
            stroke=PALETTE["clay_dark"],
            stroke_width=5.4 * s,
            stroke_linecap="round",
        )
        svg.path(
            f"M {_fmt(bx)} {_fmt(cy - 8.2*s)} "
            f"C {_fmt(bx + 3.2*s)} {_fmt(cy - 10.5*s)}, "
            f"{_fmt(bx + 5.8*s)} {_fmt(cy + 10.5*s)}, "
            f"{_fmt(bx + 9.0*s)} {_fmt(cy + 8.2*s)}",
            stroke=PALETTE["clay_fill"],
            stroke_width=3.0 * s,
            stroke_linecap="round",
        )
    # Terminal strand tails
    svg.path(
        f"M {_fmt(cx - 19*s)} {_fmt(cy - 3*s)} Q {_fmt(cx - 16*s)} {_fmt(cy - 8*s)} {_fmt(cx - 14*s)} {_fmt(cy - 8.2*s)}",
        stroke=PALETTE["clay"],
        stroke_width=2.0 * s,
    )
    svg.path(
        f"M {_fmt(cx + 14.2*s)} {_fmt(cy + 8.2*s)} Q {_fmt(cx + 17.5*s)} {_fmt(cy + 7*s)} {_fmt(cx + 19.5*s)} {_fmt(cy + 2.5*s)}",
        stroke=PALETTE["clay"],
        stroke_width=2.0 * s,
    )


def draw_pocket_icon(svg: SVGCanvas, cx: float, cy: float, scale: float = 1.0) -> None:
    """Draw a curved protein pocket ribbon cradling a small-molecule ligand."""
    s = scale
    # Pocket ribbon cradling the lower arc
    ribbon_d = (
        f"M {_fmt(cx - 21*s)} {_fmt(cy - 7*s)} "
        f"C {_fmt(cx - 14*s)} {_fmt(cy - 10*s)}, {_fmt(cx - 10*s)} {_fmt(cy - 6*s)}, {_fmt(cx - 10*s)} {_fmt(cy + 1*s)} "
        f"C {_fmt(cx - 10*s)} {_fmt(cy + 10*s)}, {_fmt(cx - 5*s)} {_fmt(cy + 12*s)}, {_fmt(cx + 1*s)} {_fmt(cy + 12*s)} "
        f"C {_fmt(cx + 9*s)} {_fmt(cy + 12*s)}, {_fmt(cx + 13*s)} {_fmt(cy + 6*s)}, {_fmt(cx + 21*s)} {_fmt(cy + 5.5*s)} "
        f"L {_fmt(cx + 21*s)} {_fmt(cy + 9.5*s)} "
        f"C {_fmt(cx + 14*s)} {_fmt(cy + 10*s)}, {_fmt(cx + 10*s)} {_fmt(cy + 16*s)}, {_fmt(cx + 0.5*s)} {_fmt(cy + 16*s)} "
        f"C {_fmt(cx - 9*s)} {_fmt(cy + 16*s)}, {_fmt(cx - 14.5*s)} {_fmt(cy + 9.5*s)}, {_fmt(cx - 14.5*s)} {_fmt(cy + 1*s)} "
        f"C {_fmt(cx - 14.5*s)} {_fmt(cy - 3.5*s)}, {_fmt(cx - 17*s)} {_fmt(cy - 3.5*s)}, {_fmt(cx - 21*s)} {_fmt(cy - 2.5*s)} Z"
    )
    svg.path(
        ribbon_d,
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal"],
        stroke_width=1.15 * s,
    )
    # Docked ligand ring inside pocket
    lig_cx, lig_cy = cx - 0.5 * s, cy - 1.5 * s
    r = 6.2 * s
    pts = [
        (
            lig_cx + r * math.cos(math.radians(60 * k)),
            lig_cy + r * math.sin(math.radians(60 * k)),
        )
        for k in range(6)
    ]
    svg.path(
        "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in pts) + " Z",
        stroke=PALETTE["ochre"],
        stroke_width=1.45 * s,
    )
    tail = (pts[0][0] + 6.8 * s, pts[0][1] - 3.0 * s)
    svg.line(
        pts[0][0],
        pts[0][1],
        tail[0],
        tail[1],
        stroke=PALETTE["ochre"],
        stroke_width=1.45 * s,
    )
    for idx, (px, py) in enumerate(pts):
        col = PALETTE["clay"] if idx == 1 else PALETTE["ochre"]
        svg.circle(
            px, py, 2.1 * s, fill=col, stroke=PALETTE["white"], stroke_width=0.55 * s
        )
    svg.circle(
        tail[0],
        tail[1],
        2.3 * s,
        fill=PALETTE["clay"],
        stroke=PALETTE["white"],
        stroke_width=0.55 * s,
    )


def draw_rna_icon(svg: SVGCanvas, cx: float, cy: float, scale: float = 1.0) -> None:
    """Draw a clean RNA stem-loop hairpin with base-pair rungs."""
    s = scale
    # Base-pair rungs along horizontal stem (left to right)
    for i in range(4):
        rx = cx - 15.0 * s + i * 5.8 * s
        col = PALETTE["teal"] if i % 2 == 0 else PALETTE["clay"]
        svg.line(rx, cy - 6.0 * s, rx, cy + 6.0 * s, stroke=col, stroke_width=1.5 * s)
    # Continuous sugar-phosphate backbone forming stem + loop on right
    stem_loop = (
        f"M {_fmt(cx - 19*s)} {_fmt(cy - 6.5*s)} "
        f"L {_fmt(cx + 5*s)} {_fmt(cy - 6.5*s)} "
        f"C {_fmt(cx + 15.5*s)} {_fmt(cy - 11.5*s)}, "
        f"{_fmt(cx + 21.5*s)} {_fmt(cy - 5.5*s)}, "
        f"{_fmt(cx + 21.5*s)} {_fmt(cy)} "
        f"C {_fmt(cx + 21.5*s)} {_fmt(cy + 5.5*s)}, "
        f"{_fmt(cx + 15.5*s)} {_fmt(cy + 11.5*s)}, "
        f"{_fmt(cx + 5*s)} {_fmt(cy + 6.5*s)} "
        f"L {_fmt(cx - 19*s)} {_fmt(cy + 6.5*s)}"
    )
    svg.path(stem_loop, stroke=PALETTE["slate"], stroke_width=2.3 * s)
    # Unpaired loop nucleotides
    for ang in (-55, 0, 55):
        rad = math.radians(ang)
        px = cx + 11.5 * s + 9.8 * s * math.cos(rad)
        py = cy + 7.5 * s * math.sin(rad)
        svg.circle(
            px,
            py,
            2.0 * s,
            fill=PALETTE["ochre"],
            stroke=PALETTE["white"],
            stroke_width=0.5 * s,
        )


def draw_electrolyte_icon(
    svg: SVGCanvas, cx: float, cy: float, scale: float = 1.0
) -> None:
    """Draw separated cation/anion pair surrounded by tiny solvent motifs."""
    s = scale
    # Cation (+)
    svg.circle(
        cx - 7.5 * s,
        cy,
        5.4 * s,
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal"],
        stroke_width=1.1 * s,
    )
    svg.line(
        cx - 9.8 * s,
        cy,
        cx - 5.2 * s,
        cy,
        stroke=PALETTE["teal_dark"],
        stroke_width=1.25 * s,
    )
    svg.line(
        cx - 7.5 * s,
        cy - 2.3 * s,
        cx - 7.5 * s,
        cy + 2.3 * s,
        stroke=PALETTE["teal_dark"],
        stroke_width=1.25 * s,
    )
    # Anion (-)
    svg.circle(
        cx + 8.5 * s,
        cy,
        5.4 * s,
        fill=PALETTE["clay_fill"],
        stroke=PALETTE["clay"],
        stroke_width=1.1 * s,
    )
    svg.line(
        cx + 6.2 * s,
        cy,
        cx + 10.8 * s,
        cy,
        stroke=PALETTE["clay_dark"],
        stroke_width=1.25 * s,
    )
    # Tiny solvent triads
    for ox, oy, ang in (
        (-17.5, -5.0, 28),
        (-11.5, 8.2, 165),
        (1.0, -7.8, -18),
        (18.5, 5.5, 200),
    ):
        sx, sy = cx + ox * s, cy + oy * s
        svg.add(
            f'<g transform="translate({_fmt(sx)},{_fmt(sy)}) rotate({ang})">'
            f'<path d="M {_fmt(-3.2*s)} {_fmt(-2.4*s)} L 0 0 L {_fmt(3.2*s)} {_fmt(-2.4*s)}" '
            f'fill="none" stroke="{PALETTE["muted"]}" stroke-width="{_fmt(1.0*s)}" stroke-linecap="round"/>'
            f'<circle cx="0" cy="0" r="{_fmt(1.6*s)}" fill="{PALETTE["clay"]}"/>'
            f"</g>"
        )


def draw_metal_complex_icon(
    svg: SVGCanvas, cx: float, cy: float, scale: float = 1.0
) -> None:
    """Draw a central transition metal coordinated by four donor ligands."""
    s = scale
    donors = [(-11.5, -5.5), (11.5, -5.5), (-11.5, 5.5), (11.5, 5.5)]
    for dx, dy in donors:
        px, py = cx + dx * s, cy + dy * s
        ox = cx + (dx + (-6.5 if dx < 0 else 6.5)) * s
        oy = cy + (dy * 0.45) * s
        svg.line(cx, cy, px, py, stroke=PALETTE["muted"], stroke_width=1.35 * s)
        svg.line(px, py, ox, oy, stroke=PALETTE["muted"], stroke_width=1.25 * s)
        svg.circle(
            px,
            py,
            2.3 * s,
            fill=PALETTE["clay"],
            stroke=PALETTE["white"],
            stroke_width=0.55 * s,
        )
    svg.circle(
        cx,
        cy,
        3.8 * s,
        fill=PALETTE["ochre"],
        stroke=PALETTE["white"],
        stroke_width=0.8 * s,
    )


def draw_transition_state_icon(
    svg: SVGCanvas, cx: float, cy: float, scale: float = 1.0
) -> None:
    """Draw a transition state motif with partial dashed bonds and brackets."""
    s = scale
    svg.path(
        f"M {_fmt(cx - 12.5*s)} {_fmt(cy + 1.5*s)} L {_fmt(cx)} {_fmt(cy - 2.2*s)} "
        f"L {_fmt(cx + 12.5*s)} {_fmt(cy + 1.5*s)}",
        stroke=PALETTE["muted"],
        stroke_width=1.45 * s,
        stroke_dasharray=f"{_fmt(2.5*s)} {_fmt(2.0*s)}",
    )
    svg.circle(
        cx - 12.5 * s,
        cy + 1.5 * s,
        2.8 * s,
        fill=PALETTE["clay"],
        stroke=PALETTE["white"],
        stroke_width=0.6 * s,
    )
    svg.circle(
        cx,
        cy - 2.2 * s,
        2.6 * s,
        fill=PALETTE["teal"],
        stroke=PALETTE["white"],
        stroke_width=0.6 * s,
    )
    svg.circle(
        cx + 12.5 * s,
        cy + 1.5 * s,
        2.8 * s,
        fill=PALETTE["clay"],
        stroke=PALETTE["white"],
        stroke_width=0.6 * s,
    )
    # Square brackets
    for sign in (-1, 1):
        bx = cx + sign * 18.8 * s
        inward = bx - sign * 3.0 * s
        svg.path(
            f"M {_fmt(inward)} {_fmt(cy - 7.5*s)} L {_fmt(bx)} {_fmt(cy - 7.5*s)} "
            f"L {_fmt(bx)} {_fmt(cy + 7.5*s)} L {_fmt(inward)} {_fmt(cy + 7.5*s)}",
            stroke=PALETTE["muted"],
            stroke_width=1.1 * s,
        )
    # Crisp vector double dagger at top right
    dx, dy = cx + 22.8 * s, cy - 6.0 * s
    svg.line(
        dx, dy - 3.6 * s, dx, dy + 3.6 * s, stroke=PALETTE["ink"], stroke_width=1.05 * s
    )
    svg.line(
        dx - 2.3 * s,
        dy - 1.5 * s,
        dx + 2.3 * s,
        dy - 1.5 * s,
        stroke=PALETTE["ink"],
        stroke_width=1.05 * s,
    )
    svg.line(
        dx - 2.3 * s,
        dy + 1.5 * s,
        dx + 2.3 * s,
        dy + 1.5 * s,
        stroke=PALETTE["ink"],
        stroke_width=1.05 * s,
    )


# ---------------------------------------------------------------------------
# Figure 1: Nucleus Monorepo Overview
# ---------------------------------------------------------------------------


def build_nucleus_overview() -> str:
    """Build docs/images/nucleus_overview.svg."""
    svg = SVGCanvas(
        width=1280,
        height=700,
        title="Nucleus Monorepo Overview",
        description=(
            "Architecture of the Nucleus monorepo uniting atomistic domains "
            "(molecules, periodic crystals, proteins, and drug-binding pockets), "
            "Zatom-2 multiscale foundation modeling, the Zevals cross-domain "
            "evaluation suite, shared Nucleus core utilities and CLI, and "
            "downstream research workflows."
        ),
    )

    # --- Masthead Header ---
    draw_nucleus_emblem(svg, cx=56, cy=50, r=22)
    svg.rich_text(
        92,
        46,
        '<tspan font-weight="800" font-size="22" fill="#192C2E">Nucleus</tspan>'
        '<tspan dx="9" font-size="16" fill="#889396">&#x2014;</tspan>'
        '<tspan dx="9" font-weight="600" font-size="16.5" fill="#253A3C">'
        "Atomistic Foundation Modeling &amp; Cross-Domain Evaluation</tspan>",
    )
    svg.text(
        92,
        68,
        "Shared monorepo uniting Zatom-2 multiscale pretraining, verified Hugging Face checkpoints, and the Zevals benchmark suite",
        size=12,
        weight=400,
        fill=PALETTE["muted"],
    )
    svg.pill(
        904,
        36,
        92,
        26,
        "ICLR 2027",
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal_border"],
        text_color=PALETTE["teal_dark"],
        size=10.8,
        weight=700,
    )
    svg.pill(
        1004,
        36,
        122,
        26,
        "zatom-nucleus",
        fill=PALETTE["slate_fill"],
        stroke=PALETTE["slate_border"],
        text_color=PALETTE["slate_dark"],
        size=10.5,
        weight=600,
        mono=True,
    )
    svg.pill(
        1134,
        36,
        120,
        26,
        "25 Checkpoints",
        fill=PALETTE["ochre_fill"],
        stroke=PALETTE["ochre_border"],
        text_color=PALETTE["ochre_dark"],
        size=10.5,
        weight=600,
    )
    svg.line(26, 86, 1254, 86, stroke=PALETTE["divider"], stroke_width=1.2)

    # --- Column 1: Atomistic Domains (x: 26..260, w: 234) ---
    svg.section_panel(26, 102, 234, 574, "Atomistic Domains", PALETTE["muted"])
    domains = [
        (
            "Molecules",
            "OMol25 (4M) · GEOM · QM9",
            "Drug-like, electrolytes, metals",
            PALETTE["teal"],
            draw_molecule_icon,
        ),
        (
            "Periodic Crystals",
            "OMat24 (1M) · MP20",
            "3D unit cells & fractional coords",
            PALETTE["slate"],
            draw_crystal_icon,
        ),
        (
            "Proteins",
            "SCOPe-2k Transfer",
            "All-atom de novo backbones",
            PALETTE["clay"],
            draw_protein_icon,
        ),
        (
            "Binding Pockets",
            "SPINDR Ligand Binders",
            "Pockets shaped around ligands",
            PALETTE["ochre"],
            draw_pocket_icon,
        ),
    ]
    dom_y0 = 152
    dom_h = 112
    dom_gap = 14
    dom_mids: list[float] = []
    for idx, (name, dataset, desc, accent, icon_fn) in enumerate(domains):
        cy_top = dom_y0 + idx * (dom_h + dom_gap)
        dom_mids.append(cy_top + dom_h / 2)
        svg.card(40, cy_top, 206, dom_h, rx=8, accent_left=accent)
        icon_fn(svg, 143, cy_top + 32, scale=0.95)
        svg.text(
            143,
            cy_top + 69,
            name,
            size=12.5,
            weight=700,
            fill=PALETTE["ink_strong"],
            anchor="middle",
        )
        svg.text(
            143,
            cy_top + 86,
            dataset,
            size=10.3,
            weight=600,
            fill=accent,
            anchor="middle",
        )
        svg.text(
            143,
            cy_top + 101,
            desc,
            size=9.8,
            weight=400,
            fill=PALETTE["muted"],
            anchor="middle",
        )
    svg.text(
        143,
        663,
        "Unified all-atom & residue tokens",
        size=10.0,
        weight=500,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    # --- Column 2: Nucleus Monorepo Core (x: 292..988, w: 696) ---
    svg.section_panel(
        292,
        102,
        696,
        574,
        "Nucleus Monorepo (zatom-nucleus)",
        PALETTE["teal"],
        bg=PALETTE["panel_sage"],
        border=PALETTE["panel_sage_border"],
    )

    # Left Pillar: Zatom-2 (x: 308..618, w: 310, y: 152..458, h: 306)
    z_x, z_y, z_w, z_h = 308, 152, 310, 306
    svg.card(
        z_x,
        z_y,
        z_w,
        z_h,
        rx=9,
        fill=PALETTE["white"],
        stroke=PALETTE["teal_border"],
        stroke_width=1.3,
    )
    svg.rect(z_x + 1, z_y + 1, z_w - 2, 36, rx=8, fill=PALETTE["teal_fill"])
    svg.rect(z_x + 1, z_y + 24, z_w - 2, 13, fill=PALETTE["teal_fill"])
    svg.line(
        z_x + 1,
        z_y + 37,
        z_x + z_w - 1,
        z_y + 37,
        stroke=PALETTE["teal_border"],
        stroke_width=0.9,
    )
    svg.text(
        z_x + 14, z_y + 24, "Zatom-2", size=14, weight=800, fill=PALETTE["teal_dark"]
    )
    svg.pill(
        z_x + z_w - 116,
        z_y + 8,
        104,
        21,
        "models/zatom2/",
        fill=PALETTE["white"],
        stroke=PALETTE["teal_border"],
        text_color=PALETTE["teal_dark"],
        size=9.5,
        weight=600,
        mono=True,
        rx=5,
    )
    svg.text(
        z_x + z_w / 2,
        z_y + 56,
        "Multiscale Atomistic Foundation Model (70M / 140M / 270M)",
        size=10.2,
        weight=500,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    # Mini schematic of Zatom-2 backbone inside Zatom-2 pillar
    svg.rect(
        z_x + 14,
        z_y + 68,
        z_w - 28,
        96,
        rx=7,
        fill=PALETTE["panel_sage"],
        stroke=PALETTE["panel_sage_border"],
        stroke_width=0.9,
    )
    # Initializer bar
    svg.rect(
        z_x + 28,
        z_y + 77,
        z_w - 56,
        26,
        rx=5,
        fill=PALETTE["clay_fill"],
        stroke=PALETTE["clay_border"],
        stroke_width=0.9,
    )
    svg.text(
        z_x + z_w / 2,
        z_y + 94,
        "ZatomInitializer  (static atom + token context)",
        size=9.6,
        weight=600,
        fill=PALETTE["clay_dark"],
        anchor="middle",
    )
    # Dotted arrows down
    for ax in (z_x + 65, z_x + 155, z_x + 245):
        svg.line(
            ax,
            z_y + 103,
            ax,
            z_y + 115,
            stroke=PALETTE["teal"],
            stroke_width=1.0,
            stroke_dasharray="2 2.5",
        )
    # 3 U-net blocks
    svg.rect(
        z_x + 24,
        z_y + 117,
        76,
        36,
        rx=5,
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal_border"],
        stroke_width=0.9,
    )
    svg.text(
        z_x + 62,
        z_y + 132,
        "Atom Enc",
        size=9.5,
        weight=700,
        fill=PALETTE["ink"],
        anchor="middle",
    )
    svg.text(
        z_x + 62,
        z_y + 145,
        "3L local",
        size=8.6,
        weight=500,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    svg.rect(
        z_x + 114,
        z_y + 117,
        82,
        36,
        rx=5,
        fill=PALETTE["teal"],
        stroke=PALETTE["teal_dark"],
        stroke_width=0.9,
    )
    svg.text(
        z_x + 155,
        z_y + 132,
        "Token Trunk",
        size=9.5,
        weight=700,
        fill=PALETTE["white"],
        anchor="middle",
    )
    svg.text(
        z_x + 155,
        z_y + 145,
        "N L global",
        size=8.6,
        weight=500,
        fill=PALETTE["teal_fill"],
        anchor="middle",
    )

    svg.rect(
        z_x + 210,
        z_y + 117,
        76,
        36,
        rx=5,
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal_border"],
        stroke_width=0.9,
    )
    svg.text(
        z_x + 248,
        z_y + 132,
        "Atom Dec",
        size=9.5,
        weight=700,
        fill=PALETTE["ink"],
        anchor="middle",
    )
    svg.text(
        z_x + 248,
        z_y + 145,
        "3L local",
        size=8.6,
        weight=500,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    svg.line(
        z_x + 100,
        z_y + 135,
        z_x + 112,
        z_y + 135,
        stroke=PALETTE["ink"],
        stroke_width=1.1,
        marker_end="ink",
    )
    svg.line(
        z_x + 196,
        z_y + 135,
        z_x + 208,
        z_y + 135,
        stroke=PALETTE["ink"],
        stroke_width=1.1,
        marker_end="ink",
    )

    # 3 joint tasks
    svg.text(
        z_x + 16,
        z_y + 183,
        "Three Joint Capabilities",
        size=10.2,
        weight=700,
        fill=PALETTE["ink_strong"],
    )
    svg.pill(
        z_x + 14,
        z_y + 192,
        88,
        24,
        "Generation",
        fill=PALETTE["teal_soft"],
        stroke=PALETTE["teal_border"],
        text_color=PALETTE["teal_dark"],
        size=9.7,
        weight=600,
    )
    svg.pill(
        z_x + 108,
        z_y + 192,
        92,
        24,
        "3D Struct.",
        fill=PALETTE["clay_soft"],
        stroke=PALETTE["clay_border"],
        text_color=PALETTE["clay_dark"],
        size=9.7,
        weight=600,
    )
    svg.pill(
        z_x + 206,
        z_y + 192,
        90,
        24,
        "Energy & F",
        fill=PALETTE["ochre_soft"],
        stroke=PALETTE["ochre_border"],
        text_color=PALETTE["ochre_dark"],
        size=9.7,
        weight=600,
    )

    # Bullets
    svg.text(
        z_x + 16,
        z_y + 235,
        "• Flow matching + RFdiffusion3-style sampling & Force CFG",
        size=9.9,
        weight=400,
        fill=PALETTE["ink"],
    )
    svg.text(
        z_x + 16,
        z_y + 252,
        "• Distogram recycling · 5M pretraining → bio transfer",
        size=9.9,
        weight=400,
        fill=PALETTE["ink"],
    )

    # CLI footer bar
    svg.rect(
        z_x + 14,
        z_y + 266,
        z_w - 28,
        28,
        rx=6,
        fill=PALETTE["panel_warm"],
        stroke=PALETTE["panel_warm_border"],
        stroke_width=0.9,
    )
    svg.text(
        z_x + z_w / 2,
        z_y + 283.5,
        "zatom2 design · evaluate-mlip · evaluate-generation",
        size=8.5,
        weight=600,
        fill=PALETTE["teal_dark"],
        anchor="middle",
        mono=True,
    )

    # Right Pillar: Zevals (x: 662..972, w: 310, y: 152..458, h: 306)
    e_x, e_y, e_w, e_h = 662, 152, 310, 306
    svg.card(
        e_x,
        e_y,
        e_w,
        e_h,
        rx=9,
        fill=PALETTE["white"],
        stroke=PALETTE["ochre_border"],
        stroke_width=1.3,
    )
    svg.rect(e_x + 1, e_y + 1, e_w - 2, 36, rx=8, fill=PALETTE["ochre_fill"])
    svg.rect(e_x + 1, e_y + 24, e_w - 2, 13, fill=PALETTE["ochre_fill"])
    svg.line(
        e_x + 1,
        e_y + 37,
        e_x + e_w - 1,
        e_y + 37,
        stroke=PALETTE["ochre_border"],
        stroke_width=0.9,
    )
    svg.text(
        e_x + 14, e_y + 24, "Zevals", size=14, weight=800, fill=PALETTE["ochre_dark"]
    )
    svg.pill(
        e_x + e_w - 116,
        e_y + 8,
        104,
        21,
        "models/zevals/",
        fill=PALETTE["white"],
        stroke=PALETTE["ochre_border"],
        text_color=PALETTE["ochre_dark"],
        size=9.5,
        weight=600,
        mono=True,
        rx=5,
    )
    svg.text(
        e_x + e_w / 2,
        e_y + 56,
        "Cross-Domain Evaluation Suite (ZevalSuite · Hydra)",
        size=10.2,
        weight=500,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    # 5 Modality cards inside Zevals pillar
    svg.rect(
        e_x + 14,
        e_y + 68,
        e_w - 28,
        128,
        rx=7,
        fill=PALETTE["ochre_soft"],
        stroke=PALETTE["ochre_border"],
        stroke_width=0.9,
    )
    mod_items = [
        (
            e_x + 22,
            e_y + 77,
            86,
            50,
            "Molecules",
            "PoseBusters · UMA",
            PALETTE["teal_fill"],
            PALETTE["teal_border"],
            PALETTE["teal_dark"],
        ),
        (
            e_x + 113,
            e_y + 77,
            86,
            50,
            "Materials",
            "LeMat-GB · SUN",
            PALETTE["slate_fill"],
            PALETTE["slate_border"],
            PALETTE["slate_dark"],
        ),
        (
            e_x + 204,
            e_y + 77,
            84,
            50,
            "Proteins",
            "ESMFold2 · MPNN",
            PALETTE["clay_fill"],
            PALETTE["clay_border"],
            PALETTE["clay_dark"],
        ),
        (
            e_x + 22,
            e_y + 135,
            130,
            50,
            "RNA",
            "Boltz-2 · NA-MPNN · USalign",
            PALETTE["slate_fill"],
            PALETTE["slate_border"],
            PALETTE["slate_dark"],
        ),
        (
            e_x + 158,
            e_y + 135,
            130,
            50,
            "Ligands & ipSAE2",
            "Dock RMSD · PAE interfaces",
            PALETTE["ochre_fill"],
            PALETTE["ochre_border"],
            PALETTE["ochre_dark"],
        ),
    ]
    for mx, my, mw, mh, mtitle, msub, mfill, mstroke, mcol in mod_items:
        svg.rect(
            mx,
            my,
            mw,
            mh,
            rx=5,
            fill=PALETTE["white"],
            stroke=mstroke,
            stroke_width=0.9,
        )
        svg.rect(mx + 1, my + 1, mw - 2, 18, rx=4, fill=mfill)
        svg.text(
            mx + mw / 2,
            my + 13.5,
            mtitle,
            size=9.3,
            weight=700,
            fill=mcol,
            anchor="middle",
        )
        svg.text(
            mx + mw / 2,
            my + 37,
            msub,
            size=8.4,
            weight=500,
            fill=PALETTE["muted"],
            anchor="middle",
        )

    # Bullets
    svg.text(
        e_x + 16,
        e_y + 216,
        "• Isolated optional oracle stacks & explicit zevals setup",
        size=9.9,
        weight=400,
        fill=PALETTE["ink"],
    )
    svg.text(
        e_x + 16,
        e_y + 234,
        "• Training-loop reusable (construct once, eval per epoch)",
        size=9.9,
        weight=400,
        fill=PALETTE["ink"],
    )
    svg.text(
        e_x + 16,
        e_y + 252,
        "• Flat W&B / JSON reports + explicit metric_status.json",
        size=9.9,
        weight=400,
        fill=PALETTE["ink"],
    )

    # CLI footer bar
    svg.rect(
        e_x + 14,
        e_y + 266,
        e_w - 28,
        28,
        rx=6,
        fill=PALETTE["panel_warm"],
        stroke=PALETTE["panel_warm_border"],
        stroke_width=0.9,
    )
    svg.text(
        e_x + e_w / 2,
        e_y + 284,
        "zevals evaluate · setup · ipsae2",
        size=9.5,
        weight=600,
        fill=PALETTE["ochre_dark"],
        anchor="middle",
        mono=True,
    )

    # Bidirectional arrows between Zatom-2 and Zevals (x: 618..662)
    svg.line(
        620, 282, 659, 282, stroke=PALETTE["teal"], stroke_width=1.6, marker_end="teal"
    )
    svg.text(
        640, 274, "3D", size=9.0, weight=700, fill=PALETTE["teal_dark"], anchor="middle"
    )
    svg.line(
        660,
        316,
        621,
        316,
        stroke=PALETTE["ochre"],
        stroke_width=1.5,
        stroke_dasharray="3 2.5",
        marker_end="ochre",
    )
    svg.text(
        640,
        331,
        "eval",
        size=9.0,
        weight=700,
        fill=PALETTE["ochre_dark"],
        anchor="middle",
    )

    # Vertical bidirectional arrows between Shared Foundation & Upper Pillars
    for cx_arr in (463, 817):
        svg.line(
            cx_arr,
            488,
            cx_arr,
            461,
            stroke=PALETTE["clay"],
            stroke_width=1.5,
            stroke_dasharray="3 2.5",
            marker_end="clay",
            marker_start="clay",
        )
    svg.pill(
        566,
        463,
        148,
        21,
        "Shared Core & Registry",
        fill=PALETTE["clay_soft"],
        stroke=PALETTE["clay_border"],
        text_color=PALETTE["clay_dark"],
        size=9.5,
        weight=600,
    )

    # Lower Tier: Shared Nucleus Infrastructure (x: 308..972, w: 664, y: 490..662, h: 172)
    f_x, f_y, f_w, f_h = 308, 490, 664, 172
    svg.card(
        f_x,
        f_y,
        f_w,
        f_h,
        rx=9,
        fill=PALETTE["white"],
        stroke=PALETTE["clay_border"],
        stroke_width=1.3,
    )
    svg.rect(f_x + 1, f_y + 1, f_w - 2, 34, rx=8, fill=PALETTE["clay_fill"])
    svg.rect(f_x + 1, f_y + 22, f_w - 2, 13, fill=PALETTE["clay_fill"])
    svg.line(
        f_x + 1,
        f_y + 35,
        f_x + f_w - 1,
        f_y + 35,
        stroke=PALETTE["clay_border"],
        stroke_width=0.9,
    )
    svg.text(
        f_x + 14,
        f_y + 22.5,
        "Shared Nucleus Infrastructure & CLI",
        size=13,
        weight=800,
        fill=PALETTE["clay_dark"],
    )
    svg.text(
        f_x + f_w - 14,
        f_y + 22,
        "src/nucleus/  ·  src/nucleus_cli/  ·  data/  ·  scripts/  ·  tests/",
        size=9.6,
        weight=600,
        fill=PALETTE["clay_dark"],
        anchor="end",
        mono=True,
    )

    core_cards = [
        (
            "Model Building Blocks",
            "src/nucleus/model/",
            "ZatomInitializer, layers,",
            "TransformerBackbone,",
            "CFM & EDM sampler",
            PALETTE["teal"],
        ),
        (
            "AtomWorks Pipelines",
            "src/nucleus/transforms/",
            "Molecule, crystal, polymer,",
            "charge/spin, bond graphs,",
            "ligand & motif transforms",
            PALETTE["slate"],
        ),
        (
            "Training & Repro",
            "trainers/ · scripts/ · data/",
            "Fabric trainers, losses,",
            "paper configs, frozen",
            "splits & property stats",
            PALETTE["ochre"],
        ),
        (
            "Checkpoint Registry",
            "src/nucleus_cli/",
            "nucleus list-available",
            "nucleus install <name>",
            "SHA-256 HF verification",
            PALETTE["clay"],
        ),
    ]
    sub_w = 154
    sub_gap = 8
    sub_x0 = f_x + 12
    sub_y = f_y + 46
    sub_h = 114
    for idx, (ctitle, cpath, l1, l2, l3, caccent) in enumerate(core_cards):
        sx = sub_x0 + idx * (sub_w + sub_gap)
        svg.card(
            sx,
            sub_y,
            sub_w,
            sub_h,
            rx=7,
            fill=PALETTE["panel_warm"],
            stroke=PALETTE["panel_warm_border"],
            accent_top=caccent,
        )
        svg.text(
            sx + sub_w / 2,
            sub_y + 22,
            ctitle,
            size=10.5,
            weight=700,
            fill=PALETTE["ink_strong"],
            anchor="middle",
        )
        svg.text(
            sx + sub_w / 2,
            sub_y + 37,
            cpath,
            size=8.0,
            weight=600,
            fill=caccent,
            anchor="middle",
            mono=True,
        )
        svg.line(
            sx + 12,
            sub_y + 45,
            sx + sub_w - 12,
            sub_y + 45,
            stroke=PALETTE["divider"],
            stroke_width=0.9,
        )
        svg.text(
            sx + sub_w / 2,
            sub_y + 62,
            l1,
            size=9.4,
            weight=400,
            fill=PALETTE["ink"],
            anchor="middle",
        )
        svg.text(
            sx + sub_w / 2,
            sub_y + 78,
            l2,
            size=9.4,
            weight=400,
            fill=PALETTE["ink"],
            anchor="middle",
        )
        svg.text(
            sx + sub_w / 2,
            sub_y + 94,
            l3,
            size=9.4,
            weight=400,
            fill=PALETTE["muted"],
            anchor="middle",
        )

    # --- Column 3: Research & Engineering Workflows (x: 1020..1254, w: 234) ---
    svg.section_panel(1020, 102, 234, 574, "Outputs & Workflows", PALETTE["clay"])
    workflows = [
        (
            "De Novo 3D Design",
            "zatom2 design",
            "Molecules, crystals, proteins",
            "& pockets with tunable force",
            PALETTE["teal"],
            PALETTE["teal_soft"],
            PALETTE["teal_border"],
        ),
        (
            "Structure & MLIP",
            "evaluate-mlip",
            "3D conformers from formula;",
            "single-pass energy & forces",
            PALETTE["clay"],
            PALETTE["clay_soft"],
            PALETTE["clay_border"],
        ),
        (
            "Cross-Domain Evals",
            "zevals evaluate",
            "Standardized benchmark logs,",
            "ipSAE2 & oracle status JSON",
            PALETTE["ochre"],
            PALETTE["ochre_soft"],
            PALETTE["ochre_border"],
        ),
        (
            "Paper & Docs Suite",
            "docs/ · zatom2/docs/",
            "ICLR 2027 reproduction,",
            "Mol* 3D viewer & Python API",
            PALETTE["slate"],
            PALETTE["slate_soft"],
            PALETTE["slate_border"],
        ),
    ]
    wf_mids: list[float] = []
    for idx, (wtitle, wcmd, wl1, wl2, wcol, wfill, wborder) in enumerate(workflows):
        wy = dom_y0 + idx * (dom_h + dom_gap)
        wf_mids.append(wy + dom_h / 2)
        svg.card(1034, wy, 206, dom_h, rx=8, accent_left=wcol)
        svg.text(
            1048, wy + 24, wtitle, size=12.0, weight=700, fill=PALETTE["ink_strong"]
        )
        svg.pill(
            1048,
            wy + 34,
            176,
            22,
            wcmd,
            fill=wfill,
            stroke=wborder,
            text_color=wcol,
            size=9.4,
            weight=600,
            mono=True,
            rx=5,
        )
        svg.text(1048, wy + 76, wl1, size=10.0, weight=400, fill=PALETTE["ink"])
        svg.text(1048, wy + 93, wl2, size=10.0, weight=400, fill=PALETTE["muted"])
    svg.text(
        1137,
        663,
        "uv sync --locked --extra all",
        size=9.6,
        weight=600,
        fill=PALETTE["muted"],
        anchor="middle",
        mono=True,
    )

    # --- Inter-column Collector Buses & Arrows ---
    # Col 1 -> Col 2 bus at x = 274
    for my in dom_mids:
        svg.line(246, my, 274, my, stroke=PALETTE["ink"], stroke_width=1.2)
    svg.line(
        274, dom_mids[0], 274, dom_mids[-1], stroke=PALETTE["ink"], stroke_width=1.2
    )
    svg.line(
        274, 305, 305, 305, stroke=PALETTE["ink"], stroke_width=1.45, marker_end="ink"
    )
    svg.line(
        274,
        576,
        305,
        576,
        stroke=PALETTE["clay"],
        stroke_width=1.35,
        stroke_dasharray="3 2.5",
        marker_end="clay",
    )

    # Col 2 -> Col 3 bus at x = 1004
    svg.line(972, 305, 1004, 305, stroke=PALETTE["ink"], stroke_width=1.35)
    svg.line(972, 576, 1004, 576, stroke=PALETTE["ink"], stroke_width=1.2)
    svg.line(
        1004, wf_mids[0], 1004, wf_mids[-1], stroke=PALETTE["ink"], stroke_width=1.2
    )
    for wy in wf_mids:
        svg.line(
            1004,
            wy,
            1031,
            wy,
            stroke=PALETTE["ink"],
            stroke_width=1.35,
            marker_end="ink",
        )

    return svg.render()


# ---------------------------------------------------------------------------
# Figure 2: Zatom-2 Multiscale Architecture Overview
# ---------------------------------------------------------------------------


def build_zatom2_overview() -> str:
    """Build models/zatom2/docs/static/images/zatom2_overview.svg."""
    svg = SVGCanvas(
        width=1280,
        height=700,
        title="Zatom-2 Multiscale Atomistic Foundation Model Overview",
        description=(
            "Zatom-2 architecture showing multi-domain pretraining (OMol25 4M "
            "and OMat24 1M) and biological transfer (SCOPe-2k and SPINDR), "
            "task-masked conditioning inputs, static ZatomInitializer, the "
            "U-shaped multiscale Transformer backbone (Atom Encoder, Global "
            "Token Trunk, Atom Decoder) with distogram recycling, three "
            "execution modes, and task-specific atom and token readouts."
        ),
    )

    # --- Header ---
    svg.rich_text(
        28,
        44,
        '<tspan font-weight="800" font-size="22" fill="#192C2E">Zatom-2</tspan>'
        '<tspan dx="9" font-size="16" fill="#889396">&#x2014;</tspan>'
        '<tspan dx="9" font-weight="600" font-size="16.5" fill="#253A3C">'
        "Multitask Pretraining on Atomistic Data across Domains</tspan>",
    )
    svg.text(
        28,
        66,
        "One multiscale flow-matching Transformer unifying de novo generation, 3D structure prediction, and energy & force estimation",
        size=12,
        weight=400,
        fill=PALETTE["muted"],
    )
    svg.pill(
        812,
        34,
        158,
        26,
        "OMol25 4M + OMat24 1M",
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal_border"],
        text_color=PALETTE["teal_dark"],
        size=10.2,
        weight=700,
    )
    svg.pill(
        978,
        34,
        142,
        26,
        "SCOPe-2k & SPINDR",
        fill=PALETTE["clay_fill"],
        stroke=PALETTE["clay_border"],
        text_color=PALETTE["clay_dark"],
        size=10.2,
        weight=700,
    )
    svg.pill(
        1128,
        34,
        126,
        26,
        "70M / 140M / 270M",
        fill=PALETTE["ochre_fill"],
        stroke=PALETTE["ochre_border"],
        text_color=PALETTE["ochre_dark"],
        size=10.2,
        weight=700,
    )
    svg.line(26, 84, 1254, 84, stroke=PALETTE["divider"], stroke_width=1.2)

    # --- Panel 1: Domains & Datasets (x: 24..198, w: 174) ---
    svg.section_panel(24, 98, 174, 580, "Domains", PALETTE["muted"])
    svg.text(
        111,
        152,
        "OMol25 (4M)",
        size=11.0,
        weight=700,
        fill=PALETTE["ink_strong"],
        anchor="middle",
    )

    omol_items = [
        ("Biomolecules", draw_pocket_icon, 176),
        ("Drug-like molecules", draw_molecule_icon, 236),
        ("Electrolytes", draw_electrolyte_icon, 296),
        ("Metal complexes", draw_metal_complex_icon, 354),
        ("Transition states", draw_transition_state_icon, 412),
    ]
    for label, icon_fn, iy in omol_items:
        icon_fn(svg, 111, iy, scale=0.82)
        svg.text(
            111,
            iy + 26,
            label,
            size=9.8,
            weight=500,
            fill=PALETTE["ink"],
            anchor="middle",
        )

    svg.line(42, 452, 180, 452, stroke=PALETTE["line"], stroke_width=0.9)
    svg.text(
        111,
        470,
        "OMat24 (1M)",
        size=11.0,
        weight=700,
        fill=PALETTE["ink_strong"],
        anchor="middle",
    )
    draw_crystal_icon(svg, 111, 498, scale=0.88)
    svg.text(
        111,
        526,
        "Periodic materials",
        size=9.8,
        weight=500,
        fill=PALETTE["ink"],
        anchor="middle",
    )

    svg.line(42, 540, 180, 540, stroke=PALETTE["line"], stroke_width=0.9)
    svg.text(
        111,
        558,
        "Biological Transfer",
        size=10.5,
        weight=700,
        fill=PALETTE["clay_dark"],
        anchor="middle",
    )
    svg.rect(
        38,
        568,
        146,
        44,
        rx=6,
        fill=PALETTE["clay_soft"],
        stroke=PALETTE["clay_border"],
        stroke_width=0.9,
    )
    draw_protein_icon(svg, 64, 590, scale=0.62)
    svg.text(88, 586, "SCOPe-2k", size=9.8, weight=700, fill=PALETTE["clay_dark"])
    svg.text(88, 601, "Protein folds", size=9.0, weight=400, fill=PALETTE["muted"])

    svg.rect(
        38,
        620,
        146,
        44,
        rx=6,
        fill=PALETTE["ochre_soft"],
        stroke=PALETTE["ochre_border"],
        stroke_width=0.9,
    )
    draw_pocket_icon(svg, 64, 642, scale=0.62)
    svg.text(88, 638, "SPINDR", size=9.8, weight=700, fill=PALETTE["ochre_dark"])
    svg.text(88, 653, "Ligand pockets", size=9.0, weight=400, fill=PALETTE["muted"])

    # --- Panel 2: Conditioning Inputs (x: 210..448, w: 238) ---
    svg.section_panel(210, 98, 238, 580, "Conditioning Inputs", PALETTE["clay"])
    # Mini legend
    svg.checkmark(284, 148, PALETTE["teal"], scale=0.85)
    svg.text(294, 152, "on", size=10.0, weight=600, fill=PALETTE["muted"])
    svg.dash_mark(336, 148, PALETTE["muted"], half_w=4.5)
    svg.text(347, 152, "off", size=10.0, weight=600, fill=PALETTE["muted"])

    cond_specs = [
        ("Domain & token map", True, True, True),
        ("Charge & spin (Mol.)", True, True, True),
        ("System force target", True, True, False),
        ("Atom / residue types", False, True, True),
        ("Bonds & motifs (Mol.)", False, True, False),
    ]
    cond_x, cond_w, cond_h, cond_gap = 224, 210, 62, 11
    cond_y0 = 166
    cond_mids: list[float] = []
    for idx, (label, g_on, s_on, m_on) in enumerate(cond_specs):
        cy_top = cond_y0 + idx * (cond_h + cond_gap)
        cond_mids.append(cy_top + cond_h / 2)
        svg.card(
            cond_x,
            cy_top,
            cond_w,
            cond_h,
            rx=7,
            fill=PALETTE["white"],
            stroke=PALETTE["line"],
        )
        svg.text(
            cond_x + cond_w / 2,
            cy_top + 23,
            label,
            size=11.3,
            weight=600,
            fill=PALETTE["ink_strong"],
            anchor="middle",
        )
        # Task strips: Gen., Struct., MLIP
        cols = [
            (cond_x + 36, "Gen.", g_on, PALETTE["teal"]),
            (cond_x + 106, "Struct.", s_on, PALETTE["clay"]),
            (cond_x + 174, "MLIP", m_on, PALETTE["ochre"]),
        ]
        for tx, tname, active, tcol in cols:
            svg.text(
                tx - 6,
                cy_top + 46,
                tname,
                size=9.3,
                weight=600,
                fill=tcol,
                anchor="middle",
            )
            if active:
                svg.checkmark(tx + 17, cy_top + 43, tcol, scale=0.82)
            else:
                svg.dash_mark(tx + 17, cy_top + 43, tcol, half_w=3.8)

    # Coordinate / Flow State Card (Clay highlight)
    flow_x, flow_y, flow_w, flow_h = 224, 540, 210, 100
    svg.card(
        flow_x,
        flow_y,
        flow_w,
        flow_h,
        rx=8,
        fill=PALETTE["clay_fill"],
        stroke=PALETTE["clay_border"],
        stroke_width=1.25,
    )
    svg.text(
        flow_x + flow_w / 2,
        flow_y + 23,
        "Coordinates & Flow Time",
        size=11.6,
        weight=700,
        fill=PALETTE["clay_dark"],
        anchor="middle",
    )
    svg.rich_text(
        flow_x + flow_w / 2,
        flow_y + 45,
        '<tspan font-weight="700" font-size="13" fill="#253A3C">x</tspan>'
        '<tspan dy="3" font-size="9.5" font-weight="600" fill="#253A3C">t</tspan>'
        '<tspan dy="-3" dx="7" font-size="12" fill="#5A6568">&amp;</tspan>'
        '<tspan dx="7" font-style="italic" font-weight="700" font-size="13" fill="#253A3C">t</tspan>',
        anchor="middle",
    )
    svg.line(
        flow_x + 18,
        flow_y + 58,
        flow_x + flow_w - 18,
        flow_y + 58,
        stroke=PALETTE["clay_border"],
        stroke_width=0.8,
    )
    svg.text(
        flow_x + flow_w / 2,
        flow_y + 75,
        "Noisy (t: 0 → 1) · Gen. & Struct.",
        size=9.5,
        weight=500,
        fill=PALETTE["ink"],
        anchor="middle",
    )
    svg.text(
        flow_x + flow_w / 2,
        flow_y + 90,
        "Clean t = 1  (single-pass MLIP)",
        size=9.5,
        weight=600,
        fill=PALETTE["ochre_dark"],
        anchor="middle",
    )
    svg.text(
        329,
        665,
        "Mol.: molecule only",
        size=9.8,
        weight=500,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    # --- Panel 3: Multitask Transformer Backbone (x: 478..914, w: 436) ---
    svg.section_panel(
        478,
        98,
        436,
        580,
        "Multitask Transformer Backbone",
        PALETTE["teal"],
        bg=PALETTE["panel_sage"],
        border=PALETTE["panel_sage_border"],
    )

    # Conditioning bus -> Input Initializer
    bus_x = 462
    for my in cond_mids:
        svg.line(
            cond_x + cond_w, my, bus_x, my, stroke=PALETTE["ink"], stroke_width=1.15
        )
    svg.line(
        bus_x,
        cond_mids[0],
        bus_x,
        cond_mids[-1],
        stroke=PALETTE["ink"],
        stroke_width=1.15,
    )

    # Static Context Initializer Card (y: 184..254, h: 70)
    init_x, init_y, init_w, init_h = 496, 184, 400, 70
    svg.line(
        bus_x,
        init_y + init_h / 2,
        init_x - 3,
        init_y + init_h / 2,
        stroke=PALETTE["ink"],
        stroke_width=1.35,
        marker_end="ink",
    )
    svg.card(
        init_x,
        init_y,
        init_w,
        init_h,
        rx=8,
        fill=PALETTE["clay_fill"],
        stroke=PALETTE["clay_border"],
        stroke_width=1.2,
    )
    svg.text(
        init_x + 16,
        init_y + 27,
        "Input Initializer",
        size=12.4,
        weight=800,
        fill=PALETTE["ink_strong"],
    )
    svg.text(
        init_x + 16,
        init_y + 44,
        "ZatomInitializer",
        size=9.8,
        weight=600,
        fill=PALETTE["clay_dark"],
        mono=True,
    )
    svg.rich_text(
        init_x + 16,
        init_y + 60,
        "<tspan>Static · no noise or</tspan>"
        '<tspan dx="3.5" font-weight="700" fill="#253A3C">x</tspan>'
        '<tspan dy="2.5" font-size="7.5" fill="#253A3C">t</tspan>',
        size=9.0,
        weight=400,
        fill=PALETTE["muted"],
    )
    svg.line(
        init_x + 158,
        init_y + 12,
        init_x + 158,
        init_y + init_h - 12,
        stroke=PALETTE["clay_border"],
        stroke_width=0.9,
    )

    atom_ctx_x = init_x + 216
    tok_ctx_x = init_x + 332
    svg.text(
        atom_ctx_x,
        init_y + 27,
        "Atom features",
        size=10.5,
        weight=600,
        fill=PALETTE["ink_strong"],
        anchor="middle",
    )
    svg.rich_text(
        atom_ctx_x,
        init_y + 49,
        '<tspan font-style="italic" font-weight="600">C</tspan>'
        '<tspan dy="3" font-size="8.8">L</tspan>'
        '<tspan dy="-3">,</tspan>'
        '<tspan dx="6" font-style="italic" font-weight="600">P</tspan>'
        '<tspan dy="3" font-size="8.8">LL</tspan>',
        size=11.5,
        fill=PALETTE["ink"],
        anchor="middle",
    )
    svg.line(
        init_x + 274,
        init_y + 16,
        init_x + 274,
        init_y + init_h - 16,
        stroke=PALETTE["clay_border"],
        stroke_width=0.75,
    )
    svg.text(
        tok_ctx_x,
        init_y + 27,
        "Token features",
        size=10.5,
        weight=600,
        fill=PALETTE["ink_strong"],
        anchor="middle",
    )
    svg.rich_text(
        tok_ctx_x,
        init_y + 49,
        '<tspan font-style="italic" font-weight="600">S</tspan>'
        '<tspan dy="3" font-size="8.8">I</tspan>'
        '<tspan dy="-3">,</tspan>'
        '<tspan dx="6" font-style="italic" font-weight="600">Z</tspan>'
        '<tspan dy="3" font-size="8.8">II</tspan>',
        size=11.5,
        fill=PALETTE["ink"],
        anchor="middle",
    )

    # U-Shaped Backbone Blocks
    enc_x, enc_y, enc_w, enc_h = 498, 296, 144, 88
    dec_x, dec_y, dec_w, dec_h = 750, 296, 144, 88
    trk_x, trk_y, trk_w, trk_h = 602, 418, 188, 92

    # Dotted teal conditioning connections from Initializer to Encoder / Decoder / Trunk
    # Atom features -> Encoder & Decoder
    svg.path(
        f"M {_fmt(atom_ctx_x)} {_fmt(init_y + init_h)} L {_fmt(atom_ctx_x)} 274 "
        f"L {_fmt(enc_x + enc_w / 2)} 274 L {_fmt(enc_x + enc_w / 2)} {_fmt(enc_y - 3)}",
        stroke=PALETTE["teal"],
        stroke_width=1.25,
        stroke_dasharray="1.8 3.2",
        marker_end="teal",
    )
    svg.path(
        f"M {_fmt(atom_ctx_x)} 274 L {_fmt(dec_x + dec_w / 2)} 274 "
        f"L {_fmt(dec_x + dec_w / 2)} {_fmt(dec_y - 3)}",
        stroke=PALETTE["teal"],
        stroke_width=1.25,
        stroke_dasharray="1.8 3.2",
        marker_end="teal",
    )
    # Token features -> Token Trunk (clean halo over horizontal atom line)
    tok_route = (
        f"M {_fmt(tok_ctx_x)} {_fmt(init_y + init_h)} L {_fmt(tok_ctx_x)} 264 "
        f"L 696 264 L 696 {_fmt(trk_y - 3)}"
    )
    svg.path(tok_route, stroke=PALETTE["panel_sage"], stroke_width=4.5)
    svg.path(
        tok_route,
        stroke=PALETTE["teal"],
        stroke_width=1.25,
        stroke_dasharray="1.8 3.2",
        marker_end="teal",
    )

    # Atom Encoder Card
    svg.card(
        enc_x,
        enc_y,
        enc_w,
        enc_h,
        rx=8,
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal_border"],
        stroke_width=1.2,
    )
    svg.text(
        enc_x + enc_w / 2,
        enc_y + 26,
        "Atom Encoder",
        size=12.0,
        weight=700,
        fill=PALETTE["ink_strong"],
        anchor="middle",
    )
    svg.text(
        enc_x + enc_w / 2,
        enc_y + 47,
        "3 layers",
        size=11.0,
        weight=600,
        fill=PALETTE["teal_dark"],
        anchor="middle",
    )
    svg.text(
        enc_x + enc_w / 2,
        enc_y + 68,
        "Sparse local attention",
        size=9.7,
        weight=500,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    # Atom Decoder Card
    svg.card(
        dec_x,
        dec_y,
        dec_w,
        dec_h,
        rx=8,
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal_border"],
        stroke_width=1.2,
    )
    svg.text(
        dec_x + dec_w / 2,
        dec_y + 26,
        "Atom Decoder",
        size=12.0,
        weight=700,
        fill=PALETTE["ink_strong"],
        anchor="middle",
    )
    svg.text(
        dec_x + dec_w / 2,
        dec_y + 47,
        "3 layers",
        size=11.0,
        weight=600,
        fill=PALETTE["teal_dark"],
        anchor="middle",
    )
    svg.text(
        dec_x + dec_w / 2,
        dec_y + 68,
        "Sparse local attention",
        size=9.7,
        weight=500,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    # Global Token Trunk (Hero Solid Teal Card)
    svg.card(
        trk_x,
        trk_y,
        trk_w,
        trk_h,
        rx=9,
        fill=PALETTE["teal"],
        stroke=PALETTE["teal_dark"],
        stroke_width=1.3,
    )
    svg.text(
        trk_x + trk_w / 2,
        trk_y + 27,
        "Token Trunk",
        size=12.8,
        weight=800,
        fill=PALETTE["white"],
        anchor="middle",
    )
    svg.text(
        trk_x + trk_w / 2,
        trk_y + 49,
        "N = 9 / 18 / 36 layers",
        size=10.8,
        weight=600,
        fill=PALETTE["teal_fill"],
        anchor="middle",
    )
    svg.text(
        trk_x + trk_w / 2,
        trk_y + 70,
        "Global attention · All-atom & AA",
        size=9.5,
        weight=500,
        fill=PALETTE["white"],
        anchor="middle",
    )

    # U-Net Downcast & Upcast cross-attention arrows
    svg.line(
        enc_x + enc_w * 0.56,
        enc_y + enc_h,
        trk_x - 3,
        trk_y + 24,
        stroke=PALETTE["ink"],
        stroke_width=1.4,
        marker_end="ink",
    )
    svg.text(
        538,
        412,
        "Downcast",
        size=9.3,
        weight=700,
        fill=PALETTE["teal_dark"],
        anchor="middle",
    )
    svg.text(
        538, 424, "(pool)", size=8.6, weight=500, fill=PALETTE["muted"], anchor="middle"
    )

    svg.line(
        trk_x + trk_w,
        trk_y + 24,
        dec_x + dec_w * 0.44,
        dec_y + dec_h + 3,
        stroke=PALETTE["ink"],
        stroke_width=1.4,
        marker_end="ink",
    )
    svg.text(
        852,
        412,
        "Upcast",
        size=9.3,
        weight=700,
        fill=PALETTE["teal_dark"],
        anchor="middle",
    )
    svg.text(
        852,
        424,
        "(unpack)",
        size=8.6,
        weight=500,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    # Curved Coordinate & Time inputs from Flow State -> Atom Encoder & Token Trunk
    svg.path(
        f"M {_fmt(flow_x + flow_w)} 566 C 468 566, 462 340, {_fmt(enc_x - 3)} 340",
        stroke=PALETTE["ink"],
        stroke_width=1.35,
        marker_end="ink",
    )
    svg.path(
        f"M {_fmt(flow_x + flow_w)} 594 C 492 594, 496 476, {_fmt(trk_x - 3)} 476",
        stroke=PALETTE["ink"],
        stroke_width=1.35,
        marker_end="ink",
    )
    svg.rich_text(
        558,
        518,
        '<tspan font-size="9.5" fill="#5A6568">Pooled</tspan>'
        '<tspan dx="4" font-size="9.8" font-weight="700" fill="#253A3C">x</tspan>'
        '<tspan dy="2.5" font-size="7.8" fill="#253A3C">t</tspan>'
        '<tspan dy="-2.5" font-size="9.5" fill="#5A6568">,</tspan>'
        '<tspan dx="3.5" font-style="italic" font-size="9.8" font-weight="600" fill="#253A3C">t</tspan>',
        anchor="middle",
    )

    # Bottom Strip inside Backbone Panel: 3 Operating Modes
    modes_y = 540
    svg.text(
        696,
        modes_y + 8,
        "Three Operating Modes Through One Shared Backbone",
        size=10.3,
        weight=700,
        fill=PALETTE["ink_strong"],
        anchor="middle",
    )
    mode_cards = [
        (
            "1. Training",
            '<tspan>CFM velocity</tspan><tspan dx="4" font-style="italic" font-weight="700">v</tspan><tspan dy="2.5" font-size="7.5">θ</tspan>',
            "Opt. self-emb. guidance",
            PALETTE["teal"],
            PALETTE["teal_soft"],
            PALETTE["teal_border"],
            9.0,
        ),
        (
            "2. Generation",
            "<tspan>FlowMatchingEDMAdapter</tspan>",
            "Sampler + Force CFG",
            PALETTE["clay"],
            PALETTE["clay_soft"],
            PALETTE["clay_border"],
            8.1,
        ),
        (
            "3. MLIP Mode",
            "<tspan>Single pass at t = 1</tspan>",
            "Direct Energy & Forces",
            PALETTE["ochre"],
            PALETTE["ochre_soft"],
            PALETTE["ochre_border"],
            9.0,
        ),
    ]
    mc_w, mc_gap, mc_h = 130, 6, 86
    mc_x0 = 495
    for idx, (mtitle, ml1_markup, ml2, mcol, mfill, mborder, ml1_size) in enumerate(
        mode_cards
    ):
        mx = mc_x0 + idx * (mc_w + mc_gap)
        my = modes_y + 18
        svg.card(
            mx,
            my,
            mc_w,
            mc_h,
            rx=7,
            fill=PALETTE["white"],
            stroke=mborder,
            accent_top=mcol,
        )
        svg.rect(mx + 8, my + 12, mc_w - 16, 20, rx=4, fill=mfill)
        svg.text(
            mx + mc_w / 2,
            my + 25.5,
            mtitle,
            size=9.8,
            weight=700,
            fill=mcol,
            anchor="middle",
        )
        svg.rich_text(
            mx + mc_w / 2,
            my + 50,
            ml1_markup,
            size=ml1_size,
            weight=600,
            fill=PALETTE["ink"],
            anchor="middle",
        )
        svg.text(
            mx + mc_w / 2,
            my + 67,
            ml2,
            size=8.8,
            weight=400,
            fill=PALETTE["muted"],
            anchor="middle",
        )
    svg.text(
        696,
        665,
        "Zatom2DiffusionModule · TransformerBackbone",
        size=9.5,
        weight=600,
        fill=PALETTE["teal_dark"],
        anchor="middle",
        mono=True,
    )

    # --- Panel 4: Task-Specific Readouts (x: 944..1256, w: 312) ---
    svg.section_panel(944, 98, 312, 580, "Task-Specific Readouts", PALETTE["ochre"])

    # Task column headers & vertical contour pillars
    task_cols = [
        (1144, "Gen.", PALETTE["teal"], PALETTE["teal_fill"], PALETTE["teal_border"]),
        (
            1186,
            "Struct.",
            PALETTE["clay"],
            PALETTE["clay_fill"],
            PALETTE["clay_border"],
        ),
        (
            1228,
            "MLIP",
            PALETTE["ochre"],
            PALETTE["ochre_fill"],
            PALETTE["ochre_border"],
        ),
    ]
    for cx_col, tlabel, tcol, tfill, tborder in task_cols:
        svg.text(cx_col, 165, tlabel, size=9.4, weight=700, fill=tcol, anchor="middle")
        svg.rect(
            cx_col - 18.0,
            174,
            36,
            468,
            rx=6,
            fill=tfill,
            stroke=tborder,
            stroke_width=0.9,
            fill_opacity=0.65,
        )

    # 6 Readout Heads: Top 3 from Atom Decoder (Q_L), Bottom 3 from Token Trunk (Q_I)
    head_x, head_w = 956, 160
    heads = [
        # (title, subtitle_markup, y, h, is_prop, marks: (Gen, Struct, MLIP))
        (
            "Euclidean geometry",
            '<tspan>Velocity</tspan><tspan dx="4" font-style="italic" font-weight="700">v</tspan><tspan dy="2.5" font-size="7.5">θ</tspan><tspan dy="-2.5" dx="4">prediction</tspan>',
            184,
            66,
            False,
            ("check", "check", None),
        ),
        (
            "Fractional coordinates",
            "<tspan>Periodic atom positions</tspan>",
            262,
            56,
            False,
            ("Mat.", "Mat.", None),
        ),
        (
            "Force vectors",
            "<tspan>Direct per-atom forces</tspan>",
            330,
            56,
            True,
            (None, None, "check"),
        ),
        (
            "Atom types / sequence",
            "<tspan>Elements &amp; AA identities</tspan>",
            422,
            56,
            False,
            ("check", None, None),
        ),
        (
            "Lattice parameters",
            "<tspan>Unit-cell lengths &amp; angles</tspan>",
            490,
            56,
            False,
            ("Mat.", "Mat.", None),
        ),
        (
            "Potential energy",
            "<tspan>Total system energy</tspan>",
            558,
            56,
            True,
            (None, None, "check"),
        ),
    ]
    head_mids: list[float] = []
    for title, subtitle_markup, hy, hh, is_prop, marks in heads:
        hm = hy + hh / 2
        head_mids.append(hm)
        svg.card(
            head_x,
            hy,
            head_w,
            hh,
            rx=7,
            fill=PALETTE["ochre_fill"] if is_prop else PALETTE["white"],
            stroke=PALETTE["ochre_border"] if is_prop else PALETTE["teal_border"],
            stroke_width=1.1,
        )
        svg.text(
            head_x + head_w / 2,
            hy + hh * 0.41,
            title,
            size=10.6,
            weight=700,
            fill=PALETTE["ink_strong"],
            anchor="middle",
        )
        svg.rich_text(
            head_x + head_w / 2,
            hy + hh * 0.74,
            subtitle_markup,
            size=9.0,
            weight=500,
            fill=PALETTE["ochre_dark"] if is_prop else PALETTE["muted"],
            anchor="middle",
        )

        for (cx_col, _tlabel, tcol, _tf, _tb), mark in zip(task_cols, marks):
            if mark == "check":
                svg.checkmark(cx_col, hm, tcol, scale=1.05)
            elif mark == "Mat.":
                svg.text(
                    cx_col,
                    hm + 3.5,
                    "Mat.",
                    size=9.3,
                    weight=700,
                    fill=tcol,
                    anchor="middle",
                )

    # Atom readout bus Q_L (from Atom Decoder right side -> top 3 heads)
    q_bus_x = 928
    svg.line(dec_x + dec_w, 358, q_bus_x, 358, stroke=PALETTE["ink"], stroke_width=1.35)
    svg.rich_text(
        915,
        349,
        '<tspan font-style="italic" font-weight="700" font-size="11.5">Q</tspan>'
        '<tspan dy="3" font-size="8.5" font-weight="600">L</tspan>',
        fill=PALETTE["ink_strong"],
        anchor="middle",
    )
    svg.line(
        q_bus_x,
        head_mids[0],
        q_bus_x,
        head_mids[2],
        stroke=PALETTE["ink"],
        stroke_width=1.25,
    )
    for hy_mid in head_mids[:3]:
        svg.line(
            q_bus_x,
            hy_mid,
            head_x - 3,
            hy_mid,
            stroke=PALETTE["ink"],
            stroke_width=1.3,
            marker_end="ink",
        )

    # Token readout bus Q_I (from Token Trunk right side -> bottom 3 heads)
    svg.line(trk_x + trk_w, 464, q_bus_x, 464, stroke=PALETTE["ink"], stroke_width=1.35)
    svg.rich_text(
        860,
        455,
        '<tspan font-style="italic" font-weight="700" font-size="11.5">Q</tspan>'
        '<tspan dy="3" font-size="8.5" font-weight="600">I</tspan>',
        fill=PALETTE["ink_strong"],
        anchor="middle",
    )
    svg.line(
        q_bus_x,
        head_mids[3],
        q_bus_x,
        head_mids[5],
        stroke=PALETTE["ink"],
        stroke_width=1.25,
    )
    for hy_mid in head_mids[3:]:
        svg.line(
            q_bus_x,
            hy_mid,
            head_x - 3,
            hy_mid,
            stroke=PALETTE["ink"],
            stroke_width=1.3,
            marker_end="ink",
        )

    # Distogram recycling dashed clay feedback path (Euclidean head -> Token context)
    rec_y = 156
    svg.path(
        f"M {_fmt(head_x + head_w / 2)} 184 L {_fmt(head_x + head_w / 2)} {_fmt(rec_y)} "
        f"L {_fmt(tok_ctx_x)} {_fmt(rec_y)} L {_fmt(tok_ctx_x)} {_fmt(init_y - 3)}",
        stroke=PALETTE["clay"],
        stroke_width=1.55,
        stroke_dasharray="5 3.5",
        marker_end="clay",
    )
    svg.pill(
        844,
        145,
        176,
        22,
        "Distogram recycling (dist. only)",
        fill=PALETTE["clay_soft"],
        stroke=PALETTE["clay_border"],
        text_color=PALETTE["clay_dark"],
        size=9.1,
        weight=700,
    )

    svg.text(
        1100,
        665,
        "Mat.: periodic materials only",
        size=9.8,
        weight=500,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    return svg.render()


# ---------------------------------------------------------------------------
# Figure 3: Zevals Cross-Domain Evaluation Overview
# ---------------------------------------------------------------------------


def build_zevals_overview() -> str:
    """Build models/zevals/docs/images/zevals_overview.svg."""
    svg = SVGCanvas(
        width=1280,
        height=700,
        title="Zevals Cross-Domain Evaluation Suite Overview",
        description=(
            "Architecture of Zevals showing multi-modality structure inputs "
            "and loaders, Hydra-configured EvalPipeline runners across "
            "molecules, materials, proteins, RNA, and ligands/interfaces, "
            "isolated external oracles managed via zevals setup, and "
            "standardized W&B/JSON reporting with explicit metric status."
        ),
    )

    # --- Header ---
    svg.rich_text(
        28,
        44,
        '<tspan font-weight="800" font-size="22" fill="#192C2E">Zevals</tspan>'
        '<tspan dx="9" font-size="16" fill="#889396">&#x2014;</tspan>'
        '<tspan dx="9" font-weight="600" font-size="16.5" fill="#253A3C">'
        "Cross-Domain Evaluation Suite for Atomistic Generation</tspan>",
    )
    svg.text(
        28,
        66,
        "Unified Hydra-configured evaluation pipelines, isolated external oracles, and auditable reporting across five domains",
        size=12,
        weight=400,
        fill=PALETTE["muted"],
    )
    svg.pill(
        814,
        34,
        96,
        26,
        "5 Modalities",
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal_border"],
        text_color=PALETTE["teal_dark"],
        size=10.3,
        weight=700,
    )
    svg.pill(
        918,
        34,
        112,
        26,
        "Hydra Configs",
        fill=PALETTE["slate_fill"],
        stroke=PALETTE["slate_border"],
        text_color=PALETTE["slate_dark"],
        size=10.3,
        weight=700,
    )
    svg.pill(
        1038,
        34,
        106,
        26,
        "Isolated Envs",
        fill=PALETTE["ochre_fill"],
        stroke=PALETTE["ochre_border"],
        text_color=PALETTE["ochre_dark"],
        size=10.3,
        weight=700,
    )
    svg.pill(
        1152,
        34,
        102,
        26,
        "CLI & Python",
        fill=PALETTE["clay_fill"],
        stroke=PALETTE["clay_border"],
        text_color=PALETTE["clay_dark"],
        size=10.3,
        weight=700,
    )
    svg.line(26, 84, 1254, 84, stroke=PALETTE["divider"], stroke_width=1.2)

    # Shared row geometry across Stage 1 and Stage 2 (5 aligned rows)
    row_y0 = 150
    row_h = 86
    row_gap = 12
    row_mids = [row_y0 + i * (row_h + row_gap) + row_h / 2 for i in range(5)]

    # --- Stage 1: Inputs & Loaders (x: 24..242, w: 218) ---
    svg.section_panel(24, 98, 218, 580, "1. Inputs & Loaders", PALETTE["muted"])
    inputs_spec = [
        (
            "Molecules",
            ".sdf / SMILES",
            "Opt. GT conformers",
            PALETTE["teal"],
            draw_molecule_icon,
        ),
        (
            "Materials",
            ".cif structures",
            "Opt. GT crystal refs",
            PALETTE["slate"],
            draw_crystal_icon,
        ),
        (
            "Proteins",
            ".pdb / .cif",
            "Generated backbones",
            PALETTE["clay"],
            draw_protein_icon,
        ),
        (
            "RNA",
            ".pdb / .cif",
            "Backbones & task JSON",
            PALETTE["slate"],
            draw_rna_icon,
        ),
        (
            "Ligands & PAE",
            ".sdf + .pdb/.cif",
            "Receptor & PAE matrix",
            PALETTE["ochre"],
            draw_pocket_icon,
        ),
    ]
    for idx, (iname, ifmt, inote, icol, icon_fn) in enumerate(inputs_spec):
        ry = row_y0 + idx * (row_h + row_gap)
        svg.card(38, ry, 190, row_h, rx=8, accent_left=icol)
        icon_fn(svg, 73, ry + row_h / 2, scale=0.78)
        svg.text(106, ry + 28, iname, size=11.4, weight=700, fill=PALETTE["ink_strong"])
        svg.text(106, ry + 48, ifmt, size=9.6, weight=600, fill=icol, mono=True)
        svg.text(106, ry + 66, inote, size=9.3, weight=400, fill=PALETTE["muted"])

    svg.rect(
        38,
        641,
        190,
        26,
        rx=5,
        fill=PALETTE["white"],
        stroke=PALETTE["panel_warm_border"],
        stroke_width=0.9,
    )
    svg.text(
        133,
        658,
        "zevals evaluate  |  ZevalSuite",
        size=9.1,
        weight=600,
        fill=PALETTE["ink"],
        anchor="middle",
        mono=True,
    )

    # --- Stage 2: Per-Modality Hydra Pipelines (x: 268..684, w: 416) ---
    svg.section_panel(
        268,
        98,
        416,
        580,
        "2. Hydra EvalPipelines (ZevalSuite)",
        PALETTE["teal"],
        bg=PALETTE["panel_sage"],
        border=PALETTE["panel_sage_border"],
    )
    pipelines_spec = [
        (
            "MoleculeEvalPipeline",
            "molecules.yaml",
            "2D Graph:",
            "Validity · Uniqueness · Diversity · FPSim2 Novelty",
            "3D Quality:",
            "PoseBusters · UFF Force · COV/MAT · UMA (omol)",
            PALETTE["teal"],
            PALETTE["teal_fill"],
            PALETTE["teal_border"],
            PALETTE["teal_dark"],
            "teal",
        ),
        (
            "MaterialEvalPipeline",
            "materials.yaml",
            "Crystal:",
            "Struct./Comp. Validity · Diversity · Novelty · MR",
            "Stability:",
            "LeMat-GenBench (S.U.N.) · CHGNet · UMA (omat)",
            PALETTE["slate"],
            PALETTE["slate_fill"],
            PALETTE["slate_border"],
            PALETTE["slate_dark"],
            "slate",
        ),
        (
            "ProteinEvalPipeline",
            "proteins.yaml",
            "Self-Cons.:",
            "Designability (scRMSD < 2.0Å / 1.5Å) · Co-design · SS",
            "Fold Space:",
            "Foldseek / TMalign Diversity · PDB & AFDB Novelty",
            PALETTE["clay"],
            PALETTE["clay_fill"],
            PALETTE["clay_border"],
            PALETTE["clay_dark"],
            "clay",
        ),
        (
            "RNAEvalPipeline",
            "rna.yaml",
            "Self-Cons.:",
            "scTM > 0.45 (C1') · Geometry · Stereochem · Recovery",
            "Fold Space:",
            "qTMclust / MMseqs2 Diversity · USalign (PDB+RNAsolo)",
            PALETTE["slate"],
            PALETTE["slate_fill"],
            PALETTE["slate_border"],
            PALETTE["slate_dark"],
            "slate",
        ),
        (
            "LigandEvalPipeline & ipSAE2",
            "ligands.yaml",
            "Docking:",
            "PoseBusters Dock Pass Rate · Pocket RMSD (< 2.0Å)",
            "Interfaces:",
            "Directional ipSAE2 (protein · RNA · DNA · ligand · ion)",
            PALETTE["ochre"],
            PALETTE["ochre_fill"],
            PALETTE["ochre_border"],
            PALETTE["ochre_dark"],
            "ochre",
        ),
    ]
    for idx, (
        pname,
        pyaml,
        k1,
        v1,
        k2,
        v2,
        pcol,
        pfill,
        pborder,
        pdark,
        mname,
    ) in enumerate(pipelines_spec):
        ry = row_y0 + idx * (row_h + row_gap)
        svg.card(
            282,
            ry,
            388,
            row_h,
            rx=8,
            fill=PALETTE["white"],
            stroke=pborder,
            stroke_width=1.1,
            accent_left=pcol,
        )
        svg.text(296, ry + 24, pname, size=11.8, weight=700, fill=PALETTE["ink_strong"])
        svg.pill(
            566,
            ry + 9,
            94,
            20,
            pyaml,
            fill=pfill,
            stroke=pborder,
            text_color=pdark,
            size=8.8,
            weight=600,
            mono=True,
            rx=5,
        )
        svg.rich_text(
            296,
            ry + 49,
            f'<tspan font-weight="700" fill="{pdark}">{escape(k1)}</tspan>'
            f'<tspan dx="5" fill="#253A3C">{escape(v1)}</tspan>',
            size=9.5,
        )
        svg.rich_text(
            296,
            ry + 68,
            f'<tspan font-weight="700" fill="{pdark}">{escape(k2)}</tspan>'
            f'<tspan dx="5" fill="#5A6568">{escape(v2)}</tspan>',
            size=9.5,
        )
        # Direct 1-to-1 arrow from Stage 1 input card to Stage 2 pipeline card
        svg.line(
            228,
            row_mids[idx],
            279,
            row_mids[idx],
            stroke=pcol,
            stroke_width=1.45,
            marker_end=mname,
        )

    svg.rect(
        282,
        641,
        388,
        26,
        rx=5,
        fill=PALETTE["white"],
        stroke=PALETTE["panel_sage_border"],
        stroke_width=0.9,
    )
    svg.text(
        476,
        658,
        "Cached lazy init per modality  ·  --override modality:key=val",
        size=9.2,
        weight=600,
        fill=PALETTE["teal_dark"],
        anchor="middle",
        mono=True,
    )

    # --- Stage 3: Backends & Isolated Oracles (x: 716..988, w: 272) ---
    svg.section_panel(
        716, 98, 272, 580, "3. Backends & Isolated Oracles", PALETTE["ochre"]
    )
    oracles_spec = [
        (
            "Chemistry & Features",
            "core extra",
            "RDKit · FPSim2 · PoseBusters",
            "AFD (ChemProp / CT reference)",
            "pymatgen · SMACT · matminer",
            PALETTE["teal"],
            PALETTE["teal_fill"],
            PALETTE["teal_border"],
            PALETTE["teal_dark"],
        ),
        (
            "Physics & MLIP Oracles",
            "isolated uv",
            "UMA (fairchem-core: omol / omat)",
            "LeMat-GenBench (ORB · MACE · UMA)",
            "CHGNet pre-relaxation (MP20)",
            PALETTE["ochre"],
            PALETTE["ochre_fill"],
            PALETTE["ochre_border"],
            PALETTE["ochre_dark"],
        ),
        (
            "Inverse & Forward Folders",
            "zevals setup",
            "ProteinMPNN · SolubleMPNN",
            "LigandMPNN · NA-MPNN",
            "ESMFold v1 · ESMFold2-Fast · Boltz-2",
            PALETTE["clay"],
            PALETTE["clay_fill"],
            PALETTE["clay_border"],
            PALETTE["clay_dark"],
        ),
        (
            "Structure Search & PAE",
            "binaries / DBs",
            "Foldseek (PDB / AFDB) · MMseqs2",
            "USalign · TMalign · qTMclust",
            "RhoFold · ESMFold2 PAE → ipSAE2",
            PALETTE["slate"],
            PALETTE["slate_fill"],
            PALETTE["slate_border"],
            PALETTE["slate_dark"],
        ),
    ]
    or_y0 = 150
    or_h = 109
    or_gap = 14
    or_mids: list[float] = []
    for idx, (otitle, obadge, ol1, ol2, ol3, ocol, ofill, oborder, odark) in enumerate(
        oracles_spec
    ):
        oy = or_y0 + idx * (or_h + or_gap)
        or_mids.append(oy + or_h / 2)
        svg.card(
            730,
            oy,
            244,
            or_h,
            rx=8,
            fill=PALETTE["white"],
            stroke=oborder,
            accent_top=ocol,
        )
        svg.text(
            742, oy + 26, otitle, size=10.6, weight=700, fill=PALETTE["ink_strong"]
        )
        svg.pill(
            894,
            oy + 11,
            70,
            19,
            obadge,
            fill=ofill,
            stroke=oborder,
            text_color=odark,
            size=8.4,
            weight=600,
            rx=5,
        )
        svg.line(
            742, oy + 36, 962, oy + 36, stroke=PALETTE["divider"], stroke_width=0.85
        )
        svg.text(742, oy + 54, ol1, size=9.4, weight=500, fill=PALETTE["ink"])
        svg.text(742, oy + 72, ol2, size=9.4, weight=500, fill=PALETTE["ink"])
        svg.text(742, oy + 90, ol3, size=9.3, weight=400, fill=PALETTE["muted"])

    svg.rect(
        730,
        641,
        244,
        26,
        rx=5,
        fill=PALETTE["white"],
        stroke=PALETTE["panel_warm_border"],
        stroke_width=0.9,
    )
    svg.text(
        852,
        658,
        "zevals setup --tools / --checkpoints",
        size=9.1,
        weight=600,
        fill=PALETTE["ochre_dark"],
        anchor="middle",
        mono=True,
    )

    # Clean bus between Stage 2 Pipelines and Stage 3 Oracles (x: 684..716)
    bus23_x = 700
    for rm in row_mids:
        svg.line(670, rm, bus23_x, rm, stroke=PALETTE["ochre"], stroke_width=1.2)
    svg.line(
        bus23_x,
        row_mids[0],
        bus23_x,
        row_mids[-1],
        stroke=PALETTE["ochre"],
        stroke_width=1.2,
    )
    for om in or_mids:
        svg.line(
            bus23_x,
            om,
            727,
            om,
            stroke=PALETTE["ochre"],
            stroke_width=1.3,
            stroke_dasharray="3 2.5",
            marker_end="ochre",
            marker_start="ochre",
        )

    # --- Stage 4: Standardized Reports & Diagnostics (x: 1014..1256, w: 242) ---
    svg.section_panel(1014, 98, 242, 580, "4. Reports & Status", PALETTE["clay"])

    # Card 1: Aggregated metrics (y: 150..312, h: 162)
    r1_y, r1_h = 150, 162
    svg.card(
        1028,
        r1_y,
        214,
        r1_h,
        rx=8,
        fill=PALETTE["white"],
        stroke=PALETTE["teal_border"],
        accent_top=PALETTE["teal"],
    )
    svg.text(
        1040,
        r1_y + 26,
        "Aggregated Metrics",
        size=10.9,
        weight=700,
        fill=PALETTE["ink_strong"],
    )
    svg.pill(
        1158,
        r1_y + 11,
        76,
        19,
        "results.json",
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal_border"],
        text_color=PALETTE["teal_dark"],
        size=8.4,
        weight=600,
        mono=True,
        rx=5,
    )
    svg.rect(
        1040,
        r1_y + 40,
        190,
        68,
        rx=6,
        fill=PALETTE["panel_warm"],
        stroke=PALETTE["panel_warm_border"],
        stroke_width=0.9,
    )
    svg.text(
        1050,
        r1_y + 58,
        "molecules/valid_rate",
        size=9.2,
        weight=600,
        fill=PALETTE["teal_dark"],
        mono=True,
    )
    svg.text(
        1050,
        r1_y + 76,
        "materials/sun_rate",
        size=9.2,
        weight=600,
        fill=PALETTE["slate_dark"],
        mono=True,
    )
    svg.text(
        1050,
        r1_y + 94,
        "proteins/designability",
        size=9.2,
        weight=600,
        fill=PALETTE["clay_dark"],
        mono=True,
    )
    svg.text(
        1040,
        r1_y + 128,
        "Flat namespaced dict ready for",
        size=9.4,
        weight=400,
        fill=PALETTE["ink"],
    )
    svg.text(
        1040,
        r1_y + 144,
        "wandb.log() & rich CLI tables",
        size=9.4,
        weight=600,
        fill=PALETTE["muted"],
    )

    # Card 2: Per-sample & Interface JSON (y: 326..464, h: 138)
    r2_y, r2_h = 326, 138
    svg.card(
        1028,
        r2_y,
        214,
        r2_h,
        rx=8,
        fill=PALETTE["white"],
        stroke=PALETTE["slate_border"],
        accent_top=PALETTE["slate"],
    )
    svg.text(
        1040,
        r2_y + 26,
        "Per-Sample & ipSAE2",
        size=11.4,
        weight=700,
        fill=PALETTE["ink_strong"],
    )
    svg.line(
        1040, r2_y + 37, 1230, r2_y + 37, stroke=PALETTE["divider"], stroke_width=0.85
    )
    svg.text(
        1040,
        r2_y + 56,
        "• per_sample.json (RNA tasks)",
        size=9.4,
        weight=500,
        fill=PALETTE["ink"],
    )
    svg.text(
        1040,
        r2_y + 76,
        "• Directional ipSAE2 JSON",
        size=9.4,
        weight=500,
        fill=PALETTE["ink"],
    )
    svg.text(
        1048,
        r2_y + 92,
        "(never overwrites --output)",
        size=8.9,
        weight=400,
        fill=PALETTE["muted"],
    )
    svg.text(
        1040,
        r2_y + 114,
        "• Reusable inside training loop",
        size=9.4,
        weight=500,
        fill=PALETTE["slate_dark"],
    )

    # Card 3: Explicit Metric Status (y: 478..628, h: 150)
    r3_y, r3_h = 478, 150
    svg.card(
        1028,
        r3_y,
        214,
        r3_h,
        rx=8,
        fill=PALETTE["white"],
        stroke=PALETTE["clay_border"],
        accent_top=PALETTE["clay"],
    )
    svg.text(
        1040,
        r3_y + 26,
        "Graceful Metric Status",
        size=11.3,
        weight=700,
        fill=PALETTE["ink_strong"],
    )
    svg.pill(
        1040,
        r3_y + 36,
        124,
        19,
        "metric_status.json",
        fill=PALETTE["clay_fill"],
        stroke=PALETTE["clay_border"],
        text_color=PALETTE["clay_dark"],
        size=8.6,
        weight=600,
        mono=True,
        rx=5,
    )
    # Status chips
    svg.pill(
        1040,
        r3_y + 66,
        60,
        21,
        "complete",
        fill=PALETTE["teal_fill"],
        stroke=PALETTE["teal_border"],
        text_color=PALETTE["teal_dark"],
        size=8.6,
        weight=700,
    )
    svg.pill(
        1105,
        r3_y + 66,
        56,
        21,
        "skipped",
        fill=PALETTE["ochre_fill"],
        stroke=PALETTE["ochre_border"],
        text_color=PALETTE["ochre_dark"],
        size=8.6,
        weight=700,
    )
    svg.pill(
        1166,
        r3_y + 66,
        52,
        21,
        "failed",
        fill=PALETTE["clay_fill"],
        stroke=PALETTE["clay_border"],
        text_color=PALETTE["clay_dark"],
        size=8.6,
        weight=700,
    )
    svg.text(
        1040,
        r3_y + 107,
        "safe_update isolates missing",
        size=9.4,
        weight=400,
        fill=PALETTE["ink"],
    )
    svg.text(
        1040,
        r3_y + 123,
        "optional oracles; inspect",
        size=9.4,
        weight=400,
        fill=PALETTE["ink"],
    )
    svg.text(
        1040,
        r3_y + 139,
        "coverage before reporting",
        size=9.4,
        weight=600,
        fill=PALETTE["clay_dark"],
    )

    svg.rect(
        1028,
        641,
        214,
        26,
        rx=5,
        fill=PALETTE["white"],
        stroke=PALETTE["panel_warm_border"],
        stroke_width=0.9,
    )
    svg.text(
        1135,
        658,
        "Auditable, reproducible benchmarks",
        size=9.2,
        weight=600,
        fill=PALETTE["muted"],
        anchor="middle",
    )

    # Bus from Stage 3 -> Stage 4 (x: 988..1014)
    bus34_x = 1001
    for om in or_mids:
        svg.line(974, om, bus34_x, om, stroke=PALETTE["ink"], stroke_width=1.2)
    svg.line(
        bus34_x,
        or_mids[0],
        bus34_x,
        or_mids[-1],
        stroke=PALETTE["ink"],
        stroke_width=1.2,
    )
    for ry_mid in (r1_y + r1_h / 2, r2_y + r2_h / 2, r3_y + r3_h / 2):
        svg.line(
            bus34_x,
            ry_mid,
            1025,
            ry_mid,
            stroke=PALETTE["ink"],
            stroke_width=1.35,
            marker_end="ink",
        )

    return svg.render()


BUILDERS = {
    "nucleus": build_nucleus_overview,
    "zatom2": build_zatom2_overview,
    "zevals": build_zevals_overview,
}


def generate_figures(
    selected: Iterable[str] | None = None,
    output_dir: Path | None = None,
) -> list[Path]:
    """Generate the requested overview SVGs and return their output paths."""
    names = list(selected) if selected else list(BUILDERS.keys())
    written: list[Path] = []
    for name in names:
        if name not in BUILDERS:
            raise ValueError(f"Unknown figure {name!r}; choose from {sorted(BUILDERS)}")
        out_path = (
            output_dir / DEFAULT_OUTPUTS[name].name
            if output_dir is not None
            else DEFAULT_OUTPUTS[name]
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        svg_text = BUILDERS[name]()
        out_path.write_text(svg_text, encoding="utf-8")
        written.append(out_path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducibly generate custom overview SVG figures for repository READMEs."
    )
    parser.add_argument(
        "--figure",
        action="append",
        choices=sorted(BUILDERS.keys()),
        help="Specific figure(s) to generate (default: all three).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write all SVGs into instead of default README asset paths.",
    )
    args = parser.parse_args()
    paths = generate_figures(selected=args.figure, output_dir=args.out_dir)
    for path in paths:
        try:
            display = path.relative_to(REPO_ROOT)
        except ValueError:
            display = path
        print(f"Wrote {display}")


if __name__ == "__main__":
    main()

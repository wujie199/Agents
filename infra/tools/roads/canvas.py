"""In-memory CAD-style vector canvas that renders road plans as SVG strings.

All geometry is specified in metres (x right, y up) and grouped into CAD
layers (车行道 / 边线 / 中心线 / 车道线 / 标线 / 标注 ...). ``to_svg`` serialises
a single self-contained SVG document; nothing is ever written to disk.
"""
from __future__ import annotations

from datetime import date
from math import cos, isfinite, radians, sin
from typing import Any, Iterable, Sequence
from xml.sax.saxutils import escape

from . import geometry as g

_UNSET = object()
Point = tuple[float, float]

FONT_ATTR = "IBM Plex Mono, 'PingFang SC', 'Noto Sans SC', ui-monospace, monospace"
DIM_TEXT_COLOR = "#8fe9dd"

#: Layer style table. ``dash`` is given in metres so it scales with the drawing.
LAYERS: dict[str, dict[str, Any]] = {
    "asphalt": {
        "label": "车行道",
        "stroke": "none",
        "width": 0.0,
        "fill": "#162238",
        "z": 10,
    },
    "hatch": {
        "label": "填充",
        "stroke": "#4a6788",
        "width": 0.85,
        "z": 32,
    },
    "sidewalk": {
        "label": "人行道",
        "stroke": "#7e97bd",
        "width": 1.3,
        "dash": (0.85, 0.55),
        "z": 20,
    },
    "shoulder": {
        "label": "路肩 / 硬路肩",
        "stroke": "#96a9cb",
        "width": 1.3,
        "z": 25,
    },
    "island": {
        "label": "绿化岛 / 分隔带",
        "stroke": "#7fbf9f",
        "width": 1.4,
        "fill": "#1e3f34",
        "z": 30,
    },
    "curb": {
        "label": "路缘 / 路缘石",
        "stroke": "#b6c6e0",
        "width": 1.25,
        "z": 35,
    },
    "barrier": {
        "label": "护栏 / 防撞墙",
        "stroke": "#ffad66",
        "width": 1.5,
        "z": 40,
    },
    "lane": {
        "label": "车道分界线",
        "stroke": "#f2c14e",
        "width": 1.45,
        "dash": (2.0, 1.6),
        "z": 45,
    },
    "edge": {
        "label": "道路边线",
        "stroke": "#eef4ff",
        "width": 1.9,
        "z": 50,
    },
    "centerline": {
        "label": "道路中心线",
        "stroke": "#ff6b6b",
        "width": 1.6,
        "dash": (2.6, 1.1, 0.5, 1.1),
        "z": 55,
    },
    "marking": {
        "label": "交通标线",
        "stroke": "#f6f9ff",
        "width": 1.6,
        "fill": "#eef4ff",
        "z": 60,
    },
    "dimension": {
        "label": "尺寸 / 标注",
        "stroke": "#5fe0cf",
        "width": 1.0,
        "z": 65,
    },
    "text": {
        "label": "文字",
        "stroke": "none",
        "width": 0.0,
        "fill": "#d7e6ff",
        "z": 70,
    },
}

LEGEND_LAYERS = (
    "asphalt",
    "hatch",
    "sidewalk",
    "shoulder",
    "island",
    "curb",
    "barrier",
    "lane",
    "edge",
    "centerline",
    "marking",
    "dimension",
)


def _f(value: float) -> str:
    text = f"{round(float(value), 2):g}"
    return "0" if text in {"-0", "-0.0"} else text


def _sample_layer_svg(layer: str, x: float, y: float) -> str:
    style = LAYERS[layer]
    fill = style.get("fill")
    stroke = style.get("stroke")
    if fill and stroke in (None, "none"):
        return f'<rect x="{_f(x)}" y="{_f(y - 4.5)}" width="22" height="9" rx="2" fill="{fill}"/>'
    color = stroke if stroke and stroke != "none" else fill or "#e8f0ff"
    dash = style.get("dash")
    dash_attr = ""
    if dash:
        scaled = " ".join(_f(max(d * 3.0, 1.0)) for d in dash)
        dash_attr = f' stroke-dasharray="{scaled}"'
    return (
        f'<line x1="{_f(x)}" y1="{_f(y)}" x2="{_f(x + 22)}" y2="{_f(y)}" '
        f'stroke="{color}" stroke-width="{min(float(style.get("width", 1.5)), 2.2):.1f}"{dash_attr} stroke-linecap="round"/>'
    )


class RoadDrawing:
    """Collects CAD primitives and serialises them into one SVG document."""

    def __init__(self) -> None:
        self._prims: list[dict[str, Any]] = []
        self.title = "道路平面图"
        self.code = "RD-XX"
        self.notes: list[str] = []
        self.summary = ""
        self.meta: dict[str, Any] = {}

    # ------------------------------------------------------------------ primitives
    def line(self, p1: Point, p2: Point, layer: str, **kw: Any) -> None:
        self.polyline([p1, p2], layer, **kw)

    def polyline(
        self,
        points: Iterable[Point],
        layer: str,
        *,
        closed: bool = False,
        dash: Any = _UNSET,
        stroke: bool = True,
        fill: str | None = None,
        fill_opacity: float = 1.0,
        opacity: float | None = None,
    ) -> None:
        pts = [(float(p[0]), float(p[1])) for p in points]
        if len(pts) < 2:
            return
        prim: dict[str, Any] = {
            "kind": "poly",
            "pts": pts,
            "layer": layer,
            "closed": closed,
            "stroke": stroke,
            "fill": fill,
            "fill_opacity": fill_opacity,
        }
        if dash is not _UNSET:
            prim["dash"] = dash
        if opacity is not None:
            prim["opacity"] = opacity
        self._prims.append(prim)

    def polygon(
        self,
        points: Iterable[Point],
        layer: str,
        *,
        fill: str | None = None,
        fill_opacity: float = 1.0,
        stroke: bool = True,
        dash: Any = _UNSET,
        hatch: bool = False,
        hatch_spacing: float = 1.0,
        hatch_angle: float = 45.0,
        hatch_opacity: float = 1.0,
    ) -> None:
        pts = [(float(p[0]), float(p[1])) for p in points]
        self.polyline(
            pts,
            layer,
            closed=True,
            dash=dash,
            stroke=stroke,
            fill=fill,
            fill_opacity=fill_opacity,
        )
        if hatch:
            self.hatch_region(pts, spacing=hatch_spacing, angle=hatch_angle, opacity=hatch_opacity)

    def hatch_region(
        self,
        points: Iterable[Point],
        *,
        spacing: float = 1.0,
        angle: float = 45.0,
        layer: str = "hatch",
        opacity: float = 1.0,
    ) -> None:
        pts = [(float(p[0]), float(p[1])) for p in points]
        for p1, p2 in g.hatch_lines(pts, spacing=spacing, angle_deg=angle):
            self.polyline([p1, p2], layer, opacity=opacity)

    def circle(
        self,
        center: Point,
        radius: float,
        layer: str,
        *,
        fill: str | None = None,
        fill_opacity: float = 1.0,
        stroke: bool = True,
        dash: Any = _UNSET,
        hatch: bool = False,
        hatch_spacing: float = 1.0,
        hatch_angle: float = 45.0,
    ) -> None:
        prim: dict[str, Any] = {
            "kind": "circle",
            "c": (float(center[0]), float(center[1])),
            "r": float(radius),
            "layer": layer,
            "stroke": stroke,
            "fill": fill,
            "fill_opacity": fill_opacity,
        }
        if dash is not _UNSET:
            prim["dash"] = dash
        self._prims.append(prim)
        if hatch and radius > 0:
            poly = g.arc_points(center[0], center[1], radius, 0.0, 360.0, n=72)[:-1]
            self.hatch_region(poly, spacing=hatch_spacing, angle=hatch_angle)

    def arc(
        self,
        center: Point,
        radius: float,
        a0: float,
        a1: float,
        layer: str,
        *,
        dash: Any = _UNSET,
        n: int | None = None,
        stroke: bool = True,
    ) -> None:
        pts = g.arc_points(center[0], center[1], radius, a0, a1, n=n)
        self.polyline(pts, layer, dash=dash, stroke=stroke)

    def text(
        self,
        p: Point,
        s: Any,
        *,
        layer: str = "text",
        size: float = 12.0,
        anchor: str = "middle",
        weight: str = "500",
        color: str | None = None,
        rotation: float = 0.0,
        dy: float = 0.0,
        halo: bool = True,
    ) -> None:
        if s is None or str(s) == "":
            return
        self._prims.append(
            {
                "kind": "text",
                "p": (float(p[0]), float(p[1])),
                "text": str(s),
                "layer": layer,
                "size": float(size),
                "anchor": anchor,
                "weight": weight,
                "color": color,
                "rotation": float(rotation),
                "dy": float(dy),
                "halo": halo,
            }
        )

    def arrow(
        self,
        p1: Point,
        p2: Point,
        *,
        layer: str = "marking",
        head: float = 1.7,
        half: float = 0.75,
    ) -> None:
        self.polyline([p1, p2], layer)
        u = g.norm(g.sub(p2, p1))
        n = g.left_normal(u)
        base = g.sub(p2, g.mul(u, head))
        color = LAYERS.get(layer, {}).get("fill") or LAYERS.get(layer, {}).get("stroke") or "#eef4ff"
        self.polygon([p2, g.add(base, g.mul(n, half)), g.sub(base, g.mul(n, half))], layer, stroke=False, fill=color)

    def arc_arrow(
        self,
        center: Point,
        radius: float,
        a0: float,
        a1: float,
        *,
        layer: str = "marking",
        head: float = 1.9,
        half: float = 0.8,
    ) -> None:
        pts = g.arc_points(center[0], center[1], radius, a0, a1)
        self.polyline(pts, layer)
        sign = 1.0 if a1 >= a0 else -1.0
        rad = radians(a1)
        p_end = (center[0] + radius * cos(rad), center[1] + radius * sin(rad))
        tangent = (-sin(rad) * sign, cos(rad) * sign)
        n = g.left_normal(tangent)
        base = g.sub(p_end, g.mul(tangent, head))
        color = LAYERS.get(layer, {}).get("fill") or LAYERS.get(layer, {}).get("stroke") or "#eef4ff"
        self.polygon([p_end, g.add(base, g.mul(n, half)), g.sub(base, g.mul(n, half))], layer, stroke=False, fill=color)

    def dim_aligned(
        self,
        p1: Point,
        p2: Point,
        offset: float,
        label: str,
        *,
        text_size: float = 11.0,
        tick: float = 0.55,
        gap: float = 0.25,
        ext: float = 0.4,
    ) -> None:
        if g.dist(p1, p2) < 1e-9:
            return
        d = g.norm(g.sub(p2, p1))
        n = g.left_normal(d)
        a = g.add(p1, g.mul(n, offset))
        b = g.add(p2, g.mul(n, offset))
        sign = 1.0 if offset >= 0 else -1.0
        for p, q in ((p1, a), (p2, b)):
            self.line(g.add(p, g.mul(n, sign * gap)), g.add(q, g.mul(n, sign * ext)), "dimension")
        self.line(a, b, "dimension")
        slash = g.norm(g.add(d, n))
        for p in (a, b):
            self.line(g.sub(p, g.mul(slash, tick)), g.add(p, g.mul(slash, tick)), "dimension")
        mid = g.mul(g.add(a, b), 0.5)
        self.text(mid, label, size=text_size, anchor="middle", color=DIM_TEXT_COLOR, dy=-9.0)

    def station_ticks(
        self,
        path: Sequence[Point],
        step: float,
        *,
        start_chainage: float = 0.0,
        tick: float = 0.85,
        label_offset: float = 1.55,
        label_every: int = 1,
    ) -> None:
        """Draw chainage ticks (桩号) along a centreline path."""
        for idx, (pos, tangent, chainage) in enumerate(g.stations(path, step)):
            normal = g.left_normal(tangent)
            self.line(
                g.sub(pos, g.mul(normal, tick)),
                g.add(pos, g.mul(normal, tick)),
                "dimension",
            )
            if idx % label_every == 0:
                label_point = g.sub(pos, g.mul(normal, label_offset))
                self.text(
                    label_point,
                    format_chainage(start_chainage + chainage),
                    size=10.0,
                    anchor="middle",
                    color=DIM_TEXT_COLOR,
                    halo=True,
                )

    # ------------------------------------------------------------------ SVG output
    def to_svg(self) -> str:
        W, H = 960.0, 660.0
        frame = 10.0
        title_h = 52.0
        view_x0, view_y0 = 30.0, 24.0
        view_x1 = W - 30.0
        view_y1 = H - frame - title_h - 10.0
        view_w = view_x1 - view_x0
        view_h = view_y1 - view_y0

        xs: list[float] = []
        ys: list[float] = []
        for prim in self._prims:
            if prim["kind"] == "poly":
                for x, y in prim["pts"]:
                    xs.append(x)
                    ys.append(y)
            elif prim["kind"] == "circle":
                cx, cy = prim["c"]
                r = prim["r"]
                xs.extend((cx - r, cx + r))
                ys.extend((cy - r, cy + r))
            elif prim["kind"] == "text":
                xs.append(prim["p"][0])
                ys.append(prim["p"][1])

        if xs:
            minx, maxx = min(xs), max(xs)
            miny, maxy = min(ys), max(ys)
        else:
            minx, maxx, miny, maxy = 0.0, 1.0, 0.0, 1.0
        span_x = maxx - minx
        span_y = maxy - miny

        pad = 16.0
        draw_x0, draw_x1 = view_x0 + pad, view_x1 - pad
        draw_y0, draw_y1 = view_y0 + pad, view_y1 - pad - 30.0
        avail_w = draw_x1 - draw_x0
        avail_h = draw_y1 - draw_y0
        sx = avail_w / span_x if span_x > 1e-6 else 1e9
        sy = avail_h / span_y if span_y > 1e-6 else 1e9
        scale = min(sx, sy, 26.0)
        if not isfinite(scale) or scale <= 0:
            scale = 10.0
        ox = draw_x0 + (avail_w - span_x * scale) / 2.0 - minx * scale
        oy = draw_y0 + (avail_h - span_y * scale) / 2.0 + maxy * scale

        def px(x: float) -> float:
            return round(x * scale + ox, 2)

        def py(y: float) -> float:
            return round(oy - y * scale, 2)

        out: list[str] = []
        out.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_f(W)} {_f(H)}" width="100%" '
            f'preserveAspectRatio="xMidYMid meet" role="img" aria-label="{escape(self.title, {chr(34): "&quot;"})}">'
        )
        out.append("<defs>")
        out.append(
            '<pattern id="grid-minor" width="20" height="20" patternUnits="userSpaceOnUse">'
            '<path d="M20 0H0V20" fill="none" stroke="#142033" stroke-width="0.8"/></pattern>'
        )
        out.append(
            '<pattern id="grid-major" width="100" height="100" patternUnits="userSpaceOnUse">'
            '<rect width="100" height="100" fill="url(#grid-minor)"/>'
            '<path d="M100 0H0V100" fill="none" stroke="#1d2e49" stroke-width="1"/></pattern>'
        )
        out.append("</defs>")
        out.append(f'<rect width="{_f(W)}" height="{_f(H)}" fill="#0b1220"/>')
        out.append(
            f'<rect x="{_f(frame)}" y="{_f(frame)}" width="{_f(W - 2 * frame)}" height="{_f(H - 2 * frame)}" '
            'fill="url(#grid-major)" stroke="#2b4265" stroke-width="1.4"/>'
        )

        used = sorted({p["layer"] for p in self._prims}, key=lambda l: LAYERS.get(l, {}).get("z", 50))
        by_layer: dict[str, list[dict[str, Any]]] = {layer: [] for layer in used}
        for prim in self._prims:
            by_layer[prim["layer"]].append(prim)

        for layer in used:
            out.append(f'<g data-layer="{escape(layer)}">')
            buckets: dict[str, list[str]] = {}
            texts: list[str] = []
            for prim in by_layer[layer]:
                if prim["kind"] == "text":
                    texts.append(self._emit_text(prim, px, py))
                    continue
                attrs = self._prim_attrs(prim, scale)
                buckets.setdefault(attrs, []).append(self._prim_d(prim, px, py, scale))
            for attrs, fragments in buckets.items():
                out.append(f'<path d="{" ".join(fragments)}"{attrs}/>')
            out.extend(texts)
            out.append("</g>")

        out.extend(self._overlays(W, H, frame, title_h, view_x0, view_y0, view_x1, view_y1, scale, used))
        out.append("</svg>")
        return "\n".join(out)

    def _prim_attrs(self, prim: dict[str, Any], scale: float) -> str:
        layer = prim["layer"]
        style = LAYERS.get(layer, {})
        dash = prim.get("dash", style.get("dash"))
        dash_attr = ""
        if dash:
            parts = [f"{_f(max(d * scale, 0.01))}" for d in dash]
            if parts and not all(float(v) <= 0.01 for v in parts):
                dash_attr = f' stroke-dasharray="{" ".join(parts)}"'

        stroke = style.get("stroke", "none") if prim.get("stroke", True) else "none"
        if stroke and stroke != "none":
            width = float(style.get("width", 1.2))
            attrs = (
                f' stroke="{stroke}" stroke-width="{width:g}"'
                f'{dash_attr} stroke-linecap="round" stroke-linejoin="round"'
            )
        else:
            attrs = ' stroke="none"'

        kind = prim["kind"]
        is_closed = kind == "circle" or bool(prim.get("closed"))
        fill = prim.get("fill")
        if fill is None and is_closed:
            fill = style.get("fill")
        if fill and fill != "none" and layer != "hatch":
            attrs += f' fill="{fill}"'
            if prim.get("fill_opacity", 1.0) < 1.0:
                attrs += f' fill-opacity="{prim["fill_opacity"]:g}"'
        else:
            attrs += ' fill="none"'

        if prim.get("opacity") is not None:
            attrs += f' opacity="{prim["opacity"]:g}"'
        return attrs

    def _prim_d(self, prim: dict[str, Any], px: Any, py: Any, scale: float) -> str:
        if prim["kind"] == "circle":
            cx, cy = prim["c"]
            r = max(prim["r"] * scale, 0.6)
            x, y = px(cx), py(cy)
            return (
                f"M{_f(x + r)} {_f(y)}"
                f"a{r:g} {r:g} 0 1 0 {_f(-2 * r)} 0"
                f"a{r:g} {r:g} 0 1 0 {_f(2 * r)} 0Z"
            )
        pts = prim["pts"]
        d = f"M{_f(px(pts[0][0]))} {_f(py(pts[0][1]))}"
        for x, y in pts[1:]:
            d += f"L{_f(px(x))} {_f(py(y))}"
        if prim.get("closed"):
            d += "Z"
        return d

    def _emit_text(self, prim: dict[str, Any], px: Any, py: Any) -> str:
        style = LAYERS.get(prim["layer"], {})
        x = px(prim["p"][0])
        y = round(py(prim["p"][1]) + prim["dy"], 2)
        color = prim.get("color") or style.get("fill") or "#d7e6ff"
        attrs = [
            f'x="{_f(x)}"',
            f'y="{_f(y)}"',
            f'fill="{color}"',
            f'font-size="{prim["size"]:g}"',
            f'font-weight="{prim["weight"]}"',
            f'text-anchor="{prim["anchor"]}"',
            'dominant-baseline="middle"',
            f'font-family="{FONT_ATTR}"',
        ]
        if prim.get("rotation"):
            attrs.append(f'transform="rotate({_f(prim["rotation"])} {_f(x)} {_f(y)})"')
        if prim.get("halo"):
            attrs.append(
                'paint-order="stroke" stroke="#0b1220" stroke-width="3.2" '
                'stroke-opacity="0.86" stroke-linejoin="round"'
            )
        return f"<text {' '.join(attrs)}>{escape(prim['text'])}</text>"

    def _overlays(
        self,
        W: float,
        H: float,
        frame: float,
        title_h: float,
        view_x0: float,
        view_y0: float,
        view_x1: float,
        view_y1: float,
        scale: float,
        used_layers: Sequence[str],
    ) -> list[str]:
        out: list[str] = []

        # --- legend (top-left)
        legend_items = [l for l in used_layers if l in LEGEND_LAYERS]
        if legend_items:
            lx, ly = view_x0 + 10.0, view_y0 + 10.0
            row_h = 17.0
            lw = 166.0
            lh = 24.0 + row_h * len(legend_items)
            out.append(
                f'<rect x="{_f(lx)}" y="{_f(ly)}" width="{_f(lw)}" height="{_f(lh)}" rx="6" '
                'fill="#0d1729" fill-opacity="0.88" stroke="#243a5c" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{_f(lx + 10)}" y="{_f(ly + 15)}" fill="#7f96b8" font-size="9.5" '
                f'letter-spacing="0.08em" font-family="{FONT_ATTR}">图层 LAYERS</text>'
            )
            for i, layer in enumerate(legend_items):
                y = ly + 24.0 + row_h * i + 8.0
                out.append(_sample_layer_svg(layer, lx + 10.0, y))
                label = LAYERS[layer]["label"]
                out.append(
                    f'<text x="{_f(lx + 40)}" y="{_f(y + 3.5)}" fill="#b9cbe6" font-size="10.5" '
                    f'dominant-baseline="middle" font-family="{FONT_ATTR}">{escape(label)}</text>'
                )

        # --- north arrow (top-right)
        nx, ny = view_x1 - 34.0, view_y0 + 34.0
        out.append(
            f'<circle cx="{_f(nx)}" cy="{_f(ny)}" r="16" fill="#0d1729" fill-opacity="0.82" '
            'stroke="#3a5278" stroke-width="1"/>'
        )
        out.append(
            f'<path d="M{_f(nx)} {_f(ny - 11)} L{_f(nx + 5)} {_f(ny + 6)} '
            f'L{_f(nx)} {_f(ny + 2.5)} L{_f(nx - 5)} {_f(ny + 6)} Z" fill="#dbe9ff"/>'
        )
        out.append(
            f'<text x="{_f(nx)}" y="{_f(ny + 39)}" fill="#b9cbe6" font-size="10" '
            f'text-anchor="middle" font-family="{FONT_ATTR}">N</text>'
        )

        # --- scale bar (bottom-left of viewport)
        choices = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000, 2000]
        feasible = [v for v in choices if v * scale <= 170.0]
        bar_m = feasible[-1] if feasible else choices[0]
        bar_px = bar_m * scale
        bx = view_x0 + 12.0
        by = view_y1 - 18.0
        seg_w = bar_px / 4.0
        out.append(
            f'<text x="{_f(bx)}" y="{_f(by - 10)}" fill="#7f96b8" font-size="9.5" '
            f'font-family="{FONT_ATTR}">比例尺 SCALE</text>'
        )
        for i in range(4):
            fill = "#e8f0ff" if i % 2 == 0 else "#0d1729"
            out.append(
                f'<rect x="{_f(bx + seg_w * i)}" y="{_f(by)}" width="{_f(seg_w)}" height="6" '
                f'fill="{fill}" stroke="#9fb3d1" stroke-width="0.9"/>'
            )
        out.append(
            f'<text x="{_f(bx)}" y="{_f(by + 19)}" fill="#b9cbe6" font-size="10" '
            f'font-family="{FONT_ATTR}">0</text>'
        )
        out.append(
            f'<text x="{_f(bx + bar_px)}" y="{_f(by + 19)}" fill="#b9cbe6" font-size="10" '
            f'text-anchor="end" font-family="{FONT_ATTR}">{_f(bar_m)} m</text>'
        )

        # --- notes panel (bottom-right of viewport)
        if self.notes:
            line_h = 15.0

            def _estimate(text: str) -> float:
                return sum(6.2 if ord(c) < 128 else 10.8 for c in text)

            panel_w = min(360.0, 30.0 + max(_estimate(s) for s in self.notes) + 16.0)
            panel_h = 22.0 + line_h * len(self.notes)
            px1 = view_x1 - 10.0
            py1 = view_y1 - 10.0
            px0 = px1 - panel_w
            py0 = py1 - panel_h
            out.append(
                f'<rect x="{_f(px0)}" y="{_f(py0)}" width="{_f(panel_w)}" height="{_f(panel_h)}" rx="6" '
                'fill="#0d1729" fill-opacity="0.88" stroke="#243a5c" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{_f(px0 + 10)}" y="{_f(py0 + 14)}" fill="#7f96b8" font-size="9.5" '
                f'letter-spacing="0.08em" font-family="{FONT_ATTR}">说明 NOTES</text>'
            )
            for i, line in enumerate(self.notes):
                out.append(
                    f'<text x="{_f(px0 + 10)}" y="{_f(py0 + 22 + line_h * (i + 1))}" fill="#b9cbe6" '
                    f'font-size="10.5" font-family="{FONT_ATTR}">{escape(line)}</text>'
                )

        # --- title block (bottom band)
        tb_x0, tb_x1 = 18.0, W - 18.0
        tb_y1 = H - frame
        tb_y0 = tb_y1 - title_h
        tb_w = tb_x1 - tb_x0
        ratio = 3779.5276 / scale
        if ratio < 10:
            nice_ratio = round(ratio)
        elif ratio < 100:
            nice_ratio = int(round(ratio / 5.0) * 5)
        else:
            nice_ratio = int(round(ratio / 10.0) * 10)
        cells = [
            ("图名 TITLE", f"道路平面图 · {self.title}", 0.44),
            ("比例 SCALE", f"约 1 : {max(nice_ratio, 1)}", 0.15),
            ("单位 UNIT", "m · 96 dpi", 0.13),
            ("图号 DWG", self.code, 0.13),
            ("日期 DATE", date.today().isoformat(), 0.15),
        ]
        out.append(
            f'<rect x="{_f(tb_x0)}" y="{_f(tb_y0)}" width="{_f(tb_w)}" height="{_f(title_h)}" rx="4" '
            'fill="#0d1729" fill-opacity="0.94" stroke="#3a5278" stroke-width="1.2"/>'
        )
        cursor = tb_x0
        for i, (label, value, frac) in enumerate(cells):
            cw = tb_w * frac
            if i > 0:
                out.append(
                    f'<line x1="{_f(cursor)}" y1="{_f(tb_y0)}" x2="{_f(cursor)}" y2="{_f(tb_y1)}" '
                    'stroke="#2b4265" stroke-width="1"/>'
                )
            out.append(
                f'<text x="{_f(cursor + 10)}" y="{_f(tb_y0 + 16)}" fill="#7f96b8" font-size="8.5" '
                f'letter-spacing="0.08em" font-family="{FONT_ATTR}">{escape(label)}</text>'
            )
            value_size = 13.0 if i == 0 else 12.0
            out.append(
                f'<text x="{_f(cursor + 10)}" y="{_f(tb_y0 + 38)}" fill="#e8f0ff" '
                f'font-size="{value_size:g}" font-weight="600" font-family="{FONT_ATTR}">{escape(value)}</text>'
            )
            cursor += cw
        return out


def format_chainage(metres: float) -> str:
    """Format a chainage in metres as K0+000 style text."""
    value = float(metres)
    sign = "-" if value < 0 else ""
    value = abs(value)
    km = int(value // 1000)
    m = int(round(value - km * 1000))
    if m >= 1000:
        km += 1
        m -= 1000
    return f"{sign}K{km}+{m:03d}"

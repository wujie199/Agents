"""十字 / T 型（丁字）交叉口平面图模板。"""
from __future__ import annotations

from math import atan2, cos, degrees, radians, sin
from typing import Any, Mapping

from ..canvas import DIM_TEXT_COLOR, RoadDrawing
from ..geometry import outward_offset
from ..params import choice, flag, integer, number, text, unknown_keys

ALLOWED = (
    "kind",
    "leg_length",
    "lanes",
    "lane_width",
    "curb_radius",
    "sidewalk",
    "crosswalks",
    "label",
)


def build(params: Mapping[str, Any]) -> RoadDrawing:
    kind = choice(params, "kind", "cross", ("cross", "tee"))
    leg_length = number(params, "leg_length", 60.0, lo=20.0, hi=500.0)
    lanes = integer(params, "lanes", 2, lo=1, hi=5)
    lane_width = number(params, "lane_width", 3.5, lo=2.4, hi=7.0)
    curb_radius = number(params, "curb_radius", 12.0, lo=1.0, hi=60.0)
    sidewalk = number(params, "sidewalk", 2.5, lo=0.0, hi=15.0)
    crosswalks = flag(params, "crosswalks", True)
    label = text(params, "label", "")

    W = lanes * lane_width
    z0 = W + curb_radius
    if leg_length < z0 + 14.0:
        raise ValueError(
            f"leg_length={leg_length:g} 过短：需不小于 路半宽 {W:g} + 转角半径 {curb_radius:g} + 14 m"
        )
    L, r = leg_length, curb_radius

    d = RoadDrawing()
    d.title = "十字交叉口平面图" if kind == "cross" else "T 型交叉口平面图"
    d.code = "RD-IX"

    def corner(sx: int, sy: int) -> list[tuple[float, float]]:
        cx, cy = sx * (W + r), sy * (W + r)
        base = degrees(atan2(-sy, -sx))
        a0, a1 = base - 45.0, base + 45.0
        steps = 20
        pts = []
        for i in range(steps + 1):
            a = radians(a0 + (a1 - a0) * i / steps)
            pts.append((cx + r * cos(a), cy + r * sin(a)))
        return pts

    if kind == "cross":
        outline: list[tuple[float, float]] = [(-L, W)]
        outline += corner(-1, 1)
        outline += [(-W, L), (W, L)]
        outline += corner(1, 1)
        outline += [(L, W), (L, -W)]
        outline += corner(1, -1)
        outline += [(W, -L), (-W, -L), (-W, -W - r)]
        outline += corner(-1, -1)
        outline += [(-L, -W)]
    else:
        outline = [(-L, W)]
        outline += corner(-1, 1)
        outline += [(-W, L), (W, L)]
        outline += corner(1, 1)
        outline += [(L, W), (L, -W), (-L, -W)]

    # 车行道铺装
    d.polygon(outline, "asphalt")

    # 人行道带 + 用地外缘
    if sidewalk > 0:
        outer_poly = outward_offset(outline, sidewalk)
        band = list(outline) + list(reversed(outer_poly))
        d.hatch_region(band, spacing=1.2, angle=45.0)
        d.polyline(outer_poly, "sidewalk", closed=True)

    d.polyline(outline, "edge", closed=True)

    # 中心线（贯穿交叉口）
    d.line((-L, 0), (L, 0), "centerline", dash=(3.0, 1.5))
    if kind == "cross":
        d.line((0, -L), (0, L), "centerline", dash=(3.0, 1.5))
    else:
        d.line((0, 0), (0, L), "centerline", dash=(3.0, 1.5))

    def draw_leg(direction: tuple[float, float]) -> None:
        ux, uy = direction
        # 进口方向（朝向交叉口）=-u；其右侧为进口半幅
        tx, ty = -ux, -uy
        nx, ny = ty, -tx

        def P(s: float, t: float) -> tuple[float, float]:
            return (ux * s + nx * t, uy * s + ny * t)

        s_line = z0 + (5.8 if crosswalks else 0.0)

        # 车道分界线
        for i in range(1, lanes):
            off = i * lane_width
            for sign in (1.0, -1.0):
                d.polyline([P(s_line, sign * off), P(L, sign * off)], "lane")

        if crosswalks:
            # 斑马线（条带沿行车方向）
            s0, s1 = z0 + 1.0, z0 + 4.4
            t = -W + 0.45
            while t + 0.45 <= W - 0.2:
                d.polygon(
                    [P(s0, t), P(s1, t), P(s1, t + 0.45), P(s0, t + 0.45)],
                    "marking",
                    fill="#eef4ff",
                    stroke=False,
                )
                t += 0.9
            # 停止线（仅进口半幅）
            s_stop0, s_stop1 = z0 + 5.0, z0 + 5.45
            d.polygon(
                [P(s_stop0, 0.25), P(s_stop1, 0.25), P(s_stop1, W - 0.25), P(s_stop0, W - 0.25)],
                "marking",
                fill="#eef4ff",
                stroke=False,
            )

        # 导向箭头
        arrow_len = min(5.5, max(2.6, leg_length * 0.07))
        if leg_length >= z0 + 11.0 + arrow_len + 0.5:
            for i in range(lanes):
                for sign, travel_in in ((1.0, True), (-1.0, False)):
                    tc = sign * (i + 0.5) * lane_width
                    s_near = z0 + 11.0
                    s_far = s_near + arrow_len
                    if travel_in:
                        d.arrow(P(s_far, tc), P(s_near, tc), head=min(1.7, arrow_len * 0.32), half=0.62)
                    else:
                        d.arrow(P(s_near, tc), P(s_far, tc), head=min(1.7, arrow_len * 0.32), half=0.62)

    legs = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)]
    if kind == "cross":
        legs.append((0.0, -1.0))
    for leg in legs:
        draw_leg(leg)

    # 缘石转弯半径标注
    cc = (W + r, W + r)
    mid_dir = (cos(radians(225.0)), sin(radians(225.0)))
    arc_mid = (cc[0] + r * mid_dir[0], cc[1] + r * mid_dir[1])
    d.line(cc, arc_mid, "dimension", dash=(1.0, 0.8))
    label_pt = (cc[0] + r * 0.58 * mid_dir[0], cc[1] + r * 0.58 * mid_dir[1])
    d.text(label_pt, f"R{r:g}", size=10.5, color=DIM_TEXT_COLOR)

    # 尺寸标注
    side_off = max(4.2, 0.06 * L)
    d.dim_aligned((-L, -W), (-L, W), side_off, f"{2 * W:g} m")
    d.dim_aligned((-L, -W), (L, -W), -side_off, f"横向 {2 * L:g} m")
    if kind == "cross":
        d.dim_aligned((W, -L), (W, L), -side_off, f"纵向 {2 * L:g} m")
    else:
        d.dim_aligned((W, 0), (W, L), -side_off, f"支路 {L:g} m")

    if label:
        top = L + sidewalk + max(2.6, 0.045 * L)
        d.text((0.0, top), label, size=13.0, weight="600")

    kind_cn = "十字交叉口" if kind == "cross" else "T 型（丁字）交叉口"
    d.notes = [
        f"{kind_cn}：缘石转弯半径 R = {r:g} m，转角处圆弧顺接",
        f"相交道路双向 {lanes * 2} 车道（车道宽 {lane_width:g} m），车行道宽 {2 * W:g} m",
        "含中心线、车道分界线、斑马线、停止线、导向箭头",
        "单位 m；右侧通行，进口道靠右行驶",
    ]
    d.summary = (
        f"{kind_cn}：各支路长 {leg_length:g} m，双向 {lanes}×2 车道（车道宽 {lane_width:g} m），"
        f"车行道宽 {2 * W:g} m，缘石转弯半径 {r:g} m，人行道 {sidewalk:g} m"
        + ("，设斑马线与停止线。" if crosswalks else "。")
    )
    d.meta = {
        "road_type": "intersection",
        "kind": kind,
        "leg_length": leg_length,
        "lanes": lanes,
        "lane_width": lane_width,
        "curb_radius": curb_radius,
        "sidewalk": sidewalk,
        "crosswalks": crosswalks,
        "road_width": round(2 * W, 3),
        "ignored_params": unknown_keys(params, ALLOWED),
    }
    return d

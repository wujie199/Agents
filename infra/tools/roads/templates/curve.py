"""圆曲线 / 弯道道路平面图模板（左转弯，带切线引入段）。"""
from __future__ import annotations

from math import cos, radians, sin, tan
from typing import Any, Mapping

from ..canvas import DIM_TEXT_COLOR, RoadDrawing
from ..params import choice, integer, number, text, unknown_keys

ALLOWED = (
    "radius",
    "angle",
    "lanes",
    "lane_width",
    "shoulder",
    "sidewalk",
    "lead",
    "centerline",
    "label",
    "start_chainage",
)


def build(params: Mapping[str, Any]) -> RoadDrawing:
    radius = number(params, "radius", 60.0, lo=8.0, hi=2000.0)
    angle = number(params, "angle", 60.0, lo=5.0, hi=170.0)
    lanes = integer(params, "lanes", 2, lo=1, hi=6)
    lane_width = number(params, "lane_width", 3.5, lo=2.0, hi=7.0)
    shoulder = number(params, "shoulder", 0.75, lo=0.0, hi=10.0)
    sidewalk = number(params, "sidewalk", 2.0, lo=0.0, hi=15.0)
    lead = number(params, "lead", 20.0, lo=0.0, hi=300.0)
    centerline = choice(params, "centerline", "dashed", ("solid", "dashed", "double", "none"))
    label = text(params, "label", "")
    start_chainage = number(params, "start_chainage", 0.0, lo=-1e6, hi=1e6)

    road_half = lanes * lane_width
    outer = road_half + shoulder
    outer2 = outer + sidewalk
    if radius <= outer2 + 0.5:
        raise ValueError(
            f"弯道半径 radius={radius:g} 必须大于道路半幅宽 {outer2:g} m 加 0.5 m 余量，"
            "请增大 radius 或减小车道/路肩/人行道宽度"
        )

    theta = radians(angle)
    theta_val = angle
    d = RoadDrawing()
    d.title = "圆曲线 / 弯道平面图"
    d.code = "RD-CV"

    center = (0.0, radius)
    t_end = (cos(theta), sin(theta))
    n_arc = max(18, int(theta_val / 2.0) + 10)

    def arc_pt(a: float, off: float) -> tuple[float, float]:
        r = radius - off
        return (r * sin(a), radius - r * cos(a))

    def path(off: float) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        if lead > 0:
            pts.append((-lead, off))
        for i in range(n_arc + 1):
            pts.append(arc_pt(theta * i / n_arc, off))
        if lead > 0:
            e = arc_pt(theta, off)
            pts.append((e[0] + t_end[0] * lead, e[1] + t_end[1] * lead))
        return pts

    # 车行道 + 路肩铺装
    corridor = path(outer) + list(reversed(path(-outer)))
    d.polygon(corridor, "asphalt")

    # 路肩
    if shoulder > 0:
        for s in (1.0, -1.0):
            band = path(s * road_half) + list(reversed(path(s * outer)))
            d.hatch_region(band, spacing=1.0, angle=45.0)
            d.polyline(path(s * outer), "shoulder")

    # 人行道
    if sidewalk > 0:
        for s in (1.0, -1.0):
            band = path(s * outer) + list(reversed(path(s * outer2)))
            d.hatch_region(band, spacing=1.4, angle=135.0)
            d.polyline(path(s * outer2), "sidewalk")

    # 车道分界线
    for i in range(1, lanes):
        off = i * lane_width
        d.polyline(path(off), "lane")
        d.polyline(path(-off), "lane")

    # 道路边线
    for s in (1.0, -1.0):
        d.polyline(path(s * road_half), "edge")

    # 中心线
    if centerline == "solid":
        d.polyline(path(0.0), "centerline", dash=())
    elif centerline == "dashed":
        d.polyline(path(0.0), "centerline", dash=(3.0, 1.6))
    elif centerline == "double":
        d.polyline(path(0.16), "centerline", dash=())
        d.polyline(path(-0.16), "centerline", dash=())

    # 车道导向箭头（右侧通行：外侧车道沿 +a，内侧车道沿 -a）
    if radius > 12:
        mid_a = theta * 0.5
        for s in (1.0, -1.0):
            ta = (cos(mid_a), sin(mid_a))
            dirx = -ta[0] if s > 0 else ta[0]
            diry = -ta[1] if s > 0 else ta[1]
            for i in range(lanes):
                off = s * (i + 0.5) * lane_width
                cx, cy = arc_pt(mid_a, off)
                half_len = min(2.8, max(1.6, radius * theta * 0.06))
                d.arrow(
                    (cx - dirx * half_len, cy - diry * half_len),
                    (cx + dirx * half_len, cy + diry * half_len),
                    head=min(1.7, half_len * 0.6),
                    half=0.62,
                )

    # 桩号刻度（沿中心线）
    c_path = path(0.0)
    arc_len = radius * theta
    total_len = arc_len + 2.0 * lead
    step = 20.0 if total_len <= 160 else (30.0 if total_len <= 280 else 50.0)
    d.station_ticks(c_path, step, start_chainage=start_chainage, tick=0.9, label_offset=1.6)

    # 曲线要素：交点 JD、切线
    tangent_len = radius * tan(theta / 2.0)
    start_pt = (0.0, 0.0)
    end_pt = arc_pt(theta, 0.0)
    jd = (tangent_len, 0.0)
    d.line(start_pt, jd, "dimension", dash=(1.3, 1.0), opacity=0.8)
    d.line(jd, end_pt, "dimension", dash=(1.3, 1.0), opacity=0.8)
    d.circle(jd, max(0.3, radius * 0.006), "dimension")
    d.text((jd[0], jd[1] + max(1.0, radius * 0.03)), "JD", size=10.5, color=DIM_TEXT_COLOR)

    # 起点 / 终点标记
    d.circle(start_pt, max(0.28, radius * 0.005), "dimension")
    d.circle(end_pt, max(0.28, radius * 0.005), "dimension")
    d.text((start_pt[0] - 0.9, start_pt[1] + 0.8), "ZY", size=10.5, anchor="end", color=DIM_TEXT_COLOR)
    d.text(
        (end_pt[0] + t_end[0] * 1.0, end_pt[1] + t_end[1] * 1.0),
        "YZ",
        size=10.5,
        anchor="start",
        color=DIM_TEXT_COLOR,
    )

    # 半径与转角标注
    mid_arc = arc_pt(theta / 2.0, 0.0)
    d.line(center, mid_arc, "dimension", dash=(1.2, 0.9))
    rmid = ((center[0] + mid_arc[0]) / 2.0, (center[1] + mid_arc[1]) / 2.0)
    d.text(
        (rmid[0], rmid[1] + max(1.1, radius * 0.025)),
        f"R = {radius:g} m",
        size=11.0,
        color=DIM_TEXT_COLOR,
    )
    d.text(
        (center[0], center[1] + max(2.0, radius * 0.045)),
        f"α = {angle:g}°",
        size=11.0,
        color=DIM_TEXT_COLOR,
    )

    # 路幅宽度尺寸
    total_width = 2.0 * outer2
    side_off = max(3.0, 0.05 * max(total_len, 2.0 * outer2))
    x_ref = -lead
    d.dim_aligned((x_ref, -outer2), (x_ref, outer2), side_off, f"B = {total_width:g} m")

    if label:
        lp = arc_pt(theta / 2.0, -(outer2 + max(2.6, 0.05 * arc_len)))
        d.text(lp, label, size=13.0, weight="600")

    d.notes = [
        f"圆曲线 R = {radius:g} m，转角 α = {angle:g}°",
        f"切线长 T = {tangent_len:.1f} m，曲线长 L = {arc_len:.1f} m（含切线引入段 {lead:g} m）",
        f"路幅总宽 {total_width:g} m，双向 {lanes * 2} 车道（车道宽 {lane_width:g} m）",
        f"单位 m；桩号沿中心线每 {step:g} m 标注",
    ]
    d.summary = (
        f"弯道（圆曲线）：半径 R = {radius:g} m，转角 {angle:g}°，曲线长 {arc_len:.1f} m，"
        f"切线长 {tangent_len:.1f} m，双向 {lanes}×2 车道（车道宽 {lane_width:g} m），"
        f"路幅总宽 {total_width:g} m。"
    )
    d.meta = {
        "road_type": "curve",
        "radius": radius,
        "angle": angle,
        "lanes": lanes,
        "lane_width": lane_width,
        "shoulder": shoulder,
        "sidewalk": sidewalk,
        "lead": lead,
        "centerline": centerline,
        "arc_length": round(arc_len, 3),
        "tangent_length": round(tangent_len, 3),
        "total_width": round(total_width, 3),
        "ignored_params": unknown_keys(params, ALLOWED),
    }
    return d

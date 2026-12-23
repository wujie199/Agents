"""直线 / 城市道路平面图模板."""
from __future__ import annotations

from typing import Any, Mapping

from .. import geometry as g
from ..canvas import RoadDrawing
from ..params import choice, flag, integer, number, text, unknown_keys

ALLOWED = (
    "length",
    "lanes",
    "lane_width",
    "shoulder",
    "sidewalk",
    "median",
    "centerline",
    "crosswalk",
    "label",
    "start_chainage",
)


def build(params: Mapping[str, Any]) -> RoadDrawing:
    length = number(params, "length", 120.0, lo=5.0, hi=3000.0)
    lanes = integer(params, "lanes", 2, lo=1, hi=8)
    lane_width = number(params, "lane_width", 3.5, lo=2.0, hi=7.0)
    shoulder = number(params, "shoulder", 0.75, lo=0.0, hi=10.0)
    sidewalk = number(params, "sidewalk", 2.0, lo=0.0, hi=15.0)
    median = number(params, "median", 0.0, lo=0.0, hi=20.0)
    centerline = choice(params, "centerline", "solid", ("solid", "dashed", "double", "none"))
    crosswalk = flag(params, "crosswalk", False)
    label = text(params, "label", "")
    start_chainage = number(params, "start_chainage", 0.0, lo=-1e6, hi=1e6)

    d = RoadDrawing()
    d.title = "直线 / 城市道路平面图"
    d.code = "RD-ST"

    carriage = lanes * lane_width
    road_half = median / 2.0 + carriage
    outer = road_half + shoulder
    outer2 = outer + sidewalk
    total_width = 2.0 * outer2

    # 车行道 + 路肩 铺装
    d.polygon([(0, -outer), (length, -outer), (length, outer), (0, outer)], "asphalt")

    # 路肩填充 + 外缘线
    if shoulder > 0:
        for s in (1, -1):
            band = [(0, s * road_half), (length, s * road_half), (length, s * outer), (0, s * outer)]
            d.hatch_region(band, spacing=1.0, angle=45.0)
            d.line((0, s * outer), (length, s * outer), "shoulder")

    # 人行道填充 + 外缘线
    if sidewalk > 0:
        for s in (1, -1):
            band = [(0, s * outer), (length, s * outer), (length, s * outer2), (0, s * outer2)]
            d.hatch_region(band, spacing=1.4, angle=135.0)
            d.polyline([(0, s * outer2), (length, s * outer2)], "sidewalk")

    # 中央分隔带
    if median > 0:
        for s in (1, -1):
            d.line((0, s * median / 2.0), (length, s * median / 2.0), "curb")
        d.polygon(
            [(0, -median / 2.0), (length, -median / 2.0), (length, median / 2.0), (0, median / 2.0)],
            "island",
            hatch=True,
            hatch_spacing=1.5,
            hatch_angle=90.0,
        )

    # 车道分界线
    for i in range(1, lanes):
        y = median / 2.0 + i * lane_width
        for s in (1, -1):
            d.line((0, s * y), (length, s * y), "lane")

    # 道路边线
    for s in (1, -1):
        d.line((0, s * road_half), (length, s * road_half), "edge")

    # 中心线
    if centerline == "solid":
        d.line((0, 0), (length, 0), "centerline", dash=())
    elif centerline == "dashed":
        d.line((0, 0), (length, 0), "centerline", dash=(3.0, 1.6))
    elif centerline == "double":
        for s in (1, -1):
            d.line((0, s * 0.18), (length, s * 0.18), "centerline", dash=())

    # 斑马线 + 停止线（位于右端）
    if crosswalk and length >= 15:
        x0, x1 = length - 5.2, length - 1.0
        y = -road_half + 0.4
        while y + 0.45 <= road_half - 0.25:
            mid = y + 0.225
            if not (median > 0 and abs(mid) < median / 2.0):
                d.polygon(
                    [(x0, y), (x1, y), (x1, y + 0.45), (x0, y + 0.45)],
                    "marking",
                    fill="#eef4ff",
                    stroke=False,
                )
            y += 0.9
        sx0, sx1 = x0 - 1.25, x0 - 0.8
        d.polygon(
            [(sx0, -road_half + 0.2), (sx1, -road_half + 0.2), (sx1, -median / 2.0 - 0.15), (sx0, -median / 2.0 - 0.15)],
            "marking",
            fill="#eef4ff",
            stroke=False,
        )

    # 车道导向箭头（右侧通行：下行车道 +x，上行车道 -x）
    if length >= 18:
        xc = length * 0.42
        arrow_len = min(6.5, max(3.2, length * 0.07))
        for s in (1, -1):
            dirx = 1.0 if s < 0 else -1.0
            for i in range(lanes):
                y = s * (median / 2.0 + (i + 0.5) * lane_width)
                tail = (xc - dirx * arrow_len / 2.0, y)
                tip = (xc + dirx * arrow_len / 2.0, y)
                d.arrow(tail, tip, head=min(1.8, arrow_len * 0.32), half=0.62)

    # 桩号刻度
    step = 20.0 if length <= 160 else (25.0 if length <= 300 else 50.0)
    d.station_ticks(
        [(0, 0), (length, 0)],
        step,
        start_chainage=start_chainage,
        tick=0.9,
        label_offset=1.75,
    )

    # 尺寸标注
    dim_off = max(3.0, 0.04 * length)
    d.dim_aligned((0, outer2), (length, outer2), dim_off, f"L = {length:g} m")
    side_off = max(3.0, 0.03 * length, 0.35 * outer2)
    d.dim_aligned((0, -outer2), (0, outer2), side_off, f"B = {total_width:g} m")

    if label:
        d.text(
            (length / 2.0, outer2 + dim_off + max(2.4, 0.04 * length)),
            label,
            size=13.0,
            weight="600",
        )

    parts = [f"车行道 {2 * road_half:g} m"]
    if median > 0:
        parts.append(f"含中分带 {median:g} m")
    if shoulder > 0:
        parts.append(f"路肩 {2 * shoulder:g} m")
    if sidewalk > 0:
        parts.append(f"人行道 {2 * sidewalk:g} m")
    width_note = " + ".join(parts)
    d.notes = [
        f"路幅总宽 {total_width:g} m（{width_note}）",
        f"双向 {lanes * 2} 车道，车道宽 {lane_width:g} m；右侧通行",
        f"单位 m；桩号每 {step:g} m 标注",
    ]

    d.summary = (
        f"直线/城市道路：长 {length:g} m，双向 {lanes}×2 车道（车道宽 {lane_width:g} m），"
        f"路幅总宽 {total_width:g} m"
        + (f"，中央分隔带 {median:g} m" if median > 0 else "")
        + (f"，路肩 {shoulder:g} m" if shoulder > 0 else "")
        + (f"，人行道 {sidewalk:g} m" if sidewalk > 0 else "")
        + ("，末端设斑马线" if crosswalk else "")
        + "。"
    )
    d.meta = {
        "road_type": "straight",
        "length": length,
        "lanes": lanes,
        "lane_width": lane_width,
        "road_half_width": round(road_half, 3),
        "shoulder": shoulder,
        "sidewalk": sidewalk,
        "median": median,
        "centerline": centerline,
        "crosswalk": crosswalk,
        "total_width": round(total_width, 3),
        "ignored_params": unknown_keys(params, ALLOWED),
    }
    return d

"""高速公路 / 快速路平面图模板（含中央分隔带、路缘带、硬路肩与护栏）。"""
from __future__ import annotations

from typing import Any, Mapping

from ..canvas import RoadDrawing
from ..params import flag, integer, number, text, unknown_keys

ALLOWED = (
    "length",
    "lanes",
    "lane_width",
    "median_width",
    "inner_shoulder",
    "shoulder",
    "earth",
    "barrier",
    "label",
    "start_chainage",
)


def build(params: Mapping[str, Any]) -> RoadDrawing:
    length = number(params, "length", 200.0, lo=30.0, hi=5000.0)
    lanes = integer(params, "lanes", 3, lo=1, hi=6)
    lane_width = number(params, "lane_width", 3.75, lo=2.5, hi=5.0)
    median_width = number(params, "median_width", 3.0, lo=0.0, hi=20.0)
    inner_shoulder = number(params, "inner_shoulder", 0.75, lo=0.0, hi=5.0)
    shoulder = number(params, "shoulder", 3.0, lo=0.0, hi=10.0)
    earth = number(params, "earth", 0.75, lo=0.0, hi=8.0)
    barrier = flag(params, "barrier", True)
    label = text(params, "label", "")
    start_chainage = number(params, "start_chainage", 0.0, lo=-1e6, hi=1e6)

    median_half = median_width / 2.0
    lane_inner = median_half + inner_shoulder
    lane_outer = lane_inner + lanes * lane_width
    paved_half = lane_outer + shoulder
    earth_half = paved_half + earth
    total_width = 2.0 * earth_half

    d = RoadDrawing()
    d.title = "高速公路 / 快速路平面图"
    d.code = "RD-HW"

    # 车行道（含中央分隔带、路缘带、车道、硬路肩）铺装
    d.polygon([(0, -paved_half), (length, -paved_half), (length, paved_half), (0, paved_half)], "asphalt")

    # 土路肩填充 + 外缘线
    if earth > 0:
        for s in (1, -1):
            band = [(0, s * paved_half), (length, s * paved_half), (length, s * earth_half), (0, s * earth_half)]
            d.hatch_region(band, spacing=1.0, angle=135.0)
            d.line((0, s * earth_half), (length, s * earth_half), "shoulder")

    # 硬路肩填充 + 外边界线
    if shoulder > 0:
        for s in (1, -1):
            band = [(0, s * lane_outer), (length, s * lane_outer), (length, s * paved_half), (0, s * paved_half)]
            d.hatch_region(band, spacing=2.4, angle=45.0, opacity=0.75)
            d.line((0, s * paved_half), (length, s * paved_half), "shoulder")

    # 左侧路缘带填充
    if inner_shoulder > 0 and median_width > 0:
        for s in (1, -1):
            band = [(0, s * median_half), (length, s * median_half), (length, s * lane_inner), (0, s * lane_inner)]
            d.hatch_region(band, spacing=0.9, angle=45.0, opacity=0.7)

    # 中央分隔带
    if median_width > 0:
        for s in (1, -1):
            d.line((0, s * median_half), (length, s * median_half), "curb")
        d.polygon(
            [(0, -median_half), (length, -median_half), (length, median_half), (0, median_half)],
            "island",
            hatch=True,
            hatch_spacing=1.2,
            hatch_angle=90.0,
        )

    # 车道分界线（黄线）
    for i in range(1, lanes):
        y = lane_inner + i * lane_width
        for s in (1, -1):
            d.line((0, s * y), (length, s * y), "lane")

    # 车行道内外边线
    for s in (1, -1):
        d.line((0, s * lane_inner), (length, s * lane_inner), "edge")
        d.line((0, s * lane_outer), (length, s * lane_outer), "edge")

    # 中央防撞护栏
    if barrier:
        d.line((0, 0), (length, 0), "barrier")
        x = 4.0
        while x < length:
            d.line((x, -0.38), (x, 0.38), "barrier")
            x += 8.0
        # 外侧护栏
        for s in (1, -1):
            d.line((0, s * earth_half), (length, s * earth_half), "barrier")
            px = 4.0
            while px < length:
                d.line((px, s * earth_half), (px, s * (earth_half + 0.3)), "barrier")
                px += 8.0

    # 车道导向箭头
    if length >= 40:
        n_arrows = max(1, int(length // 60))
        for j in range(n_arrows):
            xc = length * (j + 0.5) / n_arrows
            for s in (1, -1):
                dirx = 1.0 if s < 0 else -1.0
                for i in range(lanes):
                    y = s * (lane_inner + (i + 0.5) * lane_width)
                    d.arrow((xc - dirx * 3.5, y), (xc + dirx * 3.5, y), head=1.8, half=0.65)

    # 桩号刻度（右幅外侧）
    step = 25.0 if length <= 200 else (50.0 if length <= 600 else 100.0)
    d.station_ticks(
        [(0, -earth_half), (length, -earth_half)],
        step,
        start_chainage=start_chainage,
        tick=0.9,
        label_offset=2.1,
    )

    # 尺寸标注
    dim_off = max(4.0, 0.03 * length)
    d.dim_aligned((0, earth_half), (length, earth_half), dim_off, f"L = {length:g} m")
    side_off = max(4.5, 0.03 * length, 0.4 * earth_half)
    d.dim_aligned((0, -earth_half), (0, earth_half), side_off, f"路基 {total_width:g} m")

    if label:
        d.text(
            (length / 2.0, earth_half + dim_off + max(2.6, 0.03 * length)),
            label,
            size=13.0,
            weight="600",
        )

    d.notes = [
        f"横断面（单侧，自中心线向外）：中分带 {median_half:g} + 路缘带 {inner_shoulder:g} + "
        f"车道 {lanes}×{lane_width:g} + 硬路肩 {shoulder:g} + 土路肩 {earth:g}",
        f"路基总宽 {total_width:g} m，双向 {lanes * 2} 车道",
        "全封闭全立交；含中央防撞护栏、路缘带、硬路肩、车道标线与导向箭头",
        f"单位 m；桩号沿右幅外侧每 {step:g} m 标注",
    ]
    d.summary = (
        f"高速公路/快速路：长 {length:g} m，双向 {lanes}×2 车道（车道宽 {lane_width:g} m），"
        f"中央分隔带 {median_width:g} m，路缘带 {inner_shoulder:g} m，硬路肩 {shoulder:g} m，"
        f"土路肩 {earth:g} m，路基总宽 {total_width:g} m"
        + ("，设中央防撞护栏及外侧护栏。" if barrier else "。")
    )
    d.meta = {
        "road_type": "highway",
        "length": length,
        "lanes": lanes,
        "lane_width": lane_width,
        "median_width": median_width,
        "inner_shoulder": inner_shoulder,
        "shoulder": shoulder,
        "earth": earth,
        "barrier": barrier,
        "total_width": round(total_width, 3),
        "ignored_params": unknown_keys(params, ALLOWED),
    }
    return d

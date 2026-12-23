"""环岛（环形交叉口）平面图模板。"""
from __future__ import annotations

from math import cos, floor, radians, sin, sqrt
from typing import Any, Mapping

from ..canvas import DIM_TEXT_COLOR, RoadDrawing
from ..geometry import polar
from ..params import choice, flag, integer, number, text, unknown_keys

ALLOWED = (
    "island_radius",
    "ring_width",
    "lanes",
    "leg_count",
    "leg_length",
    "approach_half_width",
    "lane_width",
    "sidewalk",
    "crosswalks",
    "label",
)


def build(params: Mapping[str, Any]) -> RoadDrawing:
    island_radius = number(params, "island_radius", 12.0, lo=4.0, hi=200.0)
    ring_width = number(params, "ring_width", 12.0, lo=4.0, hi=60.0)
    lanes = integer(params, "lanes", 2, lo=1, hi=5)
    leg_count = choice(params, "leg_count", "4", ("3", "4"))
    leg_count_i = int(leg_count)
    leg_length = number(params, "leg_length", 36.0, lo=14.0, hi=500.0)
    approach_half = number(params, "approach_half_width", 7.0, lo=3.0, hi=15.0)
    lane_width = number(params, "lane_width", 3.5, lo=2.4, hi=5.0)
    sidewalk = number(params, "sidewalk", 2.5, lo=0.0, hi=15.0)
    crosswalks = flag(params, "crosswalks", True)
    label = text(params, "label", "")

    ri = island_radius
    rw = ring_width
    ro = ri + rw
    w = approach_half
    if w >= ro - 1.5:
        raise ValueError(
            f"approach_half_width={w:g} 过大：需小于环岛外缘半径 Ro={ro:g} m 减 1.5 m"
        )

    lanes_per_dir = max(1, int(floor(w / lane_width + 1e-6)))
    lane_w_dir = w / lanes_per_dir
    leg_angles = [90.0 + i * 360.0 / leg_count_i for i in range(leg_count_i)]

    d = RoadDrawing()
    d.title = "环岛（环形交叉口）平面图"
    d.code = "RD-RB"

    # 环形车行道铺装
    d.circle((0.0, 0.0), ro, "asphalt")

    # 中心岛（绿化）
    d.circle((0.0, 0.0), ri, "island", hatch=True, hatch_spacing=1.5, hatch_angle=45.0)

    # 环道车道分界线
    for k in range(1, lanes):
        d.circle((0.0, 0.0), ri + k * rw / lanes, "lane")

    # 外缘边线
    d.circle((0.0, 0.0), ro, "edge")

    # 接入道路
    for ang_deg in leg_angles:
        ang = radians(ang_deg)
        u = (cos(ang), sin(ang))
        n = (-sin(ang), cos(ang))

        def P(s: float, t: float, _u: tuple[float, float] = u, _n: tuple[float, float] = n) -> tuple[float, float]:
            return (_u[0] * s + _n[0] * t, _u[1] * s + _n[1] * t)

        s_in = sqrt(max(ro * ro - w * w, 0.0))
        s_end = ro + leg_length

        # 车行道铺装（覆盖环形外缘线，形成开口）
        d.polygon([P(s_in, w), P(s_end, w), P(s_end, -w), P(s_in, -w)], "asphalt")
        d.polyline([P(s_in, w), P(s_end, w)], "edge")
        d.polyline([P(s_in, -w), P(s_end, -w)], "edge")
        d.polyline([P(s_end, w), P(s_end, -w)], "edge")

        # 人行道带 + 外缘
        if sidewalk > 0:
            sw = w + sidewalk
            s_sw = sqrt(max(ro * ro - sw * sw, 0.0)) if sw < ro else s_in
            for sign in (1.0, -1.0):
                band = [P(s_in, sign * w), P(s_end, sign * w), P(s_end, sign * sw), P(s_in, sign * sw)]
                d.hatch_region(band, spacing=1.4, angle=45.0 if sign > 0 else 135.0)
                d.polyline([P(s_sw, sign * sw), P(s_end, sign * sw)], "sidewalk")
            d.polyline([P(s_end, w + sidewalk), P(s_end, -(w + sidewalk))], "sidewalk")

        # 渠化岛（进口道鼻端）
        mouth_end = ro + min(6.0, max(1.5, leg_length * 0.3))
        if mouth_end > ro + 2.0:
            sw0, sw1 = ro + 0.35, mouth_end
            hwid = min(0.9, w * 0.16)
            island_local = [
                (sw0, 0.0),
                (sw0 + 1.1, hwid),
                (sw1 - 0.8, hwid),
                (sw1, 0.0),
                (sw1 - 0.8, -hwid),
                (sw0 + 1.1, -hwid),
            ]
            d.polygon(
                [P(s, t) for s, t in island_local],
                "island",
                hatch=True,
                hatch_spacing=0.55,
                hatch_angle=45.0,
            )

        cl_start = mouth_end + 0.8
        d.polyline([P(cl_start, 0.0), P(s_end, 0.0)], "centerline", dash=(3.0, 1.5))

        cw0 = mouth_end + 1.0
        cw1 = cw0 + 3.4
        stop_s0 = cw1 + 0.8
        stop_s1 = stop_s0 + 0.45
        has_crosswalk = crosswalks and (cw1 + 1.6 <= s_end)

        if has_crosswalk:
            t = -w + 0.45
            while t + 0.45 <= w - 0.2:
                d.polygon(
                    [P(cw0, t), P(cw1, t), P(cw1, t + 0.45), P(cw0, t + 0.45)],
                    "marking",
                    fill="#eef4ff",
                    stroke=False,
                )
                t += 0.9
            if stop_s1 <= s_end - 0.3:
                d.polygon(
                    [P(stop_s0, 0.25), P(stop_s1, 0.25), P(stop_s1, w - 0.25), P(stop_s0, w - 0.25)],
                    "marking",
                    fill="#eef4ff",
                    stroke=False,
                )

        line_start = stop_s1 + 0.6 if has_crosswalk else ro + 2.0
        if line_start < s_end - 1.0:
            for k in range(1, lanes_per_dir):
                off = k * lane_w_dir
                for sign in (1.0, -1.0):
                    d.polyline([P(line_start, sign * off), P(s_end, sign * off)], "lane")

        # 导向箭头
        arrow_len = min(4.8, max(2.6, (s_end - line_start) * 0.3))
        if s_end - line_start >= arrow_len + 3.0:
            s_mid = min(line_start + 2.2 + arrow_len / 2.0, s_end - arrow_len / 2.0 - 0.9)
            for k in range(lanes_per_dir):
                for sign, approaching in ((1.0, True), (-1.0, False)):
                    tc = sign * (k + 0.5) * lane_w_dir
                    s_tail = s_mid + arrow_len / 2.0
                    s_tip = s_mid - arrow_len / 2.0
                    if approaching:
                        d.arrow(P(s_tail, tc), P(s_tip, tc), head=min(1.7, arrow_len * 0.32), half=0.62)
                    else:
                        d.arrow(P(s_tip, tc), P(s_tail, tc), head=min(1.7, arrow_len * 0.32), half=0.62)

    # 环行导向箭头（右侧通行 → 逆时针）
    r_arrow = ri + rw * (1.0 - 0.5 / lanes)
    angs = sorted(a % 360.0 for a in leg_angles)
    for i in range(leg_count_i):
        a0 = angs[i]
        a1 = angs[(i + 1) % leg_count_i] + (360.0 if i == leg_count_i - 1 else 0.0)
        gap = a1 - a0
        span = max(16.0, min(gap * 0.42, 46.0))
        start = a0 + gap / 2.0 - span / 2.0
        d.arc_arrow(
            (0.0, 0.0),
            r_arrow,
            start,
            start + span,
            layer="marking",
            head=min(2.1, r_arrow * 0.11),
            half=min(0.85, r_arrow * 0.045),
        )

    # 中心岛文字
    d.text((0.0, max(1.4, ri * 0.16)), "中心岛", size=12.0, weight="600")
    d.text((0.0, -max(1.4, ri * 0.16)), f"Ri = {ri:g} m", size=10.5, color=DIM_TEXT_COLOR)

    # 半径引线标注
    for angle_lbl, radius_lbl in ((135.0, ro), (225.0, ri)):
        tip = polar((0.0, 0.0), radius_lbl, angle_lbl)
        d.arrow((0.0, 0.0), tip, layer="dimension", head=min(1.6, radius_lbl * 0.1), half=min(0.55, radius_lbl * 0.035))
        tp = polar((0.0, 0.0), radius_lbl * 0.62, angle_lbl)
        d.text(tp, f"{'Ro' if radius_lbl == ro else 'Ri'} = {radius_lbl:g} m", size=10.5, color=DIM_TEXT_COLOR, dy=-10.0)

    if label:
        outer_max = ro + leg_length + sidewalk
        d.text((0.0, outer_max + max(2.6, 0.03 * outer_max)), label, size=13.0, weight="600")

    d.notes = [
        f"中心岛半径 Ri = {ri:g} m，外缘半径 Ro = {ro:g} m，环道宽 {rw:g} m（{lanes} 车道）",
        f"接入道路 {leg_count_i} 条，双向 {lanes_per_dir * 2} 车道（车道宽 {lane_w_dir:.2f} m），人行道 {sidewalk:g} m",
        "逆时针环行（右侧通行），含渠化岛、斑马线、停止线、导向箭头",
        "单位 m；尺寸以标注为准",
    ]
    d.summary = (
        f"环岛（环形交叉口）：中心岛半径 {ri:g} m，外缘半径 {ro:g} m，环道宽 {rw:g} m（{lanes} 车道），"
        f"接入道路 {leg_count_i} 条、长 {leg_length:g} m，进口道双向 {lanes_per_dir * 2} 车道，"
        f"人行道 {sidewalk:g} m，逆时针环行。"
    )
    d.meta = {
        "road_type": "roundabout",
        "island_radius": ri,
        "ring_width": rw,
        "outer_radius": round(ro, 3),
        "lanes": lanes,
        "leg_count": leg_count_i,
        "leg_length": leg_length,
        "approach_half_width": w,
        "approach_lanes_per_dir": lanes_per_dir,
        "lane_width": round(lane_w_dir, 3),
        "sidewalk": sidewalk,
        "crosswalks": crosswalks,
        "ignored_params": unknown_keys(params, ALLOWED),
    }
    return d

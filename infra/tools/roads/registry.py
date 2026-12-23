"""Registry of road drawing templates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .canvas import RoadDrawing
from .templates import curve, highway, intersection, roundabout, straight


@dataclass(frozen=True)
class RoadType:
    name: str
    label: str
    description: str
    builder: Callable[[Mapping[str, Any]], RoadDrawing]


_TYPES: dict[str, RoadType] = {
    t.name: t
    for t in (
        RoadType(
            "straight",
            "直线 / 城市道路",
            "直线路段、城市道路：双向多车道、车道分界线、路肩、人行道、可选中央分隔带与斑马线",
            straight.build,
        ),
        RoadType(
            "curve",
            "圆曲线 / 弯道",
            "左转圆曲线（弯道）：含切线引入引出段、曲线要素（R / α / T / L）、车道与路肩、人行道",
            curve.build,
        ),
        RoadType(
            "intersection",
            "十字 / T 型交叉口",
            "平面交叉口（十字或丁字）：缘石转弯半径、车道分界线、斑马线、停止线、导向箭头",
            intersection.build,
        ),
        RoadType(
            "roundabout",
            "环岛（环形交叉口）",
            "环形交叉口：中心岛、环道与环行箭头、进口道、渠化岛、斑马线、停止线",
            roundabout.build,
        ),
        RoadType(
            "highway",
            "高速公路 / 快速路",
            "全封闭道路：中央分隔带、左侧路缘带、多车道、硬路肩、土路肩、防撞护栏、导向箭头",
            highway.build,
        ),
    )
}


def list_types() -> list[dict[str, str]]:
    return [
        {"name": t.name, "label": t.label, "description": t.description}
        for t in _TYPES.values()
    ]


def get(road_type: str) -> RoadType:
    key = str(road_type or "").strip().lower()
    if key not in _TYPES:
        raise ValueError(f"未知道路类型 {road_type!r}，可选：{', '.join(_TYPES)}")
    return _TYPES[key]


def build(road_type: str, params: Mapping[str, Any] | None = None) -> RoadDrawing:
    rt = get(road_type)
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        raise ValueError("params 必须是 JSON 对象（字典），例如 {\"length\": 120}")
    return rt.builder(params)

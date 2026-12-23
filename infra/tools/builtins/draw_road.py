"""道路 CAD 平面图工具：调用 infra.tools.roads 引擎，内存生成 SVG。"""

from __future__ import annotations

from typing import Any, Mapping

from infra.tools.roads import build, list_types

ROAD_TYPES = ("straight", "curve", "intersection", "roundabout", "highway")


def list_road_types() -> list[dict[str, str]]:
    """列出支持的道路类型。"""
    return list_types()


def draw_road(
    road_type: str,
    params: Mapping[str, Any] | None = None,
    caption: str | None = None,
) -> dict[str, Any]:
    """绘制 CAD 风格道路平面图，返回 {road_type, svg, summary, meta}。

    适用于直线道路、弯道、十字/T 型交叉口、环岛、高速公路。
    回复用户时不要粘贴 SVG 源码，只做简短中文总结。
    """
    key = str(road_type or "").strip().lower()
    if key not in ROAD_TYPES:
        raise ValueError(f"road_type 仅支持：{' / '.join(ROAD_TYPES)}")

    raw = params if isinstance(params, Mapping) else {}
    merged: dict[str, Any] = dict(raw)
    if caption and not merged.get("label"):
        merged["label"] = str(caption).strip()

    drawing = build(key, merged)
    meta = dict(drawing.meta) if isinstance(drawing.meta, dict) else {}
    return {
        "road_type": meta.get("road_type", key),
        "svg": drawing.to_svg(),
        "summary": drawing.summary,
        "meta": meta,
    }

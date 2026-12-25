"""道路 CAD 引擎与 draw_road / workspace_info 工具注册。"""

from __future__ import annotations

import io
import json
import math
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout

import pytest

from infra.tools.roads import build, list_types
from infra.tools.roads.cli import main as cli_main
from infra.tools.builtins.draw_road import ROAD_TYPES, draw_road, list_road_types
from infra.tools.builtins.workspace_info import workspace_info
from infra.tools.adapters.tool_port_adapter import ToolPortAdapter


def _approx(actual: float, expected: float, rel: float = 1e-6) -> None:
    assert abs(actual - expected) <= rel * max(1.0, abs(expected)), f"{actual} != {expected}"


def test_all_types_render_valid_svg() -> None:
    for road_type in ROAD_TYPES:
        drawing = build(road_type, {})
        svg = drawing.to_svg()
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg"), road_type
        assert root.attrib["viewBox"] == "0 0 960 660"
        assert drawing.summary
        assert drawing.meta["road_type"] == road_type
        assert "<script" not in svg


def test_list_types_contains_five() -> None:
    assert [t["name"] for t in list_types()] == list(ROAD_TYPES)
    assert [t["name"] for t in list_road_types()] == list(ROAD_TYPES)


def test_draw_road_tool_wrapper() -> None:
    out = draw_road("straight", {"length": 100, "lanes": 2}, caption="测试路段")
    assert out["road_type"] == "straight"
    assert out["svg"].startswith("<svg")
    assert out["summary"]
    assert out["meta"]["length"] == 100
    # caption 注入为 params.label，图面文本层可见
    assert "测试路段" in out["svg"] or "测试路段" in out["summary"]


def test_draw_road_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="road_type"):
        draw_road("spiral", {})


def test_straight_defaults_and_widths() -> None:
    drawing = build(
        "straight",
        {"length": 100, "lanes": 2, "lane_width": 3.5, "shoulder": 0.75, "sidewalk": 2.0},
    )
    meta = drawing.meta
    assert meta["length"] == 100
    _approx(meta["total_width"], 2 * (2 * 3.5 + 0.75 + 2.0), rel=1e-9)


def test_curve_elements() -> None:
    drawing = build("curve", {"radius": 60, "angle": 60})
    meta = drawing.meta
    _approx(meta["arc_length"], 60 * math.pi / 3, rel=1e-4)
    _approx(meta["tangent_length"], 60 * math.tan(math.radians(30)), rel=1e-4)


def test_cli_draw_prints_json() -> None:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = cli_main(["draw", "--type", "straight", "--params", '{"length": 80}'])
    assert code == 0
    payload = json.loads(buf.getvalue())
    assert payload["ok"] is True
    assert payload["svg"].startswith("<svg")


def test_workspace_info_lists_road_skills() -> None:
    text = workspace_info("full")
    assert "project_root:" in text
    assert "skills_dir:" in text
    assert "road-straight" in text


def test_extract_draw_road_drawing() -> None:
    from orchestration.chat.chat_langgraph import _extract_draw_road_drawing

    svg = build("straight", {"length": 60}).to_svg()
    payload = json.dumps(
        {"ok": True, "road_type": "straight", "svg": svg, "summary": "直线"},
        ensure_ascii=False,
    )
    got = _extract_draw_road_drawing(payload)
    assert got is not None
    assert got["svg"] == svg
    assert got["summary"] == "直线"
    assert _extract_draw_road_drawing("plain") is None
    assert _extract_draw_road_drawing('{"ok": false, "error": "x"}') is None


def test_format_road_drawing_html() -> None:
    from interfaces.web.app import _format_road_drawing_html, _sanitize_road_svg

    svg = '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script><circle/></svg>'
    clean = _sanitize_road_svg(svg)
    assert "<script" not in clean.lower()
    html = _format_road_drawing_html(
        {"svg": svg, "summary": "测试图", "road_type": "straight"}
    )
    assert "🛣️" in html and "data:image/svg+xml;base64," in html
    assert "<script" not in html.lower()
    encoded = html.split("base64,", 1)[1].split('"', 1)[0]
    import base64

    decoded = base64.b64decode(encoded).decode("utf-8")
    assert "<svg" in decoded and "<script" not in decoded.lower()


def test_chat_stream_forwards_drawing_event() -> None:
    from interfaces.web.app import _chat_stream_drawing_json, _format_road_drawing_html

    svg = '<svg xmlns="http://www.w3.org/2000/svg"><circle/></svg>'
    payload = _chat_stream_drawing_json(
        {"type": "drawing", "svg": svg, "summary": "直线段", "road_type": "straight"}
    )
    assert payload.startswith('{"type": "drawing"')
    data = json.loads(payload)
    assert data["svg"] == svg
    html = _format_road_drawing_html(data)
    assert "data:image/svg+xml;base64," in html and "直线段" in html


@pytest.mark.asyncio
async def test_tool_port_registers_draw_road() -> None:
    from contracts.domain.context import RequestContext

    port = ToolPortAdapter(config_path="config/tools.yml", enable_audit=False)
    names = set(port.list_tools())
    assert "draw_road" in names
    assert "list_road_types" in names
    assert "workspace_info" in names

    ctx = RequestContext(
        tenant_id="t",
        user_id="u",
        session_id="s",
        trace_id="tr",
        channel="test",
    )
    result = await port.invoke(
        "draw_road",
        {"road_type": "highway", "params": {}},
        ctx,
    )
    assert result["road_type"] == "highway"
    assert "<svg" in result["svg"]

    info = await port.invoke("workspace_info", {"detail": "brief"}, ctx)
    assert "workspace_info" in info

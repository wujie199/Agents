# -*- coding: utf-8 -*-
"""LangGraph Agent 记忆工具（Path B）：L1/L2/L3/L4 全量。"""

from __future__ import annotations

import json
from typing import Any, List, Optional

from langchain_core.tools import StructuredTool

from contracts.composition.run_context import RunContext
from contracts.ports.memory import MemoryDelta

from orchestration.chat.chat_config import ChatAgentConfig
from agents.context_builder import validate_l1_key
from memory.application.memory_graph_state import (
    append_pending_memory_delta,
    record_l1_write,
    record_memory_tool_result,
)
from memory.application.memory_metrics import record_session_search


def _default_hermes_mode(ctx: RunContext) -> str:
    extra = getattr(ctx, "extra", None)
    if isinstance(extra, dict):
        raw = extra.get("session_search_default_hermes_mode")
        if raw:
            return str(raw).lower()
    return "discovery"


def build_memory_tools(
    ctx: RunContext, chat_cfg: ChatAgentConfig
) -> List[StructuredTool]:
    tools: List[StructuredTool] = []

    # 简单任务仍在 prepare 预取；复杂任务由 ReAct 自己调用检索工具
    bind_web_tool = True
    if bind_web_tool:

        async def web_search(query: str, max_results: int = 5) -> str:
            """用 DuckDuckGo 搜索公开网页，获取最新或库外信息。"""
            from infra.tools.builtins.web_search import (
                format_web_search_for_llm,
                web_search as _web_search,
            )

            payload = await _web_search(query=query, max_results=max_results)
            return format_web_search_for_llm(payload)

        tools.append(
            StructuredTool.from_function(
                coroutine=web_search,
                name="web_search",
                description=(
                    "用 DuckDuckGo/Yandex 搜索公开互联网。"
                    "复杂任务在知识库不够时调用；简单问答若上下文已有预取结果则不必再调。"
                    "不用于检索本会话历史（用 session_search）。"
                ),
            )
        )

    async def rag_search(query: str) -> str:
        """检索知识库，返回与问题相关的片段。"""
        from agents.prompts.prompt_builder import format_evidence_bundle
        from orchestration.chat.chat_nodes import retrieve_rag_bundle

        bundle = await retrieve_rag_bundle(ctx, query)
        text = format_evidence_bundle(bundle, max_chars=4000, max_items=5)
        if not text.strip():
            return "知识库未找到与问题相关的可靠片段。"
        return text

    tools.append(
        StructuredTool.from_function(
            coroutine=rag_search,
            name="rag_search",
            description=(
                "检索内部知识库，返回相关文档片段。"
                "复杂任务需要资料、规范或产品事实时先调用。"
                "不要用它搜索聊天记录或公开网页。"
            ),
        )
    )

    if True:

        async def draw_road(
            road_type: str,
            params: Any = "{}",
            caption: str = "",
        ) -> str:
            """绘制 CAD 道路平面图，返回 JSON（含 svg/summary）。"""
            from infra.tools.builtins.draw_road import draw_road as _draw_road

            raw: dict[str, Any]
            if isinstance(params, dict):
                raw = params
            elif isinstance(params, str):
                try:
                    parsed = json.loads(params or "{}")
                    raw = parsed if isinstance(parsed, dict) else {}
                except json.JSONDecodeError:
                    return json.dumps(
                        {"ok": False, "error": "params 必须是 JSON 对象或对象字符串"},
                        ensure_ascii=False,
                    )
            else:
                raw = {}
            try:
                out = _draw_road(
                    road_type,
                    raw,
                    caption=caption or None,
                )
                out["ok"] = True
                return json.dumps(out, ensure_ascii=False)
            except Exception as exc:  # noqa: BLE001 — 工具错误回传给模型
                return json.dumps(
                    {"ok": False, "error": str(exc), "road_type": road_type},
                    ensure_ascii=False,
                )

        async def list_road_types() -> str:
            """列出 draw_road 支持的道路类型。"""
            from infra.tools.builtins.draw_road import list_road_types as _list

            return json.dumps(_list(), ensure_ascii=False)

        async def workspace_info(detail: str = "brief") -> str:
            """返回项目根目录、工作区与已发布 skills 摘要。"""
            from infra.tools.builtins.workspace_info import (
                workspace_info as _info,
            )

            return _info(detail=detail)

        tools.extend(
            [
                StructuredTool.from_function(
                    coroutine=draw_road,
                    name="draw_road",
                    description=(
                        "绘制 CAD 风格道路平面图并返回 JSON（road_type/svg/summary/meta）。"
                        "road_type: straight|curve|intersection|roundabout|highway；"
                        "params 为 JSON 对象字符串（单位：米），如 "
                        '\'{"length":120,"lanes":2}\'；'
                        "caption 可选图面标题。"
                        "界面会展示 SVG，回复用户时不要粘贴源码，只做中文总结。"
                    ),
                ),
                StructuredTool.from_function(
                    coroutine=list_road_types,
                    name="list_road_types",
                    description="列出 draw_road 支持的道路类型与中文说明。",
                ),
                StructuredTool.from_function(
                    coroutine=workspace_info,
                    name="workspace_info",
                    description=(
                        "返回项目根、workspace、skills 列表。"
                        "用户问「项目在哪 / 有哪些技能」时先调用。"
                        "detail=brief|full。"
                    ),
                ),
            ]
        )


    async def session_search(
        query: str,
        limit: int = 5,
        scope: str = "session",
        mode: str = "discovery",
        sort: str = "newest",
        around_message_id: str = "",
        session_link: str = "",
    ) -> str:
        """搜索会话历史。mode=discovery|scroll|read|browse；scope 仅 legacy 摘要路径使用。"""
        memory = ctx.require_memory()
        use_scope = "user" if str(scope).lower() == "user" else "session"
        use_mode = (mode or _default_hermes_mode(ctx)).strip().lower()
        if use_mode in ("discovery", "scroll", "read", "browse"):
            text = await memory.session_search(
                query,
                ctx.request,
                limit=max(1, min(int(limit), 20)),
                scope=use_scope,  # type: ignore[arg-type]
                mode=use_mode,
                sort=sort,
                around_message_id=around_message_id,
                session_link=session_link,
            )
        else:
            text = await memory.session_search(
                query,
                ctx.request,
                limit=max(1, min(int(limit), 20)),
                scope=use_scope,  # type: ignore[arg-type]
            )
        record_session_search(ctx, hit=bool(text and text.strip()))
        return text or "（未找到相关历史）"

    async def remember_user_fact(key: str, value: str) -> str:
        """将用户事实或偏好写入长期记忆 USER profile。key 如：称呼、语言、输出格式。"""
        safe_key = validate_l1_key(key, chat_cfg.l1_extract_allowed_keys)
        val = (value or "").strip()
        if not val:
            return "错误：value 不能为空"
        memory = ctx.require_memory()
        if chat_cfg.remember_require_hitl:
            delta = MemoryDelta(key=safe_key, value=val, source="user")
            await memory.update_prompt_memory(
                ctx.request,
                delta,
                require_hitl=True,
            )
            append_pending_memory_delta(ctx, delta, require_hitl=True)
            return (
                f"已加入待确认记忆：{safe_key}={val}。"
                "输入 /pending 查看，/confirm 立即写入 L1；"
                "或会话结束时自动 finalize。"
            )
        invoke = getattr(memory, "invoke_memory_tool", None)
        if invoke is not None:
            result = invoke(
                ctx.request,
                action="add",
                target="user",
                content=f"{safe_key}: {val}",
            )
            if not result.get("success"):
                return json.dumps(result, ensure_ascii=False)
            record_l1_write(
                ctx,
                key=safe_key,
                value=val,
                source="user",
                require_hitl=False,
            )
            return f"已记住：{safe_key}={val}"
        delta = MemoryDelta(key=safe_key, value=val, source="user")
        await memory.update_prompt_memory(
            ctx.request,
            delta,
            require_hitl=False,
        )
        record_l1_write(
            ctx, key=safe_key, value=val, source="user", require_hitl=False
        )

    async def memory(
        action: str,
        target: str = "memory",
        content: Optional[str] = None,
        old_text: Optional[str] = None,
        operations: Optional[str] = None,
    ) -> str:
        """Hermes L1 记忆：add/replace/remove 或 operations JSON 批量写入。"""
        memory = ctx.require_memory()
        invoke = getattr(memory, "invoke_memory_tool", None)
        if invoke is None:
            return json.dumps(
                {"success": False, "error": "L1 memory tool not available."},
                ensure_ascii=False,
            )
        ops: Optional[list] = None
        if operations:
            try:
                parsed = json.loads(operations)
                if isinstance(parsed, list):
                    ops = parsed
            except json.JSONDecodeError:
                return json.dumps(
                    {"success": False, "error": "operations must be JSON array."},
                    ensure_ascii=False,
                )
        result = invoke(
            ctx.request,
            action=action,
            target=target,
            content=content,
            old_text=old_text,
            operations=ops,
        )
        if isinstance(result, dict):
            record_memory_tool_result(
                ctx,
                result,
                action=action,
                target=target,
                content=content,
            )
        return json.dumps(result, ensure_ascii=False)

    tools.extend(
        [
            StructuredTool.from_function(
                coroutine=session_search,
                name="session_search",
                description=(
                    "搜索历史对话片段。mode=discovery|scroll|read|browse（零 LLM，返回 DB 原文）。"
                    "discovery 跨会话 FTS 检索；scroll 需 around_message_id；"
                    "read 需 @session:<id> 链接；browse 列出近期会话摘要。"
                ),
            ),
            StructuredTool.from_function(
                coroutine=remember_user_fact,
                name="remember_user_fact",
                description=(
                    "记住用户的长期偏好或事实到 USER 记忆。"
                    "当用户说「记住」「以后都」「叫我…」时使用。"
                ),
            ),
            StructuredTool.from_function(
                coroutine=memory,
                name="memory",
                description=(
                    "Hermes L1 持久记忆：action=add|replace|remove，target=memory|user。"
                    "replace/remove 用 old_text 子串定位；operations 传 JSON 数组可批量原子写入。"
                    "会话内 system prompt 为冻结快照，工具返回反映实时磁盘状态。"
                ),
            ),
        ]
    )

    if True:

        async def skill_search(query: str, limit: int = 3) -> str:
            """搜索可复用技能（L3），返回 skill_id 与摘要。"""
            memory = ctx.require_memory()
            hits = await memory.skill_search(
                query,
                ctx.request,
                limit=max(1, min(int(limit), 10)),
            )
            rows = [
                {
                    "skill_id": h.skill_id,
                    "title": h.title,
                    "summary": h.summary,
                    "success_rate": h.success_rate,
                    "status": h.status,
                }
                for h in hits
            ]
            return json.dumps(rows, ensure_ascii=False)

        async def run_skill(skill_id: str, inputs: str = "{}") -> str:
            """执行已发布技能。inputs 为 JSON 对象字符串。"""
            memory = ctx.require_memory()
            try:
                payload = json.loads(inputs or "{}")
                if not isinstance(payload, dict):
                    payload = {}
            except json.JSONDecodeError:
                return "错误：inputs 必须是 JSON 对象"
            result = await memory.run_skill(
                skill_id, payload, ctx.request, ctx
            )
            return json.dumps(
                {
                    "skill_id": result.skill_id,
                    "success": result.success,
                    "steps_executed": result.steps_executed,
                    "outputs": getattr(result, "outputs", None),
                    "error": result.error,
                },
                ensure_ascii=False,
            )

        tools.extend(
            [
                StructuredTool.from_function(
                    coroutine=skill_search,
                    name="skill_search",
                    description=(
                        "搜索 L3 技能库。多步任务、报告生成、JSON 读写等场景先搜索再 run_skill。"
                    ),
                ),
                StructuredTool.from_function(
                    coroutine=run_skill,
                    name="run_skill",
                    description="执行指定 skill_id 的技能，inputs 传 JSON 参数字符串。",
                ),
            ]
        )

    if True:

        async def resolve_entity(mention: str) -> str:
            """解析实体别名（L4），如人名→canonical_id。"""
            memory = ctx.require_memory()
            resolver = getattr(memory, "resolve_entity", None)
            if resolver is None:
                return "（L4 未配置）"
            entity = await resolver(mention, ctx.request)
            if entity is None:
                return f"未解析到实体：{mention}"
            return json.dumps(
                {
                    "mention": entity.mention,
                    "canonical_id": entity.canonical_id,
                    "display_name": entity.display_name,
                },
                ensure_ascii=False,
            )

        async def fetch_profile_facts() -> str:
            """读取当前用户 L4 外部画像 facts（不触发 L1 合并）。"""
            memory = ctx.require_memory()
            fetcher = getattr(memory, "fetch_profile_facts", None)
            if fetcher is None:
                return "[]"
            facts = await fetcher(ctx.request.tenant_id, ctx.request.user_id)
            rows = [
                {"key": f.key, "value": f.value, "source": getattr(f, "source", "")}
                for f in facts
            ]
            return json.dumps(rows, ensure_ascii=False)

        tools.extend(
            [
                StructuredTool.from_function(
                    coroutine=resolve_entity,
                    name="resolve_entity",
                    description="解析用户提到的实体别名（CRM/LDAP 画像）。",
                ),
                StructuredTool.from_function(
                    coroutine=fetch_profile_facts,
                    name="fetch_profile_facts",
                    description="读取当前用户外部画像结构化 facts。",
                ),
            ]
        )

    return tools

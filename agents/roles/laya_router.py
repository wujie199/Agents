# -*- coding: utf-8 -*-
"""本地 Laya 决策模型：语义召回之后、大模型之前的意图判断。"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import sys
import threading
from pathlib import Path
from typing import Any

from orchestration.chat.chat_config import ChatAgentConfig

logger = logging.getLogger(__name__)

_INTENT_QUESTIONS = {
    "intent": {
        "type": "choice",
        "instructions": "判断用户这句话的意图",
        "criteria": {
            "knowledge": "查产品、文档、故障或使用方法",
            "recall": "回忆刚才或上次对话内容",
            "skill": "画路、调用工具或执行技能流程",
            "profile": "姓名、部门或个人资料",
            "chitchat": "寒暄、感谢或询问助手身份",
            "clarify": "问题太空，需要先问清楚",
            "recall_and_knowledge": "既要回忆旧对话，又要查知识库",
        },
    }
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TOOLISH_RE = re.compile(r"画|绘制|平面图|draw_road|能画|CAD", re.I)

_LOCK = threading.Lock()
_AGENT = None
_AGENT_DIR = ""


def resolve_laya_model_dir(cfg: ChatAgentConfig, query: str = "") -> Path | None:
    raw = (
        str(getattr(cfg, "retrieval_laya_model_path", "") or "").strip()
        or os.environ.get("LAYA_MODEL_PATH", "").strip()
        or "D:/AI_coding/ocr/laya/multilingual"
    )
    path = Path(raw)
    if path.is_dir() and (path / "multilingual").is_dir() and _CJK_RE.search(query or ""):
        path = path / "multilingual"
    if path.is_dir() and (path / "model.safetensors").is_file():
        return path
    if path.is_dir() and (path / "multilingual" / "model.safetensors").is_file():
        return path / "multilingual"
    return None


def laya_available(cfg: ChatAgentConfig) -> bool:
    if not getattr(cfg, "retrieval_laya_router", False):
        return False
    return resolve_laya_model_dir(cfg) is not None


def _runtime_root(model_dir: Path) -> Path:
    if (model_dir / "rl_agent_api.py").is_file():
        return model_dir
    if (model_dir.parent / "rl_agent_api.py").is_file():
        return model_dir.parent
    raise FileNotFoundError(f"未找到 Laya 运行文件: {model_dir}")


def _load_agent(model_dir: Path):
    global _AGENT, _AGENT_DIR
    target = str(model_dir.resolve())
    with _LOCK:
        if _AGENT is not None and _AGENT_DIR == target:
            return _AGENT
        root = _runtime_root(model_dir)
        api_path = root / "rl_agent_api.py"
        spec = importlib.util.spec_from_file_location("laya_rl_agent_api", api_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"无法加载 {api_path}")
        module = importlib.util.module_from_spec(spec)
        root_str = str(root)
        sys_path_added = False
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
            sys_path_added = True
        try:
            spec.loader.exec_module(module)
            agent = module.RLAgent(str(model_dir))
        finally:
            if sys_path_added:
                try:
                    sys.path.remove(root_str)
                except ValueError:
                    pass
        _AGENT = agent
        _AGENT_DIR = target
        logger.info("Laya router loaded from %s", target)
        return agent


def _questions_for_candidates(candidates: list[Any] | None) -> dict[str, Any]:
    """有召回候选时，把相近样例交给 Laya，并尽量收窄可选意图。"""
    questions = {
        "intent": {
            "type": "choice",
            "instructions": str(_INTENT_QUESTIONS["intent"]["instructions"]),
            "criteria": dict(_INTENT_QUESTIONS["intent"]["criteria"]),
        }
    }
    if not candidates:
        return questions
    lines: list[str] = []
    intents: list[str] = []
    for item in candidates:
        if isinstance(item, dict):
            intent = str(item.get("intent") or "").strip()
            text = str(item.get("text") or "").strip()
        else:
            intent = str(getattr(item, "intent", "") or "").strip()
            text = str(getattr(item, "text", "") or "").strip()
        if intent and intent not in intents:
            intents.append(intent)
        if intent and text:
            lines.append(f"- {intent}: {text}")
        elif intent:
            lines.append(f"- {intent}")
    if lines:
        questions["intent"]["instructions"] = (
            "判断用户这句话的意图。可参考下面召回到的相近说法：\n"
            + "\n".join(lines[:8])
        )
    criteria = questions["intent"]["criteria"]
    narrowed = {key: criteria[key] for key in intents if key in criteria}
    if len(narrowed) >= 2:
        questions["intent"]["criteria"] = narrowed
    return questions


def classify_intent_laya(
    query: str,
    cfg: ChatAgentConfig,
    candidates: list[Any] | None = None,
) -> tuple[str, float, dict[str, Any]]:
    """返回 (intent, confidence, raw_answer)。失败时 intent 为空。"""
    q = (query or "").strip()
    if not q:
        return "chitchat", 1.0, {}
    model_dir = resolve_laya_model_dir(cfg, q)
    if model_dir is None:
        return "", 0.0, {"error": "laya model path missing"}
    try:
        agent = _load_agent(model_dir)
        questions = _questions_for_candidates(candidates)
        with _LOCK:
            result = agent.system_one(q, questions)
        answer = dict((result.get("answers") or {}).get("intent") or {})
        intent = str(answer.get("choice") or "").strip()
        confidence = float(answer.get("confidence") or 0.0)
        return intent, max(0.0, min(1.0, confidence)), answer
    except Exception as exc:
        logger.warning("Laya router failed, fallback regex: %s", exc)
        return "", 0.0, {"error": str(exc)}


def looks_like_tool_query(query: str) -> bool:
    return bool(_TOOLISH_RE.search(query or ""))

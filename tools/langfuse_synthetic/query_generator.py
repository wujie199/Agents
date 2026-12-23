# -*- coding: utf-8 -*-
"""合成问题生成：LLM 批量生成 + 本地 seed 模板扩展。"""

from __future__ import annotations

import json
import random
import re
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional
from urllib import error, request


@dataclass
class SyntheticQuery:
    id: str
    query: str
    category: str = "mixed"
    intent_hint: str = ""
    source: str = "seed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_CATEGORY_WEIGHTS: list[tuple[str, float]] = [
    ("knowledge", 0.40),
    ("chitchat", 0.15),
    ("recall", 0.15),
    ("agent_meta", 0.10),
    ("profile", 0.10),
    ("edge", 0.10),
]

_LLM_SYSTEM_PROMPT = """你是测试数据集生成器。请生成真实、多样化的中文用户问题，用于测试 RAG 聊天 Agent。
要求：
1. 每条问题独立一行 JSON 对象，放入 JSON 数组返回（只输出 JSON，无 markdown）。
2. 字段：query（字符串）、category（knowledge|chitchat|recall|agent_meta|profile|edge）、intent_hint（简短说明）。
3. knowledge 类应涉及工程、建筑、市政、造价、BIM 等；agent_meta 类问 Agent 能力；profile 类要求记住用户信息；recall 类引用对话上下文；edge 类包含极短、无意义或超长问题。
4. 不要重复已有问题，语言自然口语化。"""


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _seed_path() -> Path:
    return Path(__file__).resolve().parent / "data" / "seed_topics.json"


def load_seed_topics() -> dict[str, Any]:
    path = _seed_path()
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _pick_category(rng: random.Random) -> str:
    roll = rng.random()
    acc = 0.0
    for name, weight in _CATEGORY_WEIGHTS:
        acc += weight
        if roll <= acc:
            return name
    return _CATEGORY_WEIGHTS[-1][0]


def _expand_profile(template: str, seed: dict[str, Any], rng: random.Random) -> str:
    name = rng.choice(seed.get("names") or ["用户"])
    company = rng.choice(seed.get("companies") or ["某公司"])
    role = rng.choice(seed.get("roles") or ["工程师"])
    return template.format(name=name, company=company, role=role)


def generate_from_seed(
    count: int,
    *,
    seed: int | None = None,
) -> list[SyntheticQuery]:
    """用本地模板扩展到指定数量（不调用 LLM）。"""
    rng = random.Random(seed)
    topics = load_seed_topics()
    out: list[SyntheticQuery] = []
    seen: set[str] = set()

    while len(out) < count:
        category = _pick_category(rng)
        pool = list(topics.get(category) or topics.get("knowledge") or [])
        if not pool:
            continue
        template = rng.choice(pool)
        if category == "profile" and "{" in template:
            query = _expand_profile(template, topics, rng)
        else:
            query = template
            if category == "knowledge" and rng.random() < 0.35:
                query = f"{query}？请简要说明。"
            elif category == "knowledge" and rng.random() < 0.2:
                query = f"请详细介绍{query}的常见做法与注意事项"

        query = query.strip()
        if not query or query in seen:
            continue
        seen.add(query)
        out.append(
            SyntheticQuery(
                id=f"seed-{uuid.uuid4().hex[:10]}",
                query=query,
                category=category,
                intent_hint=category,
                source="seed",
            )
        )
    return out


def load_models_role_config(
    role: str = "eval_generation_llm",
    config_dir: str | None = None,
) -> dict[str, str]:
    """从当前系统对应的 models YAML 读取 OpenAI 兼容 LLM 配置。"""
    import yaml

    from infra.model.config_path import resolve_models_config

    cfg_dir = Path(config_dir or _repo_root() / "config")
    path = Path(resolve_models_config(cfg_dir))
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    roles = raw.get("roles") or {}
    role_cfg = roles.get(role) or roles.get("main_llm") or {}
    instance_name = role_cfg.get("instance") or "dashscope_chat"
    inst = (raw.get("instances") or {}).get(instance_name) or {}

    def _resolve(value: str | None, env_key: str | None) -> str:
        import os

        if env_key:
            v = os.environ.get(env_key)
            if v:
                return v.strip()
        return str(value or "").strip()

    api_key = _resolve(inst.get("api_key"), inst.get("api_key_env"))
    base_url = _resolve(inst.get("base_url"), inst.get("base_url_env"))
    model_name = _resolve(inst.get("model_name"), inst.get("model_name_env"))
    if not base_url:
        provider = str(inst.get("provider") or "")
        providers = raw.get("providers") or {}
        base_url = str((providers.get(provider) or {}).get("base_url") or "").strip()

    return {
        "api_key": api_key,
        "base_url": base_url.rstrip("/"),
        "model_name": model_name,
    }


def _parse_llm_json_array(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("LLM 返回不是 JSON 数组")
    return [x for x in data if isinstance(x, dict)]


def _openai_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: float = 120.0,
) -> str:
    url = f"{base_url}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.9,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"LLM HTTP {exc.code}: {detail}") from exc
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("LLM 返回空 choices")
    return str((choices[0].get("message") or {}).get("content") or "")


def generate_with_llm(
    count: int,
    *,
    batch_size: int = 25,
    llm_config: dict[str, str] | None = None,
    role: str = "eval_generation_llm",
    config_dir: str | None = None,
    seed_fallback: int | None = None,
) -> list[SyntheticQuery]:
    """分批调用 LLM 生成问题；失败时回退 seed 模板。"""
    cfg = llm_config or load_models_role_config(role=role, config_dir=config_dir)
    if not cfg.get("api_key") or not cfg.get("base_url") or not cfg.get("model_name"):
        return generate_from_seed(count, seed=seed_fallback)

    out: list[SyntheticQuery] = []
    seen: set[str] = set()
    remaining = count
    batch_no = 0

    while remaining > 0:
        n = min(batch_size, remaining)
        batch_no += 1
        print(
            f"  LLM 出题批次 {batch_no}，目标 {n} 条（已完成 {len(out)}/{count}）...",
            flush=True,
        )
        user_prompt = (
            f"请生成 {n} 条不重复的中文用户问题。"
            f"当前批次 #{batch_no}，已有 {len(out)} 条。"
        )
        try:
            content = _openai_chat_completion(
                base_url=cfg["base_url"],
                api_key=cfg["api_key"],
                model=cfg["model_name"],
                messages=[
                    {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            rows = _parse_llm_json_array(content)
        except Exception:
            need = count - len(out)
            out.extend(generate_from_seed(need, seed=(seed_fallback or 0) + batch_no))
            break

        for row in rows:
            query = str(row.get("query") or "").strip()
            if not query or query in seen:
                continue
            seen.add(query)
            category = str(row.get("category") or "mixed").strip() or "mixed"
            out.append(
                SyntheticQuery(
                    id=f"llm-{uuid.uuid4().hex[:10]}",
                    query=query,
                    category=category,
                    intent_hint=str(row.get("intent_hint") or category),
                    source="llm",
                )
            )
            if len(out) >= count:
                break
        remaining = count - len(out)

    if len(out) < count:
        out.extend(
            generate_from_seed(count - len(out), seed=(seed_fallback or 0) + 999)
        )
    return out[:count]


def save_queries_jsonl(path: Path, queries: list[SyntheticQuery]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")


def load_queries_jsonl(path: Path) -> list[SyntheticQuery]:
    out: list[SyntheticQuery] = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            query = str(raw.get("query") or "").strip()
            if not query:
                continue
            out.append(
                SyntheticQuery(
                    id=str(raw.get("id") or f"file-{line_no}"),
                    query=query,
                    category=str(raw.get("category") or "mixed"),
                    intent_hint=str(raw.get("intent_hint") or ""),
                    source=str(raw.get("source") or "file"),
                )
            )
    return out


def iter_queries(
    *,
    count: int,
    queries_file: Path | None = None,
    use_llm: bool = True,
    llm_role: str = "eval_generation_llm",
    config_dir: str | None = None,
    seed: int | None = None,
    save_to: Path | None = None,
) -> list[SyntheticQuery]:
    if queries_file and queries_file.is_file():
        loaded = load_queries_jsonl(queries_file)
        if len(loaded) >= count:
            return loaded[:count]
        extra = count - len(loaded)
        if use_llm:
            more = generate_with_llm(
                extra,
                role=llm_role,
                config_dir=config_dir,
                seed_fallback=seed,
            )
        else:
            more = generate_from_seed(extra, seed=seed)
        queries = loaded + more
    elif use_llm:
        queries = generate_with_llm(
            count,
            role=llm_role,
            config_dir=config_dir,
            seed_fallback=seed,
        )
    else:
        queries = generate_from_seed(count, seed=seed)

    if save_to:
        save_queries_jsonl(save_to, queries)
    return queries

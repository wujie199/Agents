# Langfuse 合成 Trace 生成（HTTP）

通过 HTTP 批量调用 `POST /v1/chat/turn`，每条使用独立 `session_id` / `trace_id`，在 Langfuse 中积累评测用 trace。

## 前置条件

1. **Chat API 已启动**（服务端会自动 `init_langfuse_from_files`）：

```bash
uvicorn interfaces.api.chat_server:app --port 8080
```

2. **Langfuse 已配置**：`config/langfuse.env` 或项目根 `.env`

3. **LLM 可用**：Agent 主模型能正常回答（否则 trace 会全是错误）

4. **依赖**：

```bash
pip install httpx fastapi uvicorn
```

## 快速开始（500 条）

```bash
cd /path/to/Agents

# LLM 自动生成问题 + HTTP 压测（默认 500 条）
python -m tools.langfuse_synthetic \
  --base-url http://127.0.0.1:8080 \
  --count 500 \
  --generate llm \
  --concurrency 2 \
  --delay-ms 1000
```

若 API 启用了鉴权：

```bash
export CHAT_API_KEY=your-secret
python -m tools.langfuse_synthetic --base-url http://127.0.0.1:8080 --count 500
```

## 问题来源

| 模式 | 参数 | 说明 |
|------|------|------|
| LLM 生成 | `--generate llm`（默认） | 读 `config/models.yml` 的 `eval_generation_llm`，分批出题 |
| 本地模板 | `--generate seed` | 不调用 LLM，用 `data/seed_topics.json` 扩展 |
| 已有文件 | `--queries-file path.jsonl --no-generate` | 复跑同一批问题 |

问题与结果默认写入 `var/langfuse_synthetic/`：

- `queries-{run_id}.jsonl` — 问题集
- `results-{run_id}.jsonl` — 每条 HTTP 结果（含 trace_id、latency、错误）

## 常用参数

```bash
# 只生成问题，不调 API
python -m tools.langfuse_synthetic --count 500 --dry-run

# 断点续跑（跳过前 120 条，注意勿删已有 results 或手动 append）
python -m tools.langfuse_synthetic \
  --queries-file var/langfuse_synthetic/queries-abc.jsonl \
  --no-generate --run-id abc --resume-from 120

# 每轮结束后释放 session
python -m tools.langfuse_synthetic --count 500 --end-session

# 关闭 RAG（更多 chitchat/direct 路径样本）
python -m tools.langfuse_synthetic --count 200 --enable-rag false
```

## 限流建议

默认 Chat API 限流约 **tenant 60/min、user 20/min**（见 `config/concurrency.yml`）。

本工具默认：

- `concurrency=2`
- `delay-ms=1000`（约每分钟 60 条 tenant 级别）
- `user_id` 轮换 25 个桶（`lf-synth-u00` … `lf-synth-u24`）

500 条约 **8–15 分钟**（视 LLM 响应时间而定）。

## 拉取 trace 分析低分

压测完成后，用 `tools/langfuse_inspect` 从 Langfuse API 批量拉 scores / observations：

```bash
python -m tools.langfuse_inspect fetch \
  --results-file var/langfuse_synthetic/results-{run_id}.jsonl \
  --out-dir var/langfuse_inspect/{run_id}
```

详见 `tools/langfuse_inspect/README.md`。

## Langfuse 评价器注意

- **ROUTER**：`output` 已含 `query` 字段；`clarify` 为合法意图（「帮我查一下」）
- **RAG-Groundedness**：skip clarify/chitchat/无证据块；仅评 knowledge 且有检索注入
- **WEB-外搜有效性**：仅评存在 `WEB.prefetch_search` 且 `result_count>0` 的 trace
- **AGENT**：`output` 为空时记 skip，勿与答得差混淆

## 目录结构

```
tools/langfuse_synthetic/
  __init__.py
  __main__.py          # CLI 入口
  query_generator.py   # LLM / seed 出题
  http_runner.py       # 异步 HTTP 批量调用
  data/seed_topics.json
  README.md
```

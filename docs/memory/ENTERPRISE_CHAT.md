# 企业级记忆 + Chat 接入

## 0. 开发默认（开箱即用）

```bash
python interfaces/cli/chat_repl.py --tenant tenant1 --user user1 --session chat1
```

- **记忆**：`config/memory.yml` 分段配置（l1/l2/archive/vector/skills/l4/cold_archive）；dev 默认全开，**无需** `MEMORY_CONFIG`
- 联调 profile：`MEMORY_PROFILE=vector|cold|skills|l4_http`
- **启动 bootstrap**：自动创建目录、L4 seed、ensure_session、当前会话向量 reindex
- **Chat dev profile**（`config/chat.yml` → `profiles.dev`）：`remember_require_hitl: false`；退出 REPL 时 `auto_confirm_pending_on_exit: true` 自动确认剩余 pending
- **RAG 租户**：见 [TENANT.md](./TENANT.md)

REPL 额外命令：`/refresh-profile`（L4 缓存刷新）、`/debug-memory`（需 `--debug` 或 `MEMORY_RUNTIME_DEBUG=1` 写 trace）。

## 1. 生产配置

```bash
export MEMORY_PROFILE=production
# 或仅 --profile production（自动使用 config/memory.yml 的 profiles.production）
export DATABASE_URL='postgresql://agents_app:secret@localhost:5432/agents'  # 可选
export REDIS_URL=redis://localhost:6379/0   # 可选，默认 localhost:6379；dev/production 均走 Redis 缓存
export CHAT_API_KEY=your-secret
export LANGGRAPH_CHECKPOINT_PATH=data/langgraph_checkpoints.db

python -m interfaces.api.chat_server --profile production --port 8080
```

Chat Agent 配置（可选）：

```bash
# 生产 Chat 增量已写在 config/chat.yml 的 profiles.production
```

## 2. Path B 记忆工具（Chat Agent）

Chat Agent 固定注册：

| 工具 | 层 | 说明 |
|------|-----|------|
| `session_search` | L2 | scope=session/user 跨会话回忆 |
| `remember_user_fact` | L1 | HITL 可选 |
| `skill_search` / `run_skill` | L3 | 技能检索与执行 |
| `resolve_entity` / `fetch_profile_facts` | L4 | 画像查询 |

Context 预检索参数：`session_search_prefetch_scope`（auto/session/user）。L3 / L4 预取固定启用。

## 3. 能力矩阵

| 能力 | CLI | HTTP |
|------|-----|------|
| L1 快照 | `/snapshot` | `POST /v1/chat/snapshot` |
| pending L1 | `/pending` | `POST /v1/memory/pending` |
| 确认 L1 | `/confirm` | `POST /v1/memory/confirm` |
| L4 画像刷新 | `/refresh-profile` | `POST /v1/memory/l4/refresh` |
| 运行状态 | `/debug-memory` | `GET /v1/memory/runtime` |
| L2 会话列表 | `/sessions` | `POST /v1/memory/sessions` |
| 记忆状态 | `/status` | `POST /v1/memory/status` |
| 用户数据删除 | — | `POST /v1/memory/purge/user` |
| 租户 L3/L4 删除 | CLI | `POST /v1/memory/purge/tenant/l3`、`/l4` |
| 过期清理 | cron | `POST /v1/memory/retention/run` |
| Checkpoint 清理 | CLI | `POST /v1/memory/checkpoint/purge` |
| 配置摘要 | — | `GET /v1/memory/config` |
| 记忆指标 | `/metrics` | `GET /v1/metrics/memory`、`GET /metrics` |

## L1 存储

| `l1_store_backend` | 说明 |
|---------------------|------|
| `file` | 默认；`l1_use_file_lock` 支持多 Pod 共享 PVC |
| `relational` | PG/SQLite 同库 `hot_memory_docs` 表（生产 PG 推荐） |
| `langgraph` | LangGraph `BaseStore` namespace `("memory", tenant_id)`；生产与 `DATABASE_URL` 共用 PostgresStore |

## 记忆评测

| 短名 | 覆盖 |
|------|------|
| `sample` | L1 extract / session_search 冒烟 |
| `enterprise` | L2 session_search + L1 extract |
| `hitl_finalize` | pending delta → finalize → L1 |
| `l4_merge` | L4 画像合并 |

```bash
# 快速 smoke（mock，无 LLM）
python scripts/memory_eval.py --dataset sample.jsonl --mock-only --run-id smoke

# 企业级专项（短路径自动解析到 agent_eval/datasets/golden/memory/）
python scripts/memory_eval.py --dataset enterprise.jsonl --mock-only
python scripts/memory_eval.py --dataset hitl_finalize.jsonl --mock-only
python scripts/memory_eval.py --dataset l4_merge.jsonl --mock-only

# 批量
python scripts/memory_eval.py --datasets enterprise hitl_finalize l4_merge --mock-only --run-id batch

# 真 LLM 抽取（需 ModelRegistry；不可用时自动回退 mock_extract）
python scripts/memory_eval.py --dataset sample.jsonl --use-llm

# 报告：agent_eval/results/memory/{run_id}/summary.json
```

## 4. Checkpointer

- **L2 Session Archive**：messages / tool_calls（PG/SQLite，合规真相源）
- **LangGraph Checkpointer**：
  - **dev / SQLite L2**：`var/data/langgraph_checkpoints.db`（与 L2 同目录）
  - **production / PostgreSQL L2**：`AsyncPostgresSaver` 与 L2 **共用 `DATABASE_URL`**（启动时 `resolve_chat_checkpointer_async` 自动初始化）
- Chat 每轮从 L2 重建 messages，Checkpointer 用于图状态 / 中断恢复
- 进程退出时调用 `teardown_postgres_checkpointer()` 释放 PG 连接

## 5. 可观测性

| 端点 | 说明 |
|------|------|
| `GET /metrics` | Prometheus 文本（`memory.*`、`graph.*`、`agent.*` 计数器） |
| `GET /v1/metrics/memory` | JSON 指标摘要（count/sum/avg） |
| `POST /v1/memory/status` | 含 `metrics` 字段 |
| REPL `/metrics` | 同上 JSON + Prometheus 片段 |

### 指标

| 指标 | 说明 |
|------|------|
| `graph.node.duration_ms` | LangGraph 节点耗时（tags: `node`, `tenant_id`, `error`, `slow`） |
| `graph.node.errors_total` | 节点异常计数（tags: `node`, `error_type`, `tenant_id`） |
| `agent.tool.*` / `agent.llm.*` | ReAct tool/LLM 调用 |
| `memory.*` / `cache.rag.*` / `cache.redis.*` | 记忆与缓存 |

`error_type` 取值：`policy_denied`、`llm_timeout`、`tool_error`、`memory_error`、`unknown`。

### Trace 流

```
HTTP RequestContext → Middleware 链 → LangGraph 节点
  RequestContextMiddleware  解析 trace_id / tenant / user / session
  TracingMiddleware         graph.{node} span（ObservabilityPort / OTel）
  TimingMiddleware          慢节点标记
  MetricsMiddleware         graph.node.duration_ms
  PolicyMiddleware          租户 QPS（内存或 Redis 滑动窗口）
  PrivacyMiddleware         PII 检测
  ErrorClassifierMiddleware graph.node.errors_total（on error）
  AuditMiddleware           hash 审计 + 可选 NDJSON 持久化
  ConversationAuditMiddleware  turn 级审计包（prepare 检索 + persist 汇总）
ReAct agent 节点：astream_events(v2) → agent.tool.* / agent.llm.*
```

LangGraph 节点经 Middleware 链注入 `trace_id` 与 span 属性（`tenant_id` / `user_id` / `session_id` / `node`）。ReAct agent 节点通过 `astream_events(v2)` 记录 tool/LLM 耗时，并写入 `run_ctx.extra.agent_events` 供 SSE meta 使用。

### 配置（config/chat.yml → observability）

```yaml
observability:
  enabled: true
  trace_header: X-Request-ID
  slow_threshold_ms:
    prepare: 2000
    agent: 8000
    persist: 500
  rate_limit_backend: memory   # memory | redis
  max_qps_per_tenant: 100
  audit_persist: false         # true → var/data/audit/audit_YYYY-MM-DD.jsonl
  audit_log_dir: var/data/audit
  audit_content: redacted       # hash | redacted | full（turn 包 user/assistant 正文策略）
  audit_include_retrieval: true # turn 包是否含 prepare 检索摘要
  audit_include_tools: true     # turn 包是否含 agent_events 工具摘要
  audit_max_content_chars: 8000
```

- **Redis 限流**：设置 `observability.rate_limit_backend: redis` 或环境变量 `REDIS_URL` 时，PolicyMiddleware 使用 Redis 1 秒滑动窗口；Redis 不可用时 **fail-open** 回退进程内限流。
- **审计持久化**：`audit_persist: true` 时追加 NDJSON，字段含 `trace_id`、`tenant_id`、`user_id`、`session_id`、`node`、`duration_ms`、`error`、`content_hashes`、`ts`。
- **Turn 级审计**（`ConversationAuditMiddleware`）：`prepare` 暂存检索摘要，`persist` 写入 `var/data/audit/conversation_turn_YYYY-MM-DD.jsonl`。事件 `event_type=conversation.turn`，含 `user_input` / `assistant_text`（按 `audit_content`：`hash` 仅摘要、`redacted` 脱敏明文、`full` 原文截断）、`prepare`（intent、evidences、memory_summary）、`memory`（turn_decision、layer_triggers、l0_applied、pending）、`tools`（agent_events 摘要）、`nodes`（各节点耗时）。

### OpenTelemetry（可选）

未安装 OTel 包或未设置 endpoint 时自动回退内存 adapter，不影响服务启动。

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318/v1/traces
export OTEL_SERVICE_NAME=agents-chat          # 默认 agents-chat
export OTEL_TRACES_SAMPLER_ARG=0.1            # head sampling，1.0=全采样
pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp-proto-http
```

`production_factory` / `chat_server` 在检测到 `OTEL_EXPORTER_OTLP_ENDPOINT` 时使用 `OtelObservabilityAdapter`，否则 `ObservabilityPortAdapter`。

## 6. 健康检查

| 端点 | 说明 |
|------|------|
| `GET /health` | Redis、L2 Archive、冷归档、Checkpointer |
| `GET /ready` | production 严格模式（依赖未就绪返回 503） |

CLI：`python memory/query_memory.py archive-health`、`checkpoint-health`

## 7. 检索路由（L0）与 LLM guardrail

- **规则版本**：`ROUTING_RULES_VERSION`（当前 `2026.12.25-compact`），写入 `RetrievalPlan.rules_version` 与 turn 审计。
- **意图来源**：`intent_source` = `hard_rule` | `regex` | `laya:0.xx` | `regex:laya_rejected:0.xx` | `llm:0.xx` | `regex:llm_rejected:0.xx`。
- **硬规则 fast path**（Laya / LLM 不可覆盖）：skill / profile（含姓名自述）/ 寒暄。
- **细策略**：`recall_strategy` = `meta_recent` | `semantic` | `browse` | `none`（由正则决定，Laya / LLM 不输出 strategy）。
- **Laya 路由**（`retrieval_laya_router: true`）：硬规则未命中后调用本地 Laya；可确认正则，仅歧义句允许改判，低置信或 guardrail 拒绝时回退正则。
- **LLM 路由**（`retrieval_llm_router: true`）：Laya 未采纳且问句歧义时调用 `router_llm`；`validate_llm_intent` guardrail 拒绝违背硬规则的 LLM 标签。
- **Golden**：规则层 `routing_golden.yml` 已压缩同义改写，保留边界问法和真实追问；Laya / LLM 分别见 `routing_laya.yml`、`routing_llm.yml`。组件评测 `components/routing` 仍只跑硬规则 + 正则。规则层 100% 只表示回归通过；Laya / LLM 另报 `model_accuracy`，表示模型自身标签准确率。

## 8. 定时任务

```bash
# L2 冷归档 / 过期清理
python scripts/memory_archive_cron.py --cold-archive --days 90
python scripts/memory_archive_cron.py --days 90  # 仅 purge 过期
```

## 9. 上线清单

见 [PG_PRODUCTION.md](./PG_PRODUCTION.md)、[COLD_ARCHIVE.md](./COLD_ARCHIVE.md)。

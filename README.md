# Agents — 多 Agent 协作底座

## 目录结构

| 顶层 | 说明 |
|------|------|
| `contracts/` | 契约与组装：`domain/`、`ports/`、`composition/`（原 `core/`） |
| `knowledge/` | 文档知识链路：`ocr/`（解析）、`rag/`（摄取/索引/检索）；根目录为 RAG 可执行 CLI |
| `memory/` | 记忆领域：`application/`、`adapters/`；根目录 `query_memory.py`、`memory_chat_repl.py` 为记忆 CLI |
| `infra/` | 平台层：存储、LLM 注册、记忆适配、工具 |
| `agents/` | Agent 角色、提示、中间件、编排辅助 |
| `orchestration/` | 编排：`chat/`（对话图）、`workflows/`、`runtime/` |
| `interfaces/` | 对外入口：`api/`、`web/`、`cli/` |
| `config/` | YAML 配置 |
| `utils/` | 通用工具 |
| `var/` | 运行产物：`data/`、`logs/`、`workspace/`（默认数据根 `var/data`） |
| `tests/`、`scripts/`、`docs/`、`skills/` | 测试、脚本、文档、技能 |

- OCR：`knowledge/ocr/README.md`
- RAG：`knowledge/rag/README.md`
- 平台：`infra/README.md`

## RAG 三行用法

```python
from contracts.domain.context import RequestContext
from contracts.composition.production_factory import build_development_context
from contracts.ports.index import IndexProfile

request = RequestContext(tenant_id="t1", user_id="u1", session_id="s1", trace_id="tr1", channel="cli")
ctx = build_development_context(request)

await ctx.require_knowledge_base().ingest_and_index("doc.txt", "doc1", "t1", index_profile=IndexProfile.VECTOR_ONLY)
bundle = await ctx.require_rag().route_and_retrieve("你的问题", request)
```

CLI：`python knowledge/run_rag_e2e.py path/to/file.txt`

## RAG 可执行入口（均在 `knowledge/` 根目录）

| 脚本 | 用途 |
|------|------|
| `build_rag_index.py` | 离线建库（OCR → 切块 → Chroma + BM25） |
| `query_rag.py` | 离线混合检索调试 |
| `run_rag_e2e.py` | ingest → index → retrieve 端到端演示 |
| `run_rag_eval.py` | RAGAS 评测 CLI |
| `run_ragas_web.py` | RAGAS 评测 Gradio UI（默认端口 7862） |
| `interfaces/web/eval_app.py` | Agent 组件 / 场景自动化评测台（默认端口 7863） |
| `build_rag_eval_dataset.py` | 生成 golden JSONL |
| `replay_embedding_dlq.py` | 重放 embedding 写入失败 DLQ |

在线对话中的 RAG 检索仍通过 `interfaces/web`、`interfaces/api`、`interfaces/cli` 注入 `RunContext.rag`；建库/评测/调试统一用上表脚本。

## 离线 RAG 建库

```bash
conda activate py3.11
python knowledge/build_rag_index.py path/to/doc.pdf --tenant t1 --doc-id doc1
```

流程：摄取（OCR）→ 格式清理 → 切块 → Embedding → Chroma（`var/data/rag_offline/chroma_dev`）。

## OCR 试跑

```bash
conda activate py3.11
python knowledge/ocr/processor.py knowledge/ocr/test.pdf --max-pages 5
```

## 文档

- 架构：`docs/ARCHITECTURE.md`
- 实施计划：`docs/NEXT_STEPS.md`
- RAG：`docs/RAG_MIGRATION.md`、`docs/RAG_BUSINESS_QUERY.md`

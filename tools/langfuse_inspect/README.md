# Langfuse Trace 拉取工具

从 Langfuse Public API 拉取 **trace / observations / scores**，配合 `tools/langfuse_synthetic` 压测结果做评测分析（低分原因、缺失 span 等）。

## 前置条件

1. 已配置 `config/langfuse.env`（或项目根 `.env`）
2. 已安装 `langfuse`（与项目 observability 依赖一致）

```bash
cp config/langfuse.env.example config/langfuse.env
# 编辑填入 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL
```

## 用法

### 单条 trace

```bash
python -m tools.langfuse_inspect fetch --trace-id <trace_id>
```

输出 JSON，包含：

- `scores` — 各评价器分数与 comment
- `observations` — span 名称、input/output 预览
- `html_path` — Langfuse UI 链接路径

### 批量（配合 synthetic results）

```bash
python -m tools.langfuse_synthetic --base-url http://127.0.0.1:8080 --count 5 --run-id batch5

python -m tools.langfuse_inspect fetch \
  --results-file var/langfuse_synthetic/results-batch5.jsonl \
  --out-dir var/langfuse_inspect/batch5
```

生成：

| 文件 | 说明 |
|------|------|
| `bundles.json` | 每条 trace 完整拉取结果 |
| `summary.json` | 评价器 min/max/avg、低分列表 |
| `report.txt` | 人类可读汇总 |

### 仅重新汇总

```bash
python -m tools.langfuse_inspect report \
  --bundles-file var/langfuse_inspect/batch5/bundles.json
```

### 列出最近 trace

```bash
python -m tools.langfuse_inspect list --name chat.turn --limit 10
```

## 分析提示

- **低分但 comment 提到「模板变量未填充」**：评价器变量未绑定 span I/O，需在 Langfuse UI 检查 evaluator mapping
- **observations 只有 `chat.turn`**：子 span 可能尚未同步，稍等后重跑 fetch；或检查 OTEL 导出是否完整
- **scores 少于 8 个**：对应评价器可能 skip（无目标 span）或仍在队列中

## 目录结构

```
tools/langfuse_inspect/
  __init__.py
  __main__.py      # CLI：fetch / report / list
  client.py        # 加载 langfuse.env
  fetch.py         # trace + observations v2 + scores v3
  report.py        # 低分汇总
  serde.py         # JSON 序列化
  README.md
```

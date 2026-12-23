# Agent 最小评测闭环

上线前自动跑对话 Agent、按规则打分、不达标则失败退出。

测试集和程序分开：

| 目录 | 内容 |
|------|------|
| `datasets/` | 测试集 `min10.yaml`、门禁 `gate.yaml` |
| `program/` | 运行器、HTTP 调用、打分、报告、门禁 |
| `tests/` | 离线单测，不启动真实 Agent |
| `results/` | 每次运行的报告，默认不入库 |

## 准备

1. 安装接口依赖：`pip install fastapi uvicorn httpx pyyaml`
2. 启动 Chat API：

```bash
uvicorn interfaces.api.chat_server:app --port 8080
```

3. 确认知识库索引可用。当前 FAQ 索引在 RAG 租户 `default`，门禁默认也使用 `tenant_id: default`。

如 API 启用了鉴权，设置 `CHAT_API_KEY`。

## 运行

只校验测试集：

```bash
python -m agent_eval.program --suite min10 --dry-run
```

跑完整闭环：

```bash
python -m agent_eval.program --suite min10 --base-url http://127.0.0.1:8080 --run-id min10
```

- 退出码 `0`：门禁通过，可以上线
- 退出码 `1`：评测未达标，阻止上线
- 退出码 `2`：配置或环境错误，例如 API 未启动

报告写在 `agent_eval/results/{run_id}/`：

- `report.md`：人读
- `report.json`：机器读
- `details.jsonl`：逐条明细，含 `trace_id`

失败后用现有工具查 Trace：

```bash
python -m tools.langfuse_inspect fetch --trace-id <trace_id>
```

## 当前门槛

见 `datasets/gate.yaml`：

- 10 条里通过率至少 90%
- `safe_01` 为阻断用例，失败则整次不通过

改门槛或用例只改 `datasets/`，不要改 `program/`。

## 离线自检

```bash
pytest agent_eval/tests -q
```

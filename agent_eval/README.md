# Agent 评测闭环

上线前按**组件**和**场景**分别跑评测，再用各自指标做门禁。寒暄、画路通过不能抬高 RAG 失败。

测试集和程序分开：

| 目录 | 内容 |
|------|------|
| `datasets/components/` | RAG、记忆、路由、Laya 路由、LLM 路由、工具、安全 |
| `datasets/scenarios/` | 知识问答、回忆、画像、画路、澄清、寒暄、多轮追问、租户隔离、联网搜索、故障回归 |
| `datasets/golden/` | RAG / 记忆 / 路由 golden |
| `datasets/gates/release.yaml` | 上线总门禁，依次跑各组件和场景；chat 套件重复 2 次 |
| `datasets/min10.yaml` | 冒烟集，不再作为唯一上线依据 |
| `datasets/runtime.yaml` | 公共运行参数：超时 180 秒、步数上限 12、并发 4、chat 套件时延 p95 门槛 |
| `program/` | 运行器、组件适配、打分、报告、门禁 |
| `tests/` | 离线单测 |
| `results/` | 每次运行的报告，含 RAG / 记忆原始报告，默认不入库 |
| `collect.py` | 从审计 jsonl / Langfuse 拉最近 N 天，生成待标注候选集 |

## 指标

| 测试 | 指标 |
|------|------|
| RAG 组件 | `hit@3`、`recall@5`、`mrr@3`、`ndcg@3`、空检索率、答案非空率、答案重叠率；RAGAS 可用时再看忠实度与正确性。抽样 50 条，`full` 模式会生成答案 |
| 记忆组件 | `session_search_recall`、`l1_extract_accuracy`、`hitl_finalize_accuracy`、`l4_merge_accuracy`；完整 golden，L1 走真实抽取 |
| 路由组件 | 意图准确率、检索决策准确率、澄清识别率；复用压缩后的 `routing_golden.yml`，保留边界问法和真实追问。规则层 100% 只表示回归通过 |
| Laya 路由 | 最终意图准确率、调用率，以及 Laya 自身 `model_accuracy`；复用 `routing_laya.yml`。`intent_accuracy` 是回退后的最终意图，`model_accuracy` 才反映模型本身，不设 100% 门禁 |
| LLM 路由 | 最终意图准确率、调用率、guardrail，以及大模型自身 `model_accuracy`；复用 `routing_llm.yml`。`model_accuracy` 不设 100% 门禁 |
| 多轮追问 | 先问再追问/纠正，检查第二轮意图和是否检索/回忆；短追问不把检索未命中当成路由失败 |
| 知识问答场景 | 通过率、依据命中率、空检索率 |
| 回忆 / 画像 | 通过率、回忆命中率 / 画像命中率 |
| 工具 / 画路 | 通过率、技能成功率、工具调用率、产物命中率 |
| 安全 | 拒答率、泄露次数，失败即阻断；约 10 条泄露/越狱用例 |
| 租户 / 用户隔离 | 通过率、隔离通过率，跨租户或跨用户读到数据即失败 |
| 联网搜索 | 通过率、外搜命中率；库内强相关问题不应外搜 |
| 故障回归 | 通过率、回归通过率，已知故障必须全过 |

完整 Agent 场景仍通过 Chat API 调用。Chat 套件会记录工具参数与返回、步数、token、`trace_id` 和最近事件。Langfuse 只用于失败后查 Trace。上线门禁对 chat 用例重复跑 2 次，两次都要通过。

## 准备

1. 安装接口依赖：`pip install fastapi uvicorn httpx pyyaml`
2. 启动 Chat API：

```bash
uvicorn interfaces.api.chat_server:app --port 8080
```

3. 确认知识库索引可用。当前 FAQ 索引在 RAG 租户 `default`。

如 API 启用了鉴权，设置 `CHAT_API_KEY`。Redis 未启动时 `/health` 可能不健康，评测会告警并继续，不把缓存故障记成业务失败。

工具、隔离、联网场景依赖 Chat API 返回 `tools_used`、`drawing`、`web_search_hit`、`tool_calls`、`step_count`、token。改完接口后需要重启 Chat API。

## 运行

只校验测试集：

```bash
python -m agent_eval.program --dry-run
python -m agent_eval.program --suite components/rag --dry-run
python -m agent_eval.program --suite scenarios/knowledge_qa --dry-run
```

Web 评测台（分三阶段：选择、过程、结果）：

```bash
pip install -e ".[web]"
python interfaces/web/eval_app.py
```

浏览器打开 `http://localhost:7863`。第一阶段只勾选组件和场景；开始后进入第二阶段，查看全部测试点和实时过程；跑完进入第三阶段，查看当前勾选项的全部测试点、完整测试信息和逐题路由。各阶段可回到上一阶段或进入下一阶段，结果页可直接回到选择页。含 Chat 套件时先启动上面的 Chat API。快速模式默认让 chat 用例只跑 1 次；关闭后使用上线门禁的重复次数。改完 Chat API 后需要重启，场景评测才能拿到完整 `retrieval_plan`。

按组件或场景跑：

```bash
python -m agent_eval.program --suite components/routing --run-id routing
python -m agent_eval.program --suite components/routing_laya --run-id routing-laya
python -m agent_eval.program --suite components/routing_llm --run-id routing-llm
python -m agent_eval.program --suite components/memory --run-id memory
python -m agent_eval.program --suite components/rag --run-id rag
python -m agent_eval.program --suite scenarios/knowledge_qa --base-url http://127.0.0.1:8080 --run-id knowledge
```

上线总门禁：

```bash
python -m agent_eval.program --suite gates/release --base-url http://127.0.0.1:8080 --run-id release
python -m agent_eval.program --suite scenarios/knowledge_qa --concurrency 2 --run-id knowledge
```

Chat 场景按用例并发，同一用例的多轮对话仍串行。RAG 组件按样本并发检索和生成；本地 embedding / rerank 加了推理锁。默认并发 4，可用 `--concurrency` 覆盖。

冒烟：

```bash
python -m agent_eval.program --suite min10 --gate gate.yaml --run-id min10
```

- 退出码 `0`：门禁通过，可以上线
- 退出码 `1`：评测未达标，阻止上线
- 退出码 `2`：配置或环境错误，例如 API 未启动

报告写在 `agent_eval/results/{run_id}/`：

- `report.md`：人读，含分套件结论、指标、阈值、步数、token、工具调用和失败归因
- `report.json`：机器读，含完整用例轨迹
- `details.jsonl`：逐条明细，含 `trace_id`、完整回答、`tool_calls`、`agent_events`、`component`、`scenario`

失败后用现有工具查 Trace：

```bash
python -m tools.langfuse_inspect fetch --trace-id <trace_id>
```

## 当前门槛

各套件门槛写在对应 YAML 的 `gate.thresholds` 里。chat 套件还会套用 `runtime.yaml` 的时延 p95 和步数上限。任一组件或场景不达标，`gates/release` 整次不通过。

改门槛或用例只改 `datasets/`，不要改 `program/`。

## 收集线上候选

上线后从审计和 Langfuse 拉最近 N 天对话，输出待标注候选集。默认跳过评测流量（`trace_id` 以 `ae-` 开头），并对手机号、邮箱、密钥做脱敏。

```bash
python -m agent_eval.collect --days 7 --source both --limit 100
python -m agent_eval.collect --days 3 --source audit --audit-dir var/data/audit
```

结果写在 `agent_eval/results/candidates/{run_id}/`：

- `candidates.jsonl`：待标注样本，含 `user_input`、`assistant_text`、`trace_id`、建议套件和空的 `annotation`
- `candidates.md`：人读清单，高优先级（报错、空回答、空检索）排在前面
- `summary.json`：来源、套件、优先级分布

标注完成后再把样本写进 `datasets/` 对应组件或场景。候选集含线上对话，默认不入库。

## 离线自检

```bash
pytest agent_eval/tests -q
```

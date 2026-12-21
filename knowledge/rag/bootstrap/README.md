# Bootstrap — 组装入口

RAG 模块的**唯一组装入口**，负责将所有层装配为可用的 RAG 服务。

## 文件

| 文件 | 职责 |
|------|------|
| `online.py` | 在线 RAG 检索 + 建库服务组装 |
| `offline.py` | 离线文档建库管道组装 |
| `query.py` | 纯查询服务组装 |

可执行脚本见 `knowledge/rag/README.md` 顶部表格（`build_rag_index.py`、`query_rag.py` 等）。

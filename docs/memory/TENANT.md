# 租户与 RAG 索引对齐

## 记忆层（L1–L4）

| 层 | 租户键 | 说明 |
|----|--------|------|
| L1 | `tenant_id` + `user_id` | `var/data/memory_dev/{tenant}/USER_{user}.md` |
| L2 | `tenant_id` + `user_id` + `session_id` | SQLite/PG archive |
| L3 | `tenant_id` | `skills/meta/{tenant}/`、`skills/drafts/{tenant}/` |
| L4 | `tenant_id` + `user_id` | `var/data/external_profiles/{tenant}/{user}.yaml` |

Chat REPL / API 的 `--tenant` / `tenant_id` 贯穿上述各层，**无需额外配置**。

## RAG 检索租户

RAG 向量索引按 **tenant** 隔离。解析顺序（`agents/context_factory.resolve_rag_tenant_id`）：

1. **`RAG_TENANT_ID` 环境变量**（显式覆盖，最高优先级）
2. **request.tenant_id**（dev / production 均对齐记忆租户，未知租户不再回退 `default`）

### 常见场景

| 场景 | 建议 |
|------|------|
| 本地 REPL，按当前 `tenant_id` 检索该租户索引 | 默认即可 |
| 需要强制指定索引租户 | `export RAG_TENANT_ID=tenant1` |
| 生产多租户 | 按租户 re-ingest |

### 重建按租户索引

```bash
# 示例：为 tenant1 离线入库（见 knowledge/build_rag_index.py 与 config/rag.yml）
python knowledge/build_rag_index.py --tenant tenant1 data/test_docs/*.pdf
python interfaces/cli/chat_repl.py --tenant tenant1 --user user1
```

## dev 开箱即用

- **记忆**：`config/memory.yml` 默认全开，启动时 `bootstrap_memory_runtime`（无需 `MEMORY_CONFIG`）
- **Chat**：`config/chat.yml` 的 `profiles.dev` 放宽 HITL（见 `ENTERPRISE_CHAT.md`）

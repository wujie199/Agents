import hashlib
import json
import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

from contracts.domain.context import RequestContext
from contracts.ports.memory import MemoryDelta, PromptMemorySnapshot

from memory.adapters.file_lock import file_lock


class HotMemoryFileAdapter:
    """L1 热记忆：Markdown 文件 + 进程内缓存。"""

    def __init__(
        self,
        store_dir: str = "var/workspace/memory",
        hot_memory_max_chars: int = 2200,
        user_memory_max_chars: int = 1375,
        *,
        use_file_lock: bool = True,
    ):
        self._store_dir = Path(store_dir)
        self._store_dir.mkdir(parents=True, exist_ok=True)
        self._hot_memory_max = hot_memory_max_chars
        self._user_memory_max = user_memory_max_chars
        self._use_file_lock = use_file_lock
        self._is_file_backed = True
        self._logger = logging.getLogger(__name__)

        self._memory_cache: Dict[str, str] = {}
        self._user_cache: Dict[str, str] = {}
        self._snapshot_hash: Dict[str, str] = {}

    def _memory_path(self, tenant_id: str) -> Path:
        path = self._store_dir / tenant_id / "MEMORY.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _user_path(self, tenant_id: str, user_id: str) -> Path:
        path = self._store_dir / tenant_id / f"USER_{user_id}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _pending_path(self, tenant_id: str, user_id: str) -> Path:
        path = self._store_dir / tenant_id / f"pending_{user_id}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _load_memory(self, tenant_id: str) -> str:
        if tenant_id in self._memory_cache:
            return self._memory_cache[tenant_id]
        path = self._memory_path(tenant_id)
        if self._use_file_lock:
            with file_lock(path, exclusive=False):
                content = path.read_text(encoding="utf-8") if path.exists() else ""
        else:
            content = path.read_text(encoding="utf-8") if path.exists() else ""
        self._memory_cache[tenant_id] = content
        return content

    def _load_user(self, tenant_id: str, user_id: str) -> str:
        cache_key = f"{tenant_id}:{user_id}"
        if cache_key in self._user_cache:
            return self._user_cache[cache_key]
        path = self._user_path(tenant_id, user_id)
        if self._use_file_lock:
            with file_lock(path, exclusive=False):
                content = path.read_text(encoding="utf-8") if path.exists() else ""
        else:
            content = path.read_text(encoding="utf-8") if path.exists() else ""
        self._user_cache[cache_key] = content
        return content

    @staticmethod
    def _atomic_write(path: Path, content: str, *, use_file_lock: bool = True) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")

        def _write() -> None:
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(path)

        if use_file_lock:
            with file_lock(path, exclusive=True):
                _write()
        else:
            _write()

    def _save_memory(self, tenant_id: str, content: str) -> None:
        path = self._memory_path(tenant_id)
        self._atomic_write(path, content, use_file_lock=self._use_file_lock)
        self._memory_cache[tenant_id] = content

    def _save_user(self, tenant_id: str, user_id: str, content: str) -> None:
        path = self._user_path(tenant_id, user_id)
        self._atomic_write(path, content, use_file_lock=self._use_file_lock)
        self._user_cache[f"{tenant_id}:{user_id}"] = content

    # ── 后端无关的 L1 存储面（L1MemoryStore 使用）──
    def read_raw_target(self, tenant_id: str, user_id: str, target: str) -> str:
        path = (
            self._memory_path(tenant_id)
            if target == "memory"
            else self._user_path(tenant_id, user_id)
        )
        if not path.is_file():
            return ""
        try:
            if self._use_file_lock:
                with file_lock(path, exclusive=False):
                    return path.read_text(encoding="utf-8")
            return path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def write_raw_target(
        self, tenant_id: str, user_id: str, target: str, content: str
    ) -> None:
        if target == "memory":
            self._save_memory(tenant_id, content)
        else:
            self._save_user(tenant_id, user_id, content)

    def lock_target(self, tenant_id: str, user_id: str, target: str):
        if not self._is_file_backed or not self._use_file_lock:
            return nullcontext()
        path = (
            self._memory_path(tenant_id)
            if target == "memory"
            else self._user_path(tenant_id, user_id)
        )
        return file_lock(path, exclusive=True)

    def backup_if_drift(
        self,
        tenant_id: str,
        user_id: str,
        target: str,
        raw: str,
        *,
        char_limit: int,
    ) -> Optional[str]:
        """文件后端检测外部漂移并备份；非文件后端不适用。"""
        if not self._is_file_backed:
            return None
        parsed = [e.strip() for e in raw.split("\n§\n") if e.strip()]
        roundtrip = "\n§\n".join(parsed)
        max_entry_len = max((len(e) for e in parsed), default=0)
        if raw.strip() == roundtrip and max_entry_len <= char_limit:
            return None
        import time

        path = (
            self._memory_path(tenant_id)
            if target == "memory"
            else self._user_path(tenant_id, user_id)
        )
        bak_path = path.with_suffix(path.suffix + f".bak.{int(time.time())}")
        try:
            bak_path.write_text(raw, encoding="utf-8")
        except OSError:
            return str(bak_path) + " (BACKUP FAILED)"
        return str(bak_path)

    def read_pending_ops(self, tenant_id: str, user_id: str) -> str:
        path = self._pending_path(tenant_id, user_id)
        if not path.is_file():
            return ""
        try:
            return path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def write_pending_ops(
        self, tenant_id: str, user_id: str, text: str
    ) -> None:
        path = self._pending_path(tenant_id, user_id)
        if not text:
            if path.exists():
                path.unlink(missing_ok=True)
            return
        path.write_text(text, encoding="utf-8")

    @staticmethod
    def truncate(content: str, max_chars: int) -> str:
        if len(content) <= max_chars:
            return content
        suffix = "\n[... truncated ...]"
        if max_chars <= len(suffix):
            return content[: max(0, max_chars)]
        budget = max_chars - len(suffix)
        truncated = content[:budget]
        last_newline = truncated.rfind("\n")
        if last_newline > budget * 0.8:
            truncated = truncated[:last_newline]
        return truncated + suffix

    @staticmethod
    def _compute_hash(content: str) -> str:
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def compose_snapshot(self, context: RequestContext) -> PromptMemorySnapshot:
        memory_content = self.truncate(
            self._load_memory(context.tenant_id), self._hot_memory_max
        )
        user_content = self.truncate(
            self._load_user(context.tenant_id, context.user_id),
            self._user_memory_max,
        )
        combined = (
            f"# SYSTEM MEMORY\n\n{memory_content}\n\n"
            f"# USER PREFERENCES\n\n{user_content}"
        )
        snapshot_hash = self._compute_hash(combined)
        cache_key = f"{context.tenant_id}:{context.user_id}"
        self._snapshot_hash[cache_key] = snapshot_hash
        return PromptMemorySnapshot(
            memory_text=combined,
            hash=snapshot_hash,
            frozen=True,
        )

    @staticmethod
    def _parse_kv_line(line: str) -> Optional[tuple[str, str]]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            return None
        if ": " not in stripped:
            return None
        key, value = stripped.split(": ", 1)
        if not key.strip():
            return None
        return key.strip(), value.strip()

    @staticmethod
    def _apply_kv_updates(
        content: str,
        updates: dict[str, str],
        sources: Optional[dict[str, str]] = None,
    ) -> tuple[str, List[dict]]:
        """Upsert USER 中的 KV 行，保留自由文本与非 KV 行，去除重复 key。"""
        sources = sources or {}
        lines = (content or "").splitlines()
        new_lines: List[str] = []
        seen_keys: set[str] = set()
        old_values: dict[str, str] = {}

        for line in lines:
            parsed = HotMemoryFileAdapter._parse_kv_line(line)
            if parsed is None:
                new_lines.append(line)
                continue
            key, value = parsed
            if key in seen_keys:
                continue
            seen_keys.add(key)
            old_values[key] = value
            if key in updates:
                new_lines.append(f"{key}: {updates[key]}")
            else:
                new_lines.append(line)

        changes: List[dict] = []
        for key, new_val in updates.items():
            old = old_values.get(key)
            if old == new_val:
                continue
            if key not in seen_keys:
                new_lines.append(f"{key}: {new_val}")
            changes.append(
                {
                    "key": key,
                    "old": old,
                    "new": new_val,
                    "source": sources.get(key, "user"),
                }
            )
        return "\n".join(new_lines), changes

    def _apply_user_kv_updates(
        self,
        content: str,
        updates: dict[str, str],
        sources: Optional[dict[str, str]] = None,
    ) -> tuple[str, List[dict]]:
        return self._apply_kv_updates(content, updates, sources)

    def list_user_ids(self, tenant_id: str) -> List[str]:
        tenant_dir = self._store_dir / tenant_id
        if not tenant_dir.is_dir():
            return []
        return sorted(
            path.stem[len("USER_") :]
            for path in tenant_dir.glob("USER_*.md")
            if path.stem.startswith("USER_")
        )

    def strip_user_keys(
        self, tenant_id: str, user_id: str, keys: List[str]
    ) -> int:
        """从 USER 文件移除指定 KV 行，保留自由文本。"""
        remove = {k for k in keys if k}
        if not remove:
            return 0
        current = self._load_user(tenant_id, user_id)
        if not current:
            return 0
        new_lines: List[str] = []
        removed = 0
        seen: set[str] = set()
        for line in current.splitlines():
            parsed = self._parse_kv_line(line)
            if parsed is None:
                new_lines.append(line)
                continue
            key, _ = parsed
            if key in remove:
                if key not in seen:
                    removed += 1
                seen.add(key)
                continue
            if key in seen:
                continue
            seen.add(key)
            new_lines.append(line)
        if removed:
            self._save_user(
                tenant_id,
                user_id,
                self.truncate("\n".join(new_lines), self._user_memory_max),
            )
        return removed

    def merge_user_facts_upsert(
        self,
        tenant_id: str,
        user_id: str,
        deltas: List[MemoryDelta],
    ) -> List[dict]:
        """L4 合并：同 key 覆盖（L4 优先），保留自由文本，返回变更列表供审计。"""
        if not deltas:
            return []
        current = self._load_user(tenant_id, user_id)
        updates = {delta.key: delta.value for delta in deltas}
        sources = {delta.key: delta.source for delta in deltas}
        new_content, changes = self._apply_user_kv_updates(
            current, updates, sources
        )
        if not changes:
            return changes
        updated = self.truncate(new_content, self._user_memory_max)
        self._save_user(tenant_id, user_id, updated)
        return changes

    def apply_delta(
        self,
        tenant_id: str,
        user_id: str,
        delta: MemoryDelta,
    ) -> None:
        if delta.source == "memory":
            current = self._load_memory(tenant_id)
            new_content, _ = self._apply_kv_updates(
                current,
                {delta.key: delta.value},
                {delta.key: delta.source},
            )
            updated = self.truncate(new_content, self._hot_memory_max)
            self._save_memory(tenant_id, updated)
        elif delta.source in ("user", "external"):
            current = self._load_user(tenant_id, user_id)
            new_content, _ = self._apply_user_kv_updates(
                current,
                {delta.key: delta.value},
                {delta.key: delta.source},
            )
            updated = self.truncate(new_content, self._user_memory_max)
            self._save_user(tenant_id, user_id, updated)
        else:
            self._logger.warning("Unknown memory source: %s", delta.source)

    def queue_pending_delta(
        self, tenant_id: str, user_id: str, delta: MemoryDelta
    ) -> None:
        """HITL pending：同 key 以最后一次为准（去重 upsert）。"""
        merged: dict[str, MemoryDelta] = {
            d.key: d for d in self.list_pending_deltas(tenant_id, user_id)
        }
        merged[delta.key] = delta
        path = self._pending_path(tenant_id, user_id)
        lines = [
            json.dumps(
                {"key": d.key, "value": d.value, "source": d.source},
                ensure_ascii=False,
            )
            for d in merged.values()
        ]
        path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def list_pending_deltas(
        self, tenant_id: str, user_id: str
    ) -> List[MemoryDelta]:
        path = self._pending_path(tenant_id, user_id)
        if not path.exists():
            return []
        deltas: List[MemoryDelta] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            deltas.append(
                MemoryDelta(
                    key=data["key"],
                    value=data["value"],
                    source=data.get("source", "user"),
                )
            )
        return deltas

    def replace_pending_deltas(
        self, tenant_id: str, user_id: str, deltas: List[MemoryDelta]
    ) -> None:
        """原子替换待确认队列（失败回写剩余项，避免丢数据）。"""
        path = self._pending_path(tenant_id, user_id)
        if not deltas:
            if path.exists():
                path.unlink(missing_ok=True)
            return
        lines = [
            json.dumps(
                {"key": d.key, "value": d.value, "source": d.source},
                ensure_ascii=False,
            )
            for d in deltas
        ]
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(path)

    def flush_pending_deltas(
        self, tenant_id: str, user_id: str
    ) -> List[MemoryDelta]:
        deltas = self.list_pending_deltas(tenant_id, user_id)
        self.replace_pending_deltas(tenant_id, user_id, [])
        return deltas

    def get_raw_memory(self, tenant_id: str) -> str:
        return self._load_memory(tenant_id)

    def get_raw_user(self, tenant_id: str, user_id: str) -> str:
        return self._load_user(tenant_id, user_id)

    def save_memory(self, tenant_id: str, content: str) -> None:
        self._save_memory(tenant_id, content)

    def save_user(self, tenant_id: str, user_id: str, content: str) -> None:
        self._save_user(tenant_id, user_id, content)

    def clear_user(self, tenant_id: str, user_id: str) -> None:
        path = self._user_path(tenant_id, user_id)
        if path.exists():
            path.unlink()
        pending = self._pending_path(tenant_id, user_id)
        if pending.exists():
            pending.unlink()
        self.invalidate_cache(tenant_id, user_id)

    def invalidate_cache(
        self, tenant_id: str, user_id: Optional[str] = None
    ) -> None:
        self._memory_cache.pop(tenant_id, None)
        if user_id:
            self._user_cache.pop(f"{tenant_id}:{user_id}", None)
        else:
            prefix = f"{tenant_id}:"
            for key in list(self._user_cache):
                if key.startswith(prefix):
                    del self._user_cache[key]

    def get_snapshot_hash(self, tenant_id: str, user_id: str) -> Optional[str]:
        return self._snapshot_hash.get(f"{tenant_id}:{user_id}")

    @property
    def store_dir(self) -> Path:
        return self._store_dir

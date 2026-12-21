"""离线建库索引清单：按文件 MD5 记录已入库文档，支持已索引跳过。"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_log = logging.getLogger("knowledge.rag.index_manifest")

MANIFEST_VERSION = 1


def file_md5_hex(file_path: Path) -> str:
    """计算文件 MD5（二进制流）。"""
    md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(4096)
            if not chunk:
                break
            md5.update(chunk)
    return md5.hexdigest()


def _safe_owner_slug(owner_user_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", (owner_user_id or "").strip())[:24]


def doc_id_from_file_md5(
    file_md5: str, owner_user_id: Optional[str] = None
) -> str:
    """由文件 MD5（及可选用户）生成稳定 doc_id，便于重复建库时 upsert 覆盖。"""
    base = f"doc_{file_md5[:16]}"
    owner = (owner_user_id or "").strip()
    if not owner:
        return base
    return f"{base}_{_safe_owner_slug(owner)}"


def manifest_entry_key(
    file_md5: str, owner_user_id: Optional[str] = None
) -> str:
    """清单桶内键：有归属时 ``user::md5``，否则兼容旧版纯 md5。"""
    owner = (owner_user_id or "").strip()
    if owner:
        return f"{owner}::{file_md5}"
    return file_md5


class IndexManifest:
    """
    持久化清单：{data_dir}/indexed_by_md5.json
    结构: tenants -> tenant_id -> entry_key -> entry
    entry_key 为 file_md5（共享/旧）或 ``owner_user_id::file_md5``（用户私有）。
    """

    def __init__(self, manifest_path: Path):
        self._path = manifest_path
        self._data: Dict[str, Any] = self._load()

    @classmethod
    def for_data_dir(cls, data_dir: Path) -> "IndexManifest":
        return cls(data_dir / "indexed_by_md5.json")

    def _load(self) -> Dict[str, Any]:
        if not self._path.is_file():
            return {"version": MANIFEST_VERSION, "tenants": {}}
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                raw = json.load(f) or {}
            if "tenants" not in raw:
                raw["tenants"] = {}
            raw.setdefault("version", MANIFEST_VERSION)
            return raw
        except (json.JSONDecodeError, OSError) as exc:
            _log.warning("读取索引清单失败，将重建: %s", exc)
            return {"version": MANIFEST_VERSION, "tenants": {}}

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        tmp.replace(self._path)

    def get_entry(
        self,
        tenant_id: str,
        file_md5: str,
        *,
        owner_user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        bucket = self._data.get("tenants", {}).get(tenant_id, {})
        key = manifest_entry_key(file_md5, owner_user_id)
        entry = bucket.get(key)
        if entry is not None:
            return entry
        # 兼容：请求带 owner 时也查找旧版无归属键（仅当内容未按用户拆分时）
        if (owner_user_id or "").strip():
            return None
        return bucket.get(file_md5)

    def is_indexed(
        self,
        tenant_id: str,
        file_md5: str,
        *,
        owner_user_id: Optional[str] = None,
    ) -> bool:
        return self.get_entry(tenant_id, file_md5, owner_user_id=owner_user_id) is not None

    def has_tenant(self, tenant_id: str) -> bool:
        """租户是否已有至少一条索引记录。"""
        return bool(self._data.get("tenants", {}).get(tenant_id))

    def list_tenants(self) -> list[str]:
        """返回至少有一条索引记录的租户 ID（排序后）。"""
        tenants = self._data.get("tenants") or {}
        out: list[str] = []
        for tid, bucket in tenants.items():
            if isinstance(bucket, dict) and bucket:
                out.append(str(tid))
        return sorted(out)

    def tenant_doc_count(self, tenant_id: str) -> int:
        bucket = self._data.get("tenants", {}).get(tenant_id) or {}
        return len(bucket) if isinstance(bucket, dict) else 0

    def matches_index_config(
        self,
        tenant_id: str,
        file_md5: str,
        *,
        model_version: str,
        config_hash: str,
        owner_user_id: Optional[str] = None,
    ) -> bool:
        """文件 MD5 已索引且 model_version / config_hash 与当前配置一致。"""
        entry = self.get_entry(tenant_id, file_md5, owner_user_id=owner_user_id)
        if entry is None:
            return False
        if entry.get("model_version") != model_version:
            return False
        stored_hash = entry.get("config_hash")
        if stored_hash is None:
            return False
        return stored_hash == config_hash

    def register(
        self,
        tenant_id: str,
        file_md5: str,
        *,
        doc_id: str,
        source_path: str,
        model_version: str,
        config_hash: str,
        chunk_count: int = 0,
        vectors_written: int = 0,
        chunk_fingerprints: Optional[Dict[str, str]] = None,
        owner_user_id: Optional[str] = None,
    ) -> None:
        tenants = self._data.setdefault("tenants", {})
        bucket = tenants.setdefault(tenant_id, {})
        key = manifest_entry_key(file_md5, owner_user_id)
        entry: Dict[str, Any] = {
            "doc_id": doc_id,
            "source_path": source_path,
            "file_md5": file_md5,
            "model_version": model_version,
            "config_hash": config_hash,
            "chunk_count": chunk_count,
            "vectors_written": vectors_written,
            "indexed_at": datetime.now(timezone.utc).isoformat(),
        }
        owner = (owner_user_id or "").strip()
        if owner:
            entry["owner_user_id"] = owner
        if chunk_fingerprints:
            entry["chunk_fingerprints"] = dict(chunk_fingerprints)
        bucket[key] = entry
        self.save()

    def remove(
        self,
        tenant_id: str,
        file_md5: str,
        *,
        owner_user_id: Optional[str] = None,
    ) -> None:
        tenants = self._data.get("tenants", {})
        bucket = tenants.get(tenant_id, {})
        key = manifest_entry_key(file_md5, owner_user_id)
        if key in bucket:
            del bucket[key]
            self.save()

    def list_entries(
        self,
        tenant_id: str,
        *,
        owner_user_id: Optional[str] = None,
        include_shared: bool = False,
        cross_user: bool = False,
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """列出租户下文档；(entry_key, entry)。

        - cross_user=True：全部
        - 否则：当前用户私有；（可选）无归属旧文档已默认不展示
        """
        bucket = self._data.get("tenants", {}).get(tenant_id, {}) or {}
        viewer = (owner_user_id or "").strip()
        out: List[Tuple[str, Dict[str, Any]]] = []
        for key, entry in bucket.items():
            if not isinstance(entry, dict):
                continue
            owner = str(entry.get("owner_user_id") or "").strip()
            if cross_user:
                out.append((key, dict(entry)))
                continue
            if owner and viewer and owner == viewer:
                out.append((key, dict(entry)))
            elif not owner and include_shared:
                out.append((key, dict(entry)))
        return out

    def iter_unowned_entries(self) -> List[Tuple[str, str, Dict[str, Any]]]:
        """所有无 owner_user_id 的条目：(tenant_id, entry_key, entry)。"""
        out: List[Tuple[str, str, Dict[str, Any]]] = []
        for tid, bucket in (self._data.get("tenants") or {}).items():
            if not isinstance(bucket, dict):
                continue
            for key, entry in bucket.items():
                if not isinstance(entry, dict):
                    continue
                if str(entry.get("owner_user_id") or "").strip():
                    continue
                out.append((str(tid), str(key), dict(entry)))
        return out

    def purge_unowned_from_manifest(self) -> int:
        """从清单删除无归属条目，返回删除条数。"""
        removed = 0
        tenants = self._data.setdefault("tenants", {})
        for tid in list(tenants.keys()):
            bucket = tenants.get(tid) or {}
            drop = [
                k
                for k, e in bucket.items()
                if isinstance(e, dict) and not str(e.get("owner_user_id") or "").strip()
            ]
            for k in drop:
                del bucket[k]
                removed += 1
            if not bucket:
                del tenants[tid]
        if removed:
            self.save()
        return removed

    def find_by_doc_id(
        self,
        tenant_id: str,
        doc_id: str,
    ) -> Optional[tuple[str, Dict[str, Any]]]:
        """按 doc_id 反查 manifest 条目，返回 (file_md5, entry)。"""
        bucket = self._data.get("tenants", {}).get(tenant_id, {})
        for _key, entry in bucket.items():
            if entry.get("doc_id") == doc_id:
                return str(entry.get("file_md5") or _key), dict(entry)
        return None

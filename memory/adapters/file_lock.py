# -*- coding: utf-8 -*-
"""跨进程文件锁（L1 热记忆多实例安全写），同一线程内可重入。"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

_local = threading.local()


def _held_locks() -> dict[str, int]:
    held = getattr(_local, "held", None)
    if held is None:
        held = {}
        _local.held = held
    return held


@contextmanager
def file_lock(path: Path, *, exclusive: bool = False) -> Iterator[None]:
    """POSIX fcntl 文件锁；同线程同路径可重入，不支持时无锁直通。"""
    lock_path = path.with_suffix(path.suffix + ".lock")
    try:
        key: Optional[str] = str(lock_path.resolve())
    except OSError:
        key = str(lock_path)
    held = _held_locks()
    if key in held:
        held[key] += 1
        try:
            yield
        finally:
            held[key] -= 1
            if held[key] <= 0:
                held.pop(key, None)
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+")
    locked = False
    try:
        try:
            import fcntl

            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            fcntl.flock(fh.fileno(), mode)
            locked = True
        except (ImportError, OSError, AttributeError):
            pass
        held[key] = 1
        yield
    finally:
        held.pop(key, None)
        if locked:
            try:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except (ImportError, OSError, AttributeError):
                pass
        fh.close()
        if exclusive and lock_path.exists() and lock_path.stat().st_size == 0:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass

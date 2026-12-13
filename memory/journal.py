"""Serialize journal updates and publish complete memory snapshots."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path


@contextmanager
def journal_lock(path: Path, *, shared: bool = False):
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield


def publish_snapshot(path: Path, data) -> None:
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

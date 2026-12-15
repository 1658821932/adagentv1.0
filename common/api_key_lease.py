"""Cross-process, crash-safe, request-level API key lease pool using POSIX flock.

Each `os.open()` produces an independent open file description on Linux, so
`fcntl.flock()` enforces mutual exclusion across BOTH sibling threads in the
same process and separate subprocesses (e.g. Tool 04 threads + Tool 05
subprocesses). On process crash or SIGKILL, the OS kernel automatically
releases all held locks and high-priority waiter markers.

Disabled (no-op yielding `(preferred_slot, 0.0)`) whenever
`ADAGENT_API_KEY_LEASE_DIR` is unset or empty.
"""
from __future__ import annotations

import fcntl
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

LEASE_DIR_ENV = "ADAGENT_API_KEY_LEASE_DIR"
LEASE_SLOTS_ENV = "ADAGENT_API_KEY_LEASE_SLOTS"
LEASE_PER_KEY_ENV = "ADAGENT_API_KEY_LEASE_PER_KEY"
LEASE_PRIORITY_ENV = "ADAGENT_API_KEY_LEASE_PRIORITY"
LEASE_LOW_PROMOTE_ENV = "ADAGENT_API_KEY_LEASE_LOW_PROMOTE_SECONDS"
DEFAULT_LOW_PROMOTE_SECONDS = 60.0

QUOTA_ERROR_MARKERS = (
    "token quota is not enough",
    "remain quota",
    "insufficient_balance",
    "insufficient balance",
    "insufficient_quota",
    "insufficient quota",
    "quota exceeded",
    "exceeded your current quota",
    "arrearage",
    "out of credit",
    "credit balance",
    "payment required",
    "status code: 402",
    "status_code=402",
    "http 402",
    "error code: 402",
    "allapikeysexhaustederror",
    "all api key slots are quarantined",
    "余额不足",
    "欠费",
)

_LOCAL_QUARANTINED_LOCK = threading.Lock()
_LOCAL_QUARANTINED_SLOTS: set[int] = set()


class AllApiKeysExhaustedError(RuntimeError):
    """Raised when every configured API key slot has been quarantined for quota/balance exhaustion."""


def is_quota_or_balance_error(err: object) -> bool:
    """Return True if an exception, dict, or message signals API quota/balance exhaustion."""
    if err is None:
        return False
    if isinstance(err, AllApiKeysExhaustedError):
        return True
    parts: list[str] = []
    if isinstance(err, BaseException):
        status = getattr(err, "status_code", None)
        if status == 402:
            return True
        parts.append(str(err))
        body = getattr(err, "body", None)
        if body is not None:
            parts.append(str(body))
        cause = err.__cause__ or err.__context__
        if cause is not None and cause is not err:
            parts.append(str(cause))
            cbody = getattr(cause, "body", None)
            if cbody is not None:
                parts.append(str(cbody))
    else:
        parts.append(str(err))
    text = " ".join(parts).lower()
    return any(marker in text for marker in QUOTA_ERROR_MARKERS)


def _resolve_lease_dir(lease_dir: str | Path | None = None) -> Path | None:
    raw = str(lease_dir) if lease_dir is not None else (os.getenv(LEASE_DIR_ENV) or "").strip()
    return Path(raw) if raw else None


def quarantine_api_key_slot(
    slot: int | None,
    *,
    reason: str = "",
    lease_dir: str | Path | None = None,
) -> bool:
    """Mark one API key slot as quota-exhausted across threads and processes."""
    if slot is None:
        return False
    idx = int(slot)
    if idx < 0:
        return False
    with _LOCAL_QUARANTINED_LOCK:
        _LOCAL_QUARANTINED_SLOTS.add(idx)
    base = _resolve_lease_dir(lease_dir)
    if base is not None:
        try:
            base.mkdir(parents=True, exist_ok=True)
            marker = base / f"slot_{idx}.quarantined"
            tmp = base / f"slot_{idx}.{os.getpid()}.{threading.get_ident()}.tmp"
            tmp.write_text(f"{time.time():.3f}\n{str(reason)[:240]}\n", encoding="utf-8")
            os.replace(tmp, marker)
        except OSError:
            pass
    return True


def get_quarantined_slots(*, lease_dir: str | Path | None = None) -> set[int]:
    """Return the set of currently quarantined API key slot indices."""
    with _LOCAL_QUARANTINED_LOCK:
        quarantined = set(_LOCAL_QUARANTINED_SLOTS)
    base = _resolve_lease_dir(lease_dir)
    if base is not None and base.is_dir():
        try:
            for entry in os.scandir(base):
                if entry.name.startswith("slot_") and entry.name.endswith(".quarantined"):
                    mid = entry.name[len("slot_"):-len(".quarantined")]
                    if mid.isdigit():
                        quarantined.add(int(mid))
        except OSError:
            pass
    return quarantined


def clear_quarantined_slots(*, lease_dir: str | Path | None = None) -> None:
    """Clear in-process and on-disk quarantined API key slot markers."""
    with _LOCAL_QUARANTINED_LOCK:
        _LOCAL_QUARANTINED_SLOTS.clear()
    base = _resolve_lease_dir(lease_dir)
    if base is not None and base.is_dir():
        try:
            for entry in os.scandir(base):
                if entry.name.startswith("slot_") and entry.name.endswith(".quarantined"):
                    try:
                        os.unlink(entry.path)
                    except OSError:
                        pass
        except OSError:
            pass


def _float_env(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _int_env(name: str, default: int, *, minimum: int = 0) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _has_live_high_waiter(lease_dir: Path) -> bool:
    """Return True if any live thread/process holds a high-priority waiter lock."""
    try:
        entries = list(os.scandir(lease_dir))
    except OSError:
        return False
    for entry in entries:
        if not (entry.name.startswith("hw_") and entry.name.endswith(".wait")):
            continue
        fd = -1
        try:
            fd = os.open(entry.path, os.O_RDWR)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        except OSError:
            continue
        else:
            # Lock succeeded -> stale orphan from a crashed process; reap it.
            try:
                os.unlink(entry.path)
            except OSError:
                pass
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return False


def _try_lock_slot(lease_dir: Path, num_slots: int, per_key_limit: int, order: list[int]) -> tuple[int, int] | None:
    """Try non-blocking flock across `(slot, replica)` preferring least-loaded replica index first."""
    for replica in range(per_key_limit):
        for slot in order:
            lock_path = lease_dir / f"slot_{slot}_{replica}.lock"
            fd = -1
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return slot, fd
            except BlockingIOError:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            except OSError:
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
    return None


@contextmanager
def acquire_api_key_lease(
    *,
    priority: str | None = None,
    preferred_slot: int | None = None,
    num_slots: int | None = None,
    per_key_limit: int | None = None,
    lease_dir: str | Path | None = None,
    poll_interval_s: float = 0.05,
    low_promote_seconds: float | None = None,
) -> Iterator[tuple[int | None, float]]:
    """Acquire an API key slot for the duration of a single LLM HTTP attempt.

    Yields `(leased_slot, wait_seconds)`. When request-level leasing is disabled
    (no lease directory configured or `per_key_limit <= 0`), yields
    `(preferred_slot, 0.0)` without touching the filesystem.
    """
    raw_dir = str(lease_dir) if lease_dir is not None else (os.getenv(LEASE_DIR_ENV) or "").strip()
    if not raw_dir:
        slots_local = max(1, int(num_slots)) if num_slots is not None else 1
        quarantined_local = get_quarantined_slots(lease_dir=None)
        if slots_local > 1 and quarantined_local:
            start_local = (int(preferred_slot) % slots_local) if preferred_slot is not None else 0
            healthy_local = [(start_local + o) % slots_local for o in range(slots_local) if (start_local + o) % slots_local not in quarantined_local]
            if not healthy_local:
                raise AllApiKeysExhaustedError(f"All {slots_local} API key slots are quarantined/exhausted")
            yield healthy_local[0], 0.0
            return
        yield preferred_slot, 0.0
        return

    cap = _int_env(LEASE_PER_KEY_ENV, 1, minimum=0) if per_key_limit is None else max(0, int(per_key_limit))
    if cap <= 0:
        yield preferred_slot, 0.0
        return

    slots = _int_env(LEASE_SLOTS_ENV, 1, minimum=1) if num_slots is None else max(1, int(num_slots))
    prio = (priority or os.getenv(LEASE_PRIORITY_ENV) or "low").strip().lower()
    is_high = prio in ("high", "tool05", "tool01", "1", "true")
    promote_after_s = (
        max(0.0, float(low_promote_seconds))
        if low_promote_seconds is not None
        else _float_env(LEASE_LOW_PROMOTE_ENV, DEFAULT_LOW_PROMOTE_SECONDS, minimum=0.0)
    )

    base = Path(raw_dir)
    base.mkdir(parents=True, exist_ok=True)

    start_idx = (int(preferred_slot) % slots) if preferred_slot is not None else ((os.getpid() + threading.get_ident()) % slots)
    base_order = [(start_idx + offset) % slots for offset in range(slots)]

    wait_started = time.monotonic()
    waiter_path: Path | None = None
    waiter_fd = -1
    held_fd = -1
    leased_slot = start_idx

    try:
        if is_high:
            waiter_name = f"hw_{os.getpid()}_{threading.get_ident()}_{time.monotonic_ns()}.wait"
            waiter_path = base / waiter_name
            waiter_fd = os.open(str(waiter_path), os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(waiter_fd, fcntl.LOCK_EX)

        sleep_s = max(0.005, float(poll_interval_s))
        while True:
            quarantined = get_quarantined_slots(lease_dir=base)
            order = [s for s in base_order if s not in quarantined]
            if not order:
                raise AllApiKeysExhaustedError(f"All {slots} API key slots are quarantined/exhausted")
            aged_in = (promote_after_s > 0.0) and ((time.monotonic() - wait_started) >= promote_after_s)
            if is_high or aged_in or not _has_live_high_waiter(base):
                acquired = _try_lock_slot(base, slots, cap, order)
                if acquired is not None:
                    leased_slot, held_fd = acquired
                    break
            time.sleep(sleep_s)
    finally:
        if waiter_fd >= 0:
            try:
                if waiter_path is not None:
                    os.unlink(str(waiter_path))
            except OSError:
                pass
            try:
                fcntl.flock(waiter_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(waiter_fd)
            except OSError:
                pass

    wait_seconds = max(0.0, time.monotonic() - wait_started)
    try:
        yield leased_slot, wait_seconds
    finally:
        if held_fd >= 0:
            try:
                fcntl.flock(held_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(held_fd)
            except OSError:
                pass

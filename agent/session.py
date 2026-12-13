"""Append-only conversational session store modeled after piagent SessionManager."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid4().hex[:12]


class SessionManager:
    """Append-only JSONL session log holding user, assistant, tool_result, and compaction entries."""

    def __init__(self, session_path: Path | str | None = None):
        self.session_path = Path(session_path) if session_path else None
        self.entries: list[dict[str, Any]] = []
        self.source_failure_bev: str | None = None
        if self.session_path is not None:
            self.session_path.parent.mkdir(parents=True, exist_ok=True)
            if self.session_path.is_file():
                self._load_existing()

    def _load_existing(self) -> None:
        self.entries = []
        for raw in self.session_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            entry = json.loads(line)
            self.entries.append(entry)
            self._track_pinned_images(entry)

    def _track_pinned_images(self, entry: dict[str, Any]) -> None:
        if entry.get("type") == "tool_result":
            for label, path in entry.get("images") or []:
                if label == "source_failure_bev" and path:
                    self.source_failure_bev = str(path)

    def _append(self, entry: dict[str, Any]) -> dict[str, Any]:
        parent_id = self.entries[-1]["id"] if self.entries else None
        record = {
            "id": _new_id(),
            "parent_id": parent_id,
            "timestamp": _now_iso(),
            **entry,
        }
        self.entries.append(record)
        self._track_pinned_images(record)
        if self.session_path is not None:
            with self.session_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def append_user(self, text: str, *, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        entry: dict[str, Any] = {"type": "user", "content": text}
        if meta:
            entry["meta"] = meta
        return self._append(entry)

    def append_assistant(
        self,
        message: dict[str, Any],
        *,
        usage: dict[str, Any] | None = None,
        step: int | None = None,
    ) -> dict[str, Any]:
        clean_msg: dict[str, Any] = {"role": "assistant"}
        if message.get("content") is not None:
            clean_msg["content"] = message["content"]
        if message.get("tool_calls"):
            clean_msg["tool_calls"] = message["tool_calls"]
        entry: dict[str, Any] = {"type": "assistant", "message": clean_msg}
        if usage:
            entry["usage"] = usage
        if step is not None:
            entry["step"] = step
        return self._append(entry)

    def append_tool_result(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        content: str,
        is_error: bool = False,
        result_ref: str | None = None,
        images: list[tuple[str, str]] | None = None,
        step: int | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "type": "tool_result",
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "content": content,
            "is_error": bool(is_error),
        }
        if result_ref:
            entry["result_ref"] = str(result_ref)
        if images:
            entry["images"] = [[label, str(path)] for label, path in images]
        if step is not None:
            entry["step"] = step
        return self._append(entry)

    def append_compaction(
        self,
        *,
        summary: str,
        first_kept_entry_id: str,
        tokens_before: int,
    ) -> dict[str, Any]:
        return self._append({
            "type": "compaction",
            "summary": summary,
            "first_kept_entry_id": first_kept_entry_id,
            "tokens_before": int(tokens_before),
        })

    def active_slice(self) -> tuple[str | None, list[dict[str, Any]]]:
        """Return (latest_compaction_summary, active_entries_since_cut_point)."""
        comp_idx = None
        for i in range(len(self.entries) - 1, -1, -1):
            if self.entries[i].get("type") == "compaction":
                comp_idx = i
                break
        if comp_idx is None:
            return None, list(self.entries)
        comp = self.entries[comp_idx]
        first_kept_id = comp.get("first_kept_entry_id")
        kept_start = comp_idx + 1
        if first_kept_id:
            for i, e in enumerate(self.entries):
                if e.get("id") == first_kept_id:
                    kept_start = i
                    break
        active = [e for e in self.entries[kept_start:] if e.get("type") != "compaction"]
        return comp.get("summary"), active

    def last_usage_info(self) -> tuple[int | None, int | None]:
        """Return (total_tokens, entry_index_in_active) for the latest assistant entry with usage."""
        _, active = self.active_slice()
        for idx in range(len(active) - 1, -1, -1):
            usage = active[idx].get("usage")
            if isinstance(usage, dict):
                total = usage.get("total_tokens")
                if total is None and usage.get("prompt_tokens") is not None:
                    total = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
                if total is not None and int(total) > 0:
                    return int(total), idx
        return None, None

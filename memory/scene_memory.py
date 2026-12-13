"""M1: Base-Scene Entity Memory (Road/Ego Facts + Per-Case Edit & Post-RLFT Rescue History).

Design principle (non-blocking, non-heuristic):
  - Does NOT hard-block base tokens or apply magic weighting formulas.
  - Maintains structured facts per `base_token`:
      1. `scene_facts`: road/environment info + ego kinematics (v0, speed range, maneuver, deletable/static obstacle counts)
      2. `history`: per-case edit outcomes ({failure_driver, scenario_pattern, exec_ok, rescued, post_pdm, note})
         + aggregate exec/rescue stats.
  - Used at Tool 03 (attached to all Top-4 reranked candidates so the Main Agent can autonomously select the best base)
    and lightly echoed at Tool 04 (pitfall reminders if previously edited).
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

from memory.journal import journal_lock, publish_snapshot
from typing import Any

DEFAULT_STORE_DIR = Path(__file__).resolve().parent / "store"


def is_scene_memory_enabled() -> bool:
    return os.getenv("ADAGENT_MEMORY_SCENE", "1").strip().lower() not in ("0", "false", "no", "off")


def _norm_token(tok: str | None) -> str:
    s = str(tok or "").strip()
    return s.split("-")[-1] if "-" in s else s


def extract_ego_facts_from_frames(frames_path: Path | str) -> dict[str, Any]:
    """Compute ego initial speed, speed range, and coarse maneuver from a base scene frames.json."""
    p = Path(frames_path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    frames = data if isinstance(data, list) else (data.get("frames") or [])
    if len(frames) < 2:
        return {}

    speeds: list[float] = []
    yaws: list[float] = []
    for i, fr in enumerate(frames):
        ego = fr.get("ego") or fr.get("ego_pose") or {}
        if not isinstance(ego, dict):
            continue
        pos = ego.get("translation") or ego.get("position")
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            if i > 0:
                prev = (frames[i - 1].get("ego") or frames[i - 1].get("ego_pose") or {})
                p0 = prev.get("translation") or prev.get("position")
                ts0 = frames[i - 1].get("timestamp")
                ts1 = fr.get("timestamp")
                if isinstance(p0, (list, tuple)) and len(p0) >= 2:
                    dt = 0.5
                    if ts0 is not None and ts1 is not None:
                        raw_dt = abs(float(ts1) - float(ts0))
                        dt = raw_dt / 1e6 if raw_dt > 100 else (raw_dt if raw_dt > 1e-3 else 0.5)
                    dx = float(pos[0]) - float(p0[0])
                    dy = float(pos[1]) - float(p0[1])
                    speeds.append(math.hypot(dx, dy) / max(1e-3, dt))
        rot = ego.get("rotation")
        if isinstance(rot, (list, tuple)) and len(rot) == 4:
            w, x, y, z = [float(v) for v in rot]
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            yaws.append(yaw)
        elif ego.get("heading") is not None:
            yaws.append(float(ego["heading"]))

    out: dict[str, Any] = {}
    if speeds:
        out["ego_v0_mps"] = round(speeds[0], 2)
        out["ego_speed_range_mps"] = [round(min(speeds), 2), round(max(speeds), 2)]
    if yaws and len(yaws) >= 2:
        dyaw = math.atan2(math.sin(yaws[-1] - yaws[0]), math.cos(yaws[-1] - yaws[0]))
        deg = math.degrees(dyaw)
        mean_v = sum(speeds) / len(speeds) if speeds else 0.0
        if mean_v < 0.5:
            man = "stopped"
        elif deg > 18.0:
            man = f"left_turn({deg:+.0f}deg)"
        elif deg < -18.0:
            man = f"right_turn({deg:+.0f}deg)"
        else:
            man = "straight"
        out["ego_maneuver"] = man
    return out


class SceneMemory:
    def __init__(self, store_dir: Path | str | None = None):
        self.store_dir = Path(store_dir or os.environ.get("ADAGENT_MEMORY_STORE_DIR", DEFAULT_STORE_DIR))
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.store_dir / "scene_events.jsonl"
        self.profiles_path = self.store_dir / "scene_profiles.json"

    def _append_event(self, ev: dict[str, Any]) -> None:
        rec = dict(ev)
        rec.setdefault("ts", round(time.time(), 2))
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def load_events(self) -> list[dict[str, Any]]:
        with journal_lock(self.events_path, shared=True):
            return self._load_events()

    def _load_events(self) -> list[dict[str, Any]]:
        if not self.events_path.is_file():
            return []
        return [json.loads(l) for l in self.events_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def record_scene_facts(
        self,
        *,
        base_token: str,
        scene_facts: dict[str, Any],
        round_id: str = "live",
    ) -> dict[str, Any] | None:
        """Record intrinsic road & ego facts for a base scene (called at Tool 04 or offline pre-index)."""
        bt = _norm_token(base_token)
        clean = {k: v for k, v in (scene_facts or {}).items() if v is not None and v != ""}
        if not bt or not clean:
            return None
        ev = {
            "event_type": "scene_facts",
            "round_id": round_id,
            "base_token": bt,
            "scene_facts": clean,
        }
        with journal_lock(self.events_path):
            self._append_event(ev)
            self._rebuild_profiles()
        return ev

    def record_exec(
        self,
        *,
        base_token: str,
        exec_success: bool,
        failure_driver: str = "unknown",
        scenario_pattern: str = "",
        src_token: str = "",
        pitfall: str | None = None,
        note: str | None = None,
        round_id: str = "live",
    ) -> dict[str, Any]:
        """Online execution signal: record edit outcome and specific failure/pitfall note."""
        bt = _norm_token(base_token)
        ev = {
            "event_type": "exec",
            "round_id": round_id,
            "base_token": bt,
            "src_token": _norm_token(src_token),
            "failure_driver": str(failure_driver or "unknown"),
            "scenario_pattern": str(scenario_pattern or "").strip(),
            "exec_success": bool(exec_success),
            "note": (note or pitfall or "").strip()[:160] or None,
        }
        with journal_lock(self.events_path):
            self._append_event(ev)
            self._rebuild_profiles()
        return ev

    def backfill_eval(
        self,
        *,
        eval_csv: Path | str,
        pairs: list[tuple[str, str]],
        round_id: str,
        rescue_threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Delayed post-RLFT signal: backfill whether training on `base_token` rescued `src_token`."""
        pdm_map: dict[str, float] = {}
        with Path(eval_csv).open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tok = _norm_token(row.get("scene_token") or row.get("token"))
                val = row.get("pdm_score") or row.get("score")
                if tok and val is not None:
                    try:
                        pdm_map[tok] = float(val)
                    except ValueError:
                        pass

        with journal_lock(self.events_path):
            events = self._load_events()
            seen = {(e.get("src_token"), e.get("base_token")) for e in events
                    if e.get("event_type") == "train_backfill" and e.get("round_id") == round_id}
            backfilled = 0
            rescued_cnt = 0
            for src_tok, base_tok in pairs:
                st, bt = _norm_token(src_tok), _norm_token(base_tok)
                if not bt or st not in pdm_map:
                    continue
                if (st, bt) in seen or not 0 <= pdm_map[st] <= 1:
                    continue
                seen.add((st, bt))
                post_pdm = pdm_map[st]
                rescued = post_pdm >= rescue_threshold
                self._append_event({
                    "event_type": "train_backfill",
                    "round_id": round_id,
                    "base_token": bt,
                    "src_token": st,
                    "post_pdm": round(post_pdm, 5),
                    "rescued": rescued,
                })
                backfilled += 1
                if rescued:
                    rescued_cnt += 1

            profiles = self._rebuild_profiles()
        return {
            "round_id": round_id,
            "backfilled": backfilled,
            "rescued": rescued_cnt,
            "rescue_rate": round(rescued_cnt / max(1, backfilled), 4),
            "total_profiles": len(profiles),
        }

    def rebuild_profiles(self) -> dict[str, dict[str, Any]]:
        with journal_lock(self.events_path):
            return self._rebuild_profiles()

    def _rebuild_profiles(self) -> dict[str, dict[str, Any]]:
        agg: dict[str, dict[str, Any]] = defaultdict(lambda: {
            "scene_facts": {},
            "exec_attempts": 0,
            "exec_successes": 0,
            "trained_count": 0,
            "rescued_count": 0,
            "history": [],
            "rescue_by_src": {},
        })

        for ev in self._load_events():
            bt = _norm_token(ev.get("base_token"))
            if not bt:
                continue
            a = agg[bt]
            et = ev.get("event_type")
            if et == "scene_facts":
                for k, v in (ev.get("scene_facts") or {}).items():
                    if v is not None and v != "":
                        a["scene_facts"][k] = v
            elif et == "exec":
                a["exec_attempts"] += 1
                ok = bool(ev.get("exec_success"))
                if ok:
                    a["exec_successes"] += 1
                rec = {
                    "failure_driver": ev.get("failure_driver") or "unknown",
                    "scenario_pattern": ev.get("scenario_pattern") or "",
                    "src_token": _norm_token(ev.get("src_token")),
                    "exec_ok": ok,
                    "rescued": None,
                    "post_pdm": None,
                    "note": ev.get("note") or ev.get("pitfall"),
                }
                a["history"].append(rec)
            elif et == "train_backfill":
                a["trained_count"] += 1
                rescued = bool(ev.get("rescued"))
                if rescued:
                    a["rescued_count"] += 1
                st = _norm_token(ev.get("src_token"))
                if st:
                    a["rescue_by_src"][st] = (rescued, ev.get("post_pdm"))

        profiles: dict[str, dict[str, Any]] = {}
        for bt, a in sorted(agg.items()):
            # Link rescue outcomes onto matching history entries
            for rec in a["history"]:
                st = rec.get("src_token")
                if st and st in a["rescue_by_src"]:
                    rec["rescued"], rec["post_pdm"] = a["rescue_by_src"][st]
            exec_rate = round(a["exec_successes"] / a["exec_attempts"], 3) if a["exec_attempts"] > 0 else None
            rescue_rate = round(a["rescued_count"] / a["trained_count"], 3) if a["trained_count"] > 0 else None
            # Keep compact recent history (last 6 attempts, drop empty fields)
            compact_hist = []
            for rec in a["history"][-6:]:
                item = {
                    "driver": rec["failure_driver"],
                    "exec_ok": rec["exec_ok"],
                }
                if rec.get("scenario_pattern"):
                    item["pattern"] = rec["scenario_pattern"]
                if rec.get("rescued") is not None:
                    item["rescued"] = rec["rescued"]
                    if rec.get("post_pdm") is not None:
                        item["post_pdm"] = rec["post_pdm"]
                if rec.get("note"):
                    item["note"] = rec["note"]
                compact_hist.append(item)

            profiles[bt] = {
                "base_token": bt,
                "scene_facts": a["scene_facts"],
                "exec_attempts": a["exec_attempts"],
                "exec_successes": a["exec_successes"],
                "exec_pass_rate": exec_rate,
                "trained_count": a["trained_count"],
                "rescued_count": a["rescued_count"],
                "rescue_rate": rescue_rate,
                "recent_history": compact_hist,
            }

        publish_snapshot(self.profiles_path, profiles)
        return profiles

    def load_profiles(self) -> dict[str, dict[str, Any]]:
        if not self.profiles_path.is_file():
            return self.rebuild_profiles()
        return json.loads(self.profiles_path.read_text(encoding="utf-8"))

    def lookup(self, base_token: str) -> dict[str, Any] | None:
        return self.load_profiles().get(_norm_token(base_token))

    def lookup_for_selection(self, base_token: str) -> dict[str, Any]:
        """Compact profile attached to each Top-4 candidate at Tool 03 for autonomous LLM selection."""
        bt = _norm_token(base_token)
        prof = self.lookup(bt)
        if not prof:
            return {"status": "unseen_base_scene", "note": "No prior facts or edit history yet."}
        out: dict[str, Any] = {"status": "known_base_scene"}
        if prof.get("scene_facts"):
            out["scene_facts"] = prof["scene_facts"]
        if prof.get("exec_attempts", 0) > 0 or prof.get("trained_count", 0) > 0:
            out["stats"] = {
                "exec": str(prof["exec_successes"]) + "/" + str(prof["exec_attempts"]) if prof["exec_attempts"] else "0/0",
                "rescue": str(prof["rescued_count"]) + "/" + str(prof["trained_count"]) if prof["trained_count"] else "untrained",
            }
        if prof.get("recent_history"):
            out["recent_history"] = prof["recent_history"][-3:]
        return out

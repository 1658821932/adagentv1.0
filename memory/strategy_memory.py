"""M2: Standardized 7-Slot Strategy & Reasoning Memory (PEGASUS/NHTSA-aligned + Dual-Signal Utility).

Simple, structured, zero-bloat design:
  - Every event is standardized into 7 slots:
      environment, road, ego_lane, other_lane, ego_action, other_action, outcome
  - Cards auto-consolidate by canonical key:
      (failure_driver, road, other_lane, ego_action, other_action, outcome)
  - Retrieval uses hard gate on `failure_driver` + transparent 7-slot similarity x dual_utility.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from memory.journal import journal_lock, publish_snapshot
from typing import Any

DEFAULT_STORE_DIR = Path(__file__).resolve().parent / "store"

EVENT_SLOTS: tuple[str, ...] = (
    "environment", "road", "ego_lane", "other_lane", "ego_action", "other_action", "outcome",
)
SLOT_WEIGHTS: dict[str, float] = {
    "outcome": 0.25,
    "other_lane": 0.20,
    "other_action": 0.20,
    "ego_action": 0.15,
    "road": 0.10,
    "ego_lane": 0.07,
    "environment": 0.03,
}

CONTROLLED_VOCAB_PROMPT = (
    "7 个标准槽位（优先从推荐词表中选，遇罕见长尾可写简短英文 snake_case）：\n"
    "- environment: day_clear | day_overcast | dusk | night | rain_wet\n"
    "- road: straight_multi_lane | straight_two_lane | straight_narrow | curve_left | curve_right | intersection_4way | intersection_t | fork_merge\n"
    "- ego_lane: middle_lane | rightmost_lane | leftmost_lane | single_lane | curb_adjacent | intersection_entry\n"
    "- other_lane: none | same_lane_ahead | adjacent_right | adjacent_left | cross_right | cross_left | oncoming | same_lane_behind\n"
    "- ego_action: launch_accel | slow_cruise | mid_high_straight | left_turn | right_turn | lane_change_left | lane_change_right | swerve_avoid\n"
    "- other_action: none | stopped | slow_cruise | hard_brake | cut_in_left | cut_in_right | cross_fast | oncoming_encroach | parked_block\n"
    "- outcome: rear_end_collision | cutin_collision | cross_tbone_collision | sideswipe_collision | head_on_collision | static_collision | depart_right_curb | depart_left_curb | depart_outer_curve"
)


def is_strategy_memory_enabled() -> bool:
    return os.getenv("ADAGENT_MEMORY_STRATEGY", "1").strip().lower() not in ("0", "false", "no", "off")


def is_dual_signal_enabled() -> bool:
    return os.getenv("ADAGENT_MEMORY_DUAL_SIGNAL", "1").strip().lower() not in ("0", "false", "no", "off")


def _smooth_rate(ok: int, total: int, prior_p: float = 0.5, prior_n: float = 2.0) -> float:
    return round((ok + prior_p * prior_n) / max(1e-9, total + prior_n), 4)


def normalize_event(raw: dict[str, Any] | None) -> dict[str, str]:
    d = raw if isinstance(raw, dict) else {}
    return {k: str(d.get(k) or "unknown").strip().lower().replace(" ", "_") for k in EVENT_SLOTS}


def canonical_pattern_from_event(ev: dict[str, str]) -> str:
    """Deterministic canonical label from the 5 core interaction slots (prevents synonym fragmentation)."""
    return (
        f"{ev.get('road', 'unknown')} | "
        f"ego:{ev.get('ego_action', 'unknown')} | "
        f"other:{ev.get('other_lane', 'none')}:{ev.get('other_action', 'none')} -> "
        f"{ev.get('outcome', 'unknown')}"
    )


def compute_event_similarity(ev_a: dict[str, str], ev_b: dict[str, str]) -> float:
    """Weighted exact-slot similarity across the 7 standardized slots in [0, 1]."""
    score = 0.0
    for slot, w in SLOT_WEIGHTS.items():
        va = str(ev_a.get(slot) or "").strip().lower()
        vb = str(ev_b.get(slot) or "").strip().lower()
        if not va or not vb or va == "unknown" or vb == "unknown":
            continue
        if va == vb:
            score += w
        elif va.split("_")[0] == vb.split("_")[0] and va.split("_")[0] in ("straight", "curve", "intersection", "adjacent", "cross", "cut", "depart"):
            # Mild partial credit for same family (e.g. straight_multi_lane vs straight_two_lane)
            score += 0.5 * w
    return round(score, 4)


def infer_event_from_text(text: str, failure_driver: str = "") -> dict[str, str]:
    """Lightweight deterministic fallback to map free text into the 7 slots when structured event is absent."""
    t = (text or "").lower()
    ev = {k: "unknown" for k in EVENT_SLOTS}
    ev["environment"] = "night" if re.search(r"夜|night", t) else ("rain_wet" if re.search(r"雨|rain", t) else "day_clear")

    if re.search(r"路口|交叉|intersection|junction", t):
        ev["road"] = "intersection_t" if re.search(r"t字|丁字|分岔|支路|fork", t) else "intersection_4way"
    elif re.search(r"左弯|左转弯", t):
        ev["road"] = "curve_left"
    elif re.search(r"右弯|右转弯", t):
        ev["road"] = "curve_right"
    elif re.search(r"弯道|缓弯|curve", t):
        ev["road"] = "curve_left"
    elif re.search(r"多车道|相邻车道|邻道|multi", t):
        ev["road"] = "straight_multi_lane"
    elif re.search(r"窄直|窄路|单车道", t):
        ev["road"] = "straight_narrow"
    elif re.search(r"直道|直路|直行|straight", t):
        ev["road"] = "straight_two_lane"

    if re.search(r"中间车道|middle", t):
        ev["ego_lane"] = "middle_lane"
    elif re.search(r"最右|贴右|右侧车道|rightmost", t):
        ev["ego_lane"] = "rightmost_lane"
    elif re.search(r"最左|左侧车道|leftmost", t):
        ev["ego_lane"] = "leftmost_lane"
    elif re.search(r"路口", t):
        ev["ego_lane"] = "intersection_entry"

    if failure_driver == "departure_ego_only":
        ev["other_lane"] = "none"
        ev["other_action"] = "none"
    elif re.search(r"右侧.*横穿|右侧.*横向|cross_right", t):
        ev["other_lane"] = "cross_right"
    elif re.search(r"左侧.*横穿|左侧.*横向|cross_left", t):
        ev["other_lane"] = "cross_left"
    elif re.search(r"对向|逆行|迎面|oncoming", t):
        ev["other_lane"] = "oncoming"
    elif re.search(r"右侧相邻|右侧邻道|右邻道", t):
        ev["other_lane"] = "adjacent_right"
    elif re.search(r"左侧相邻|左侧邻道|左邻道", t):
        ev["other_lane"] = "adjacent_left"
    elif re.search(r"同车道.*前|正前方|前车", t):
        ev["other_lane"] = "same_lane_ahead"

    if re.search(r"右转|right_turn", t):
        ev["ego_action"] = "right_turn"
    elif re.search(r"左转|left_turn", t):
        ev["ego_action"] = "left_turn"
    elif re.search(r"起步|从静止|低速起步", t):
        ev["ego_action"] = "launch_accel"
    elif re.search(r"10\s*m/s|高速|中高速", t):
        ev["ego_action"] = "mid_high_straight"
    elif re.search(r"低速|慢速", t):
        ev["ego_action"] = "slow_cruise"
    elif re.search(r"直行|直道", t):
        ev["ego_action"] = "mid_high_straight"

    if ev["other_action"] == "unknown":
        if re.search(r"向左切入|左切|cut.*left", t):
            ev["other_action"] = "cut_in_left"
        elif re.search(r"向右切入|右切|右挤|cut.*right", t):
            ev["other_action"] = "cut_in_right"
        elif re.search(r"横穿|横向.*驶", t):
            ev["other_action"] = "cross_fast"
        elif re.search(r"逆行|对向.*冲", t):
            ev["other_action"] = "oncoming_encroach"
        elif re.search(r"急刹|刹停|静止|停止", t):
            ev["other_action"] = "stopped"
        elif re.search(r"慢车|低速|缓行", t):
            ev["other_action"] = "slow_cruise"

    if re.search(r"切入|cut.?in", t) and re.search(r"撞|追尾|collision", t):
        ev["outcome"] = "cutin_collision"
    elif re.search(r"横穿|横向碰撞|大角度碰撞|t.?bone", t):
        ev["outcome"] = "cross_tbone_collision"
    elif re.search(r"正面|对向.*撞|head.?on", t):
        ev["outcome"] = "head_on_collision"
    elif re.search(r"追尾|rear.?end", t):
        ev["outcome"] = "rear_end_collision"
    elif re.search(r"侧碰|刮蹭|sideswipe", t):
        ev["outcome"] = "sideswipe_collision"
    elif re.search(r"右.*越界|右.*出界|右.*路沿", t):
        ev["outcome"] = "depart_right_curb"
    elif re.search(r"左.*越界|左.*出界|左.*路沿", t):
        ev["outcome"] = "depart_left_curb"
    elif re.search(r"越界|出界|路沿", t):
        ev["outcome"] = "depart_outer_curve"
    return ev


def _parse_json_obj(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    if not s:
        return None
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


class StrategyMemory:
    def __init__(self, store_dir: Path | str | None = None):
        self.store_dir = Path(store_dir or os.environ.get("ADAGENT_MEMORY_STORE_DIR", DEFAULT_STORE_DIR))
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.store_dir / "strategy_events.jsonl"
        self.cards_path = self.store_dir / "strategy_cards.json"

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

    def distill_card_with_llm(
        self,
        *,
        failure_driver: str,
        scenario_query: str,
        strategy: str,
        exec_success: bool,
        trace_summary: str,
        llm_client: Any,
    ) -> dict[str, Any] | None:
        """1-call LLM distillation into standardized 7-slot event + action_recipe + insight."""
        polarity = "成功套路 (success_pattern)" if exec_success else "失败教训 (failure_lesson)"
        msgs = [
            {
                "role": "system",
                "content": (
                    "你是自动驾驶场景编辑专家。请从执行记录中提炼标准化策略卡，只输出合法 JSON 对象，包含 3 个字段：\n"
                    "1. event: 对象，包含以下 " + CONTROLLED_VOCAB_PROMPT + "\n"
                    "2. action_recipe: 一句具体可执行工具配方（如 delete(...) -> edit_ego(...) -> add_attack(...) -> verify_attack）。\n"
                    "3. insight: 1~2句中文核心几何/物理规律或避坑教训（<=80字，不提 token ID）。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"失败大类: {failure_driver}\n"
                    f"源失败描述: {scenario_query[:500]}\n"
                    f"工具链: {strategy}\n"
                    f"结果类型: {polarity}\n"
                    f"执行详情: {trace_summary[:900]}"
                ),
            },
        ]
        raw = str(llm_client.chat(msgs) or "").strip()
        obj = _parse_json_obj(raw)
        if not obj or not isinstance(obj.get("event"), dict):
            return None
        ev = normalize_event(obj["event"])
        ar = str(obj.get("action_recipe") or "").strip()[:180]
        ins = str(obj.get("insight") or "").strip()[:220]
        if not ins:
            return None
        return {
            "event": ev,
            "scenario_pattern": canonical_pattern_from_event(ev),
            "action_recipe": ar or strategy,
            "insight": ins,
        }

    def record_strategy_attempt(
        self,
        *,
        failure_driver: str,
        strategy: str,
        exec_success: bool,
        event: dict[str, Any] | None = None,
        scenario_pattern: str = "",
        action_recipe: str = "",
        scenario_query: str = "",
        src_token: str = "",
        base_token: str = "",
        elapsed_s: float | None = None,
        insight: str | None = None,
        round_id: str = "live",
    ) -> dict[str, Any]:
        fd = str(failure_driver or "unknown")
        st = str(strategy or "unknown")
        norm_ev = normalize_event(event) if event else infer_event_from_text(scenario_query, fd)
        sp = str(scenario_pattern or "").strip() or canonical_pattern_from_event(norm_ev)
        ar = str(action_recipe or st).strip()[:220]
        polarity = "success_pattern" if exec_success else "failure_lesson"
        # Consolidate automatically by canonical 5-slot pattern!
        card_key = hashlib.md5(f"{fd}|{sp}".encode("utf-8")).hexdigest()[:10]
        ev = {
            "event_type": "exec",
            "round_id": round_id,
            "card_id": card_key,
            "failure_driver": fd,
            "event": norm_ev,
            "scenario_pattern": sp,
            "action_recipe": ar,
            "strategy": st,
            "polarity": polarity,
            "exec_success": bool(exec_success),
            "src_token": src_token,
            "base_token": base_token,
            "elapsed_s": round(float(elapsed_s), 1) if elapsed_s is not None else None,
            "insight": insight,
        }
        with journal_lock(self.events_path):
            self._append_event(ev)
            self._rebuild_cards()
        return ev

    def backfill_eval(
        self,
        *,
        eval_csv: Path | str,
        pairs: list[tuple[str, str]],
        round_id: str,
        rescue_threshold: float = 0.5,
    ) -> dict[str, Any]:
        pdm_map: dict[str, float] = {}
        with Path(eval_csv).open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tok = (row.get("scene_token") or row.get("token") or "").strip().split("-")[-1]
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
            exec_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
            for ev in events:
                if ev.get("event_type") == "exec" and ev.get("exec_success"):
                    st = (ev.get("src_token") or "").split("-")[-1]
                    bt = (ev.get("base_token") or "").split("-")[-1]
                    if st and bt:
                        exec_by_pair[(st, bt)] = ev

            backfilled, rescued_cnt = 0, 0
            for src_tok, base_tok in pairs:
                st, bt = src_tok.split("-")[-1], base_tok.split("-")[-1]
                if st not in pdm_map:
                    continue
                linked = exec_by_pair.get((st, bt))
                if not linked:
                    continue
                if (st, bt) in seen or not 0 <= pdm_map[st] <= 1:
                    continue
                seen.add((st, bt))
                post_pdm = pdm_map[st]
                rescued = post_pdm >= rescue_threshold
                self._append_event({
                    "event_type": "train_backfill",
                    "round_id": round_id,
                    "card_id": linked["card_id"],
                    "failure_driver": linked["failure_driver"],
                    "scenario_pattern": linked["scenario_pattern"],
                    "src_token": st,
                    "base_token": bt,
                    "post_pdm": round(post_pdm, 5),
                    "rescued": rescued,
                })
                backfilled += 1
                if rescued:
                    rescued_cnt += 1

            cards = self._rebuild_cards()
        return {
            "round_id": round_id,
            "backfilled": backfilled,
            "rescued": rescued_cnt,
            "rescue_rate": round(rescued_cnt / max(1, backfilled), 4),
            "total_cards": len(cards),
        }

    def rebuild_cards(self) -> list[dict[str, Any]]:
        with journal_lock(self.events_path):
            return self._rebuild_cards()

    def _rebuild_cards(self) -> list[dict[str, Any]]:
        """Consolidate all events into standardized cards keyed by (failure_driver, canonical scenario_pattern)."""
        groups: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {
            "event": {},
            "exec_attempts": 0, "exec_successes": 0,
            "trained_count": 0, "rescued_count": 0,
            "success_recipes": [], "failure_recipes": [],
            "success_insights": [], "failure_insights": [],
        })
        for ev in self._load_events():
            fd = ev.get("failure_driver") or "unknown"
            sp = ev.get("scenario_pattern") or fd
            g = groups[(fd, sp)]
            if ev.get("event_type") == "exec":
                g["exec_attempts"] += 1
                if isinstance(ev.get("event"), dict) and ev["event"]:
                    g["event"] = ev["event"]
                if ev.get("exec_success"):
                    g["exec_successes"] += 1
                    if ev.get("action_recipe"):
                        g["success_recipes"].append(ev["action_recipe"])
                    if ev.get("insight"):
                        g["success_insights"].append(ev["insight"])
                else:
                    if ev.get("action_recipe"):
                        g["failure_recipes"].append(ev["action_recipe"])
                    if ev.get("insight"):
                        g["failure_insights"].append(ev["insight"])
            elif ev.get("event_type") == "train_backfill":
                g["trained_count"] += 1
                if ev.get("rescued"):
                    g["rescued_count"] += 1

        cards: list[dict[str, Any]] = []
        for (fd, sp), g in sorted(groups.items()):
            exec_sm = _smooth_rate(g["exec_successes"], g["exec_attempts"])
            res_sm = _smooth_rate(g["rescued_count"], g["trained_count"]) if g["trained_count"] > 0 else None
            exec_raw = round(g["exec_successes"] / max(1, g["exec_attempts"]), 3)
            res_raw = round(g["rescued_count"] / g["trained_count"], 3) if g["trained_count"] > 0 else None
            dual_util = round(0.4 * exec_sm + 0.6 * (res_sm if res_sm is not None else exec_sm), 4)
            cid = hashlib.md5(f"{fd}|{sp}".encode("utf-8")).hexdigest()[:10]

            if g["exec_successes"] > 0:
                cards.append({
                    "card_id": cid,
                    "failure_driver": fd,
                    "scenario_pattern": sp,
                    "event": g["event"],
                    "polarity": "success_pattern",
                    "exec_attempts": g["exec_attempts"],
                    "exec_successes": g["exec_successes"],
                    "exec_pass_rate": exec_raw,
                    "trained_count": g["trained_count"],
                    "rescued_count": g["rescued_count"],
                    "rescue_rate": res_raw,
                    "exec_utility": exec_sm,
                    "dual_utility": dual_util,
                    "action_recipe": g["success_recipes"][-1] if g["success_recipes"] else "",
                    "insights": list(dict.fromkeys(g["success_insights"]))[-2:],
                })
            if g["failure_insights"] or (g["exec_attempts"] > g["exec_successes"]):
                fail_n = g["exec_attempts"] - g["exec_successes"]
                cards.append({
                    "card_id": cid,
                    "failure_driver": fd,
                    "scenario_pattern": sp,
                    "event": g["event"],
                    "polarity": "failure_lesson",
                    "fail_count": fail_n,
                    "exec_attempts": g["exec_attempts"],
                    "exec_utility": round(1.0 - exec_sm, 4),
                    "dual_utility": round(1.0 - dual_util, 4),
                    "action_recipe": g["failure_recipes"][-1] if g["failure_recipes"] else "",
                    "insights": list(dict.fromkeys(g["failure_insights"]))[-2:],
                })

        publish_snapshot(self.cards_path, cards)
        return cards

    def load_cards(self) -> list[dict[str, Any]]:
        if not self.cards_path.is_file():
            return self.rebuild_cards()
        return json.loads(self.cards_path.read_text(encoding="utf-8"))

    def retrieve_matches(
        self,
        failure_driver: str,
        *,
        query_event: dict[str, Any] | None = None,
        query_text: str = "",
        top_success: int = 2,
        top_failure: int = 2,
        min_similarity: float = 0.60,
        dual_signal: bool | None = None,
        include_failures: bool = True,
    ) -> tuple[list[tuple[float, float, dict[str, Any]]], list[tuple[float, float, dict[str, Any]]]]:
        use_dual = is_dual_signal_enabled() if dual_signal is None else dual_signal
        util_key = "dual_utility" if use_dual else "exec_utility"
        cards = [c for c in self.load_cards() if c.get("failure_driver") == failure_driver]
        if not cards:
            return [], []

        if not query_event and not (query_text or "").strip():
            return [], []
        q_ev = normalize_event(query_event) if query_event else (infer_event_from_text(query_text, failure_driver) if query_text else None)
        scored_succ, scored_fail = [], []
        for c in cards:
            c_ev = c.get("event") or {}
            if not c_ev:
                continue
            sim = compute_event_similarity(q_ev, c_ev)
            if q_ev is not None and sim < min_similarity:
                continue
            util = float(c.get(util_key, 0.5))
            rank_score = round(sim * (0.3 + 0.7 * util), 4)
            if c.get("polarity") == "success_pattern":
                scored_succ.append((rank_score, sim, c))
            elif include_failures and c.get("polarity") == "failure_lesson" and c.get("insights"):
                scored_fail.append((rank_score, sim, c))

        scored_succ.sort(key=lambda x: (-x[0], -x[2].get("exec_successes", 0)))
        scored_fail.sort(key=lambda x: (-x[0], -x[2].get("fail_count", 0)))
        return scored_succ[:top_success], scored_fail[:top_failure]

    def retrieve_hint(
        self,
        failure_driver: str,
        *,
        query_event: dict[str, Any] | None = None,
        query_text: str = "",
        top_success: int = 2,
        top_failure: int = 2,
        min_similarity: float = 0.60,
        dual_signal: bool | None = None,
        include_failures: bool = True,
    ) -> str | None:
        use_dual = is_dual_signal_enabled() if dual_signal is None else dual_signal
        succs, fails = self.retrieve_matches(
            failure_driver,
            query_event=query_event,
            query_text=query_text,
            top_success=top_success,
            top_failure=top_failure,
            min_similarity=min_similarity,
            dual_signal=use_dual,
            include_failures=include_failures,
        )
        if not succs and not fails:
            return None
        mode = "dual-signal" if use_dual else "exec-only"
        lines = [
            f"[Strategy Memory | {failure_driver} | 7-slot {mode}]",
            "Matched standardized sub-scenario experience (advisory; adapt to chosen base scene):",
        ]
        for _, sim, c in succs:
            res_str = (
                ", rescue=" + str(int(round(c["rescue_rate"] * 100))) + "% (" + str(c["rescued_count"]) + "/" + str(c["trained_count"]) + ")"
                if c.get("rescue_rate") is not None else ""
            )
            ins = (" | 规律: " + c["insights"][-1]) if c.get("insights") else ""
            lines.append(
                "  + [" + c["scenario_pattern"] + "] (sim=" + f"{sim:.2f}" + ", exec=" +
                str(int(round(c["exec_pass_rate"] * 100))) + "% " + str(c["exec_successes"]) + "/" + str(c["exec_attempts"]) + res_str + ")\n"
                "    配方: " + str(c.get("action_recipe") or "") + ins
            )
        for _, sim, c in fails:
            ins = c["insights"][-1] if c.get("insights") else ""
            lines.append(
                "  ! 避坑 [" + c["scenario_pattern"] + "] (sim=" + f"{sim:.2f}" + ", failed " + str(c["fail_count"]) + "x)\n"
                "    失败配方: " + str(c.get("action_recipe") or "") + " | 教训: " + ins
            )
        return "\n".join(lines)

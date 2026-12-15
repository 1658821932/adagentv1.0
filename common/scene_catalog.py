"""Static structural scene catalog and deterministic query/scoring helpers.

Pure Python with zero heavy GIS/ML dependencies so it can be imported safely
inside both the ``agent`` and ``video_retriever`` virtual environments.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CATALOG_ENV_VAR = "ADAGENT_SCENE_CATALOG_FILE"
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "outputs" / "retrieval_index" / "scene_catalog.json"

COMPATIBLE_MANEUVERS: dict[tuple[str, str], float] = {
    ("left_turn", "curve_left"): 0.70,
    ("curve_left", "left_turn"): 0.70,
    ("right_turn", "curve_right"): 0.70,
    ("curve_right", "right_turn"): 0.70,
    ("straight", "curve_left"): 0.45,
    ("curve_left", "straight"): 0.45,
    ("straight", "curve_right"): 0.45,
    ("curve_right", "straight"): 0.45,
}

COMPATIBLE_MAP_CONTEXTS: dict[tuple[str, str], float] = {
    ("t_junction", "cross_intersection"): 0.60,
    ("cross_intersection", "t_junction"): 0.55,
    ("merge", "straight_road"): 0.45,
    ("straight_road", "merge"): 0.45,
    ("curve", "roundabout"): 0.40,
}


def catalog_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path).expanduser()
    env_path = (os.getenv(CATALOG_ENV_VAR) or "").strip()
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_CATALOG_PATH


def load_scene_catalog(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load the precomputed static scene catalog; return {} when absent or unreadable."""
    target = catalog_path(path)
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    scenes = raw.get("scenes") if isinstance(raw.get("scenes"), dict) else raw
    out: dict[str, dict[str, Any]] = {}
    for token, entry in scenes.items():
        if isinstance(token, str) and isinstance(entry, dict):
            short = token.strip().split("-")[-1]
            if short:
                out[short] = entry
    return out


def classify_ego_maneuver(displacement_m: float | None, yaw_change_deg: float | None) -> str:
    disp = float(displacement_m or 0.0)
    yaw = float(yaw_change_deg or 0.0)
    if disp < 3.0:
        return "stopped"
    ay = abs(yaw)
    if ay < 12.0:
        return "straight"
    if ay < 35.0:
        return "curve_left" if yaw > 0 else "curve_right"
    return "left_turn" if yaw > 0 else "right_turn"


def _unwrap_failure_analysis(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        p = Path(value).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"failure_analysis result_ref not found: {p}")
        value = json.loads(p.read_text(encoding="utf-8"))
    for _ in range(3):
        if isinstance(value, dict) and "result" in value and isinstance(value["result"], dict):
            if "status" in value and value["status"] != "success":
                raise ValueError("Cannot consume failed failure_analyzer result")
            value = value["result"]
        else:
            break
    if not isinstance(value, dict):
        raise ValueError("failure_analysis must resolve to a JSON object")
    return value


def infer_conflict_role(failure_analysis: dict[str, Any]) -> str | None:
    """Deterministically infer Tool 04 conflict_role from Tool 01 failure & kinematics."""
    failure = failure_analysis.get("failure") or {}
    driver = failure.get("failure_driver")
    if driver in ("departure_ego_only", "collision_non_vehicle"):
        return None
    kin = failure_analysis.get("kinematics") or {}
    other = kin.get("other")
    if isinstance(other, dict):
        if other.get("is_stationary"):
            return "stationary"
        rel_yaw = other.get("relative_heading_at_violation_deg")
        if isinstance(rel_yaw, (int, float)) and math.isfinite(float(rel_yaw)):
            ay = abs(float(rel_yaw))
            if ay >= 135.0:
                return "oncoming"
            if ay > 45.0:
                return "crossing"
            lat_s = other.get("rel_lat_at_start_m")
            lat_v = other.get("rel_lat_at_violation_m")
            map_ctx = failure.get("map_context")
            if isinstance(lat_s, (int, float)) and abs(float(lat_s)) >= 1.6:
                return "adjacent_cut_in"
            if map_ctx == "merge" and isinstance(lat_v, (int, float)) and abs(float(lat_v)) >= 1.0:
                return "adjacent_cut_in"
            return "lead_vehicle"

    text = f"{failure.get('other_behavior', '')} {failure.get('summary', '')}"
    if any(k in text for k in ("静止", "违停", "停放", "停驶")):
        return "stationary"
    if any(k in text for k in ("对向", "逆向", "迎面")):
        return "oncoming"
    if any(k in text for k in ("横穿", "交叉", "垂直")):
        return "crossing"
    if any(k in text for k in ("切入", "变道", "并线", "邻道")):
        return "adjacent_cut_in"
    if driver in ("collision_with_vehicle", "departure_by_other"):
        return "lead_vehicle"
    return None


def infer_conflict_side(failure_analysis: dict[str, Any], conflict_role: str | None) -> str | None:
    """Infer left/right side of ego for adjacent_cut_in conflicts when clearly evidenced."""
    if conflict_role != "adjacent_cut_in":
        return None
    kin = failure_analysis.get("kinematics") or {}
    other = kin.get("other")
    if isinstance(other, dict):
        for key in ("rel_lat_at_start_m", "rel_lat_at_violation_m"):
            val = other.get(key)
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                if float(val) >= 1.2:
                    return "left"
                if float(val) <= -1.2:
                    return "right"
    failure = failure_analysis.get("failure") or {}
    text = f"{failure.get('other_behavior', '')} {failure.get('summary', '')}"
    has_left = any(k in text for k in ("左侧", "左前", "左邻", "左方", "左边"))
    has_right = any(k in text for k in ("右侧", "右前", "右邻", "右方", "右边"))
    if has_left and not has_right:
        return "left"
    if has_right and not has_left:
        return "right"
    return None


def _source_speed_15s(failure_analysis: dict[str, Any]) -> float | None:
    kin = failure_analysis.get("kinematics") or {}
    ego = kin.get("ego") or {}
    traj_ref = kin.get("trajectory_ref")
    if isinstance(traj_ref, str) and traj_ref.strip():
        p = Path(traj_ref).expanduser()
        if p.is_file():
            try:
                tr = json.loads(p.read_text(encoding="utf-8"))
                ego_pts = tr.get("EGO") or []
                if len(ego_pts) >= 4:
                    p2, p3 = ego_pts[2], ego_pts[3]
                    dt = max(0.1, float(p3["t_s"]) - float(p2["t_s"]))
                    return round(math.hypot(float(p3["x"]) - float(p2["x"]), float(p3["y"]) - float(p2["y"])) / dt, 2)
            except Exception:
                pass
    v0 = ego.get("speed_start_mps")
    return round(float(v0), 2) if isinstance(v0, (int, float)) else None


def derive_query_profile(
    failure_analysis: Any,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a normalized structural query profile from Tool 01 output + optional overrides."""
    fa = _unwrap_failure_analysis(failure_analysis)
    failure = fa.get("failure") or {}
    kin = fa.get("kinematics") or {}
    ego = kin.get("ego") or {}
    other = kin.get("other") if isinstance(kin.get("other"), dict) else None
    driver = failure.get("failure_driver")
    single_vehicle = driver in ("departure_ego_only", "collision_non_vehicle")
    op = "ego_only" if single_vehicle else "add_vehicle"
    role = infer_conflict_role(fa)
    ego_maneuver = classify_ego_maneuver(ego.get("displacement_m"), ego.get("yaw_change_deg"))

    profile: dict[str, Any] = {
        "source_token": str(fa.get("token") or "").strip().split("-")[-1] or None,
        "map_context": failure.get("map_context"),
        "failure_driver": driver,
        "conflict_role": role,
        "conflict_side": infer_conflict_side(fa, role),
        "ego_maneuver": ego_maneuver,
        "source_speed_15s_mps": _source_speed_15s(fa),
        "operation": op,
        "need_clear_space": (op == "add_vehicle"),
        "target_class": None if single_vehicle else failure.get("target_class"),
        "target_size_m": list(other["size_m"]) if (other and isinstance(other.get("size_m"), list)) else None,
        "keywords": [
            x for x in (
                failure.get("map_context"),
                driver,
                role,
                ego_maneuver,
            ) if isinstance(x, str) and x
        ],
    }
    if isinstance(overrides, dict):
        for key, val in overrides.items():
            if val is not None:
                profile[key] = val
        if profile.get("operation") == "edit_existing":
            profile["need_clear_space"] = False
        elif profile.get("operation") == "add_vehicle":
            profile["need_clear_space"] = True
    return profile


def _maneuver_similarity(req: str | None, cand: str | None) -> float:
    if not req or not cand:
        return 0.65
    if req == cand:
        return 1.0
    if (req, cand) in COMPATIBLE_MANEUVERS:
        return COMPATIBLE_MANEUVERS[(req, cand)]
    if req == "stopped" or cand == "stopped":
        return 0.15
    if ("left" in req and "right" in cand) or ("right" in req and "left" in cand):
        return 0.05
    return 0.35


def _map_context_similarity(req: str | None, cand_contexts: list[str] | None) -> float:
    if not req or not cand_contexts:
        return 0.60
    if req in cand_contexts:
        return 1.0
    best = 0.15
    for c in cand_contexts:
        best = max(best, COMPATIBLE_MAP_CONTEXTS.get((req, c), 0.15))
    return best


def _speed_compatibility(v_src: float | None, v_base: float | None) -> tuple[float, str | None]:
    if not isinstance(v_src, (int, float)) or not isinstance(v_base, (int, float)):
        return 0.70, None
    deficit = float(v_src) - float(v_base)
    if deficit <= 3.0 and abs(deficit) <= 4.0:
        return max(0.75, 1.0 - 0.15 * abs(deficit) / 4.0), None
    if deficit <= 4.5 and deficit >= -6.0:
        return 0.50, f"speed_deficit:{deficit:+.1f}"
    if deficit > 4.5:
        return 0.05, f"speed_too_slow:{deficit:+.1f}"
    return 0.60, None


def score_scene(
    entry: dict[str, Any],
    query_profile: dict[str, Any] | None,
    *,
    strict_role: bool = True,
) -> tuple[bool, float, list[str]]:
    """Evaluate a catalog scene against query_profile -> (eligible, score in [0, 1], reasons)."""
    if not isinstance(entry, dict):
        return False, 0.0, ["invalid_entry"]
    if entry.get("eligible") is False:
        return False, 0.0, ["ineligible"]
    if entry.get("recon_covered") is False:
        return False, 0.0, ["recon_not_covered"]
    if entry.get("images_complete") is False:
        return False, 0.0, ["images_incomplete"]

    if not query_profile:
        return True, 0.75, []

    reasons: list[str] = []
    role = query_profile.get("conflict_role")
    avail_roles = entry.get("available_roles")
    role_score = 1.0
    if role and isinstance(avail_roles, list) and avail_roles:
        if role not in avail_roles:
            if strict_role:
                return False, 0.0, [f"missing_role:{role}"]
            role_score = 0.0
            reasons.append(f"missing_role:{role}")

    conflict_side = query_profile.get("conflict_side")
    adj_sides = entry.get("adjacent_sides")
    if role == "adjacent_cut_in" and conflict_side in ("left", "right") and isinstance(adj_sides, list):
        if conflict_side not in adj_sides:
            if strict_role:
                return False, 0.0, [f"missing_adjacent_side:{conflict_side}"]
            role_score = min(role_score, 0.35)
            reasons.append(f"missing_adjacent_side:{conflict_side}")

    if role == "oncoming" and entry.get("oncoming_unseparated") is False:
        if query_profile.get("map_context") in ("straight_road", "curve"):
            if strict_role:
                return False, 0.0, ["oncoming_separated_median"]
            role_score = min(role_score, 0.35)
        else:
            role_score = min(role_score, 0.80)
        reasons.append("oncoming_separated_median")

    speed_score, speed_note = _speed_compatibility(
        query_profile.get("source_speed_15s_mps"),
        entry.get("ego_speed_15s_mps"),
    )
    if speed_note:
        reasons.append(speed_note)

    maneuver_score = _maneuver_similarity(
        query_profile.get("ego_maneuver"),
        entry.get("ego_maneuver"),
    )
    map_score = _map_context_similarity(
        query_profile.get("map_context"),
        entry.get("map_contexts"),
    )

    op = query_profile.get("operation")
    ahead_cnt = int(entry.get("ahead_vehicle_count") or 0)
    if op == "edit_existing":
        has_editable_meta = "editable_existing_ahead_count" in entry
        edit_ahead = int(entry.get("editable_existing_ahead_count") or 0) if has_editable_meta else ahead_cnt
        edit_moving = int(entry.get("editable_existing_moving_count") or 0) if "editable_existing_moving_count" in entry else edit_ahead
        if edit_ahead < 1:
            if strict_role:
                reason = "no_editable_3dgs_vehicle_for_edit_existing" if has_editable_meta else "no_ahead_vehicle_for_edit_existing"
                return False, 0.0, [reason]
            clear_score = 0.0
        elif role != "stationary" and "editable_existing_moving_count" in entry:
            if edit_moving >= 1:
                clear_score = 1.0
            else:
                clear_score = 0.45
                reasons.append("only_static_editable_3dgs_vehicles")
        else:
            clear_score = 1.0
    elif op == "auto_multi":
        max_ahead = int(os.getenv("ADAGENT_ADD_VEHICLE_MAX_AHEAD", "25"))
        if strict_role and max_ahead > 0 and ahead_cnt >= max_ahead:
            return False, 0.0, [f"severely_crowded_ahead:{ahead_cnt}"]
        has_editable_meta = "editable_existing_ahead_count" in entry
        edit_ahead = int(entry.get("editable_existing_ahead_count") or 0) if has_editable_meta else 0
        edit_moving = int(entry.get("editable_existing_moving_count") or 0) if "editable_existing_moving_count" in entry else edit_ahead
        if edit_moving >= 1 and ahead_cnt <= 10:
            clear_score = 1.0
        elif edit_moving >= 1 and ahead_cnt <= 16:
            clear_score = 0.85
        elif edit_ahead >= 1 and ahead_cnt <= 12:
            clear_score = 0.78
        elif entry.get("clear_ahead") or ahead_cnt <= 2:
            clear_score = 0.62
        elif ahead_cnt <= 6:
            clear_score = 0.50
        elif ahead_cnt <= 14:
            clear_score = 0.30
        else:
            clear_score = 0.12
            reasons.append(f"crowded_ahead:{ahead_cnt}")
    elif op == "add_vehicle" or query_profile.get("need_clear_space"):
        max_ahead = int(os.getenv("ADAGENT_ADD_VEHICLE_MAX_AHEAD", "25"))
        if strict_role and max_ahead > 0 and ahead_cnt >= max_ahead:
            return False, 0.0, [f"severely_crowded_ahead:{ahead_cnt}"]
        if entry.get("clear_ahead") or ahead_cnt == 0:
            clear_score = 1.0
        elif ahead_cnt <= 2:
            clear_score = 0.88
        elif ahead_cnt <= 5:
            clear_score = 0.68
        elif ahead_cnt <= 10:
            clear_score = 0.40
        elif ahead_cnt <= 18:
            clear_score = 0.18
            reasons.append(f"crowded_ahead:{ahead_cnt}")
        else:
            clear_score = 0.05
            reasons.append(f"severely_crowded_ahead:{ahead_cnt}")
    else:
        b_pdm = entry.get("baseline_pdm")
        if isinstance(b_pdm, (int, float)):
            pdm_val = float(b_pdm)
            if pdm_val <= 0.70:
                clear_score = 1.0
            elif pdm_val <= 0.88:
                clear_score = 0.85
            elif pdm_val <= 0.95:
                clear_score = 0.55
            else:
                clear_score = 0.25
                reasons.append(f"high_baseline_pdm:{pdm_val:.2f}")
        else:
            clear_score = 0.50

    total = (
        0.25 * role_score
        + 0.23 * speed_score
        + 0.19 * maneuver_score
        + 0.15 * map_score
        + 0.18 * clear_score
    )
    return True, round(max(0.0, min(1.0, total)), 4), reasons


def find_sibling_scenes(
    catalog: dict[str, dict[str, Any]],
    seed_tokens: list[str] | set[str],
    *,
    excluded: set[str] | tuple[str, ...] = (),
    query_profile: dict[str, Any] | None = None,
    limit: int = 10,
) -> dict[str, float]:
    """Find unused catalog scenes structurally similar to previously successful seed_tokens."""
    excluded_norm = {str(t).strip().split("-")[-1] for t in excluded if str(t).strip()}
    seeds = [
        catalog[tok]
        for tok in (str(t).strip().split("-")[-1] for t in seed_tokens)
        if tok in catalog
    ]
    if not seeds or not catalog:
        return {}

    scored: list[tuple[float, str]] = []
    for tok, cand in catalog.items():
        if tok in excluded_norm:
            continue
        ok, base_score, _ = score_scene(cand, query_profile, strict_role=bool(query_profile))
        if not ok:
            continue
        best_sim = 0.0
        c_roles = set(cand.get("available_roles") or [])
        c_maps = set(cand.get("map_contexts") or [])
        for seed in seeds:
            s_roles = set(seed.get("available_roles") or [])
            s_maps = set(seed.get("map_contexts") or [])
            role_j = (len(c_roles & s_roles) / len(c_roles | s_roles)) if (c_roles or s_roles) else 0.5
            map_j = (len(c_maps & s_maps) / len(c_maps | s_maps)) if (c_maps or s_maps) else 0.5
            man_sim = _maneuver_similarity(seed.get("ego_maneuver"), cand.get("ego_maneuver"))
            v_s, v_c = seed.get("ego_speed_15s_mps"), cand.get("ego_speed_15s_mps")
            spd_sim = max(0.0, 1.0 - abs(float(v_s) - float(v_c)) / 8.0) if (
                isinstance(v_s, (int, float)) and isinstance(v_c, (int, float))
            ) else 0.6
            sim = 0.35 * man_sim + 0.30 * role_j + 0.20 * map_j + 0.15 * spd_sim
            if sim > best_sim:
                best_sim = sim
        combined = 0.6 * best_sim + 0.4 * base_score if query_profile else best_sim
        if combined > 0.45:
            scored.append((round(combined, 4), tok))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return {tok: val for val, tok in scored[:limit]}

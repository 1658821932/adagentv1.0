"""Tool 04 v2 planning helpers: concise multimodal prompts, smart anchor sliding, and multi-branch resolution."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from mcp_servers.scene_editing.adapter.schemas import AttackInput
from tools.llm_runtime import parse_json_object
from tools.tool01_failure_analyzer.visual_check import _yaw_text

VALID_ROLES = ("oncoming", "crossing", "adjacent_cut_in", "lead_vehicle", "stationary")
EVAL_WINDOW_S = (1.5, 7.5)
DEFAULT_SOFT_SEARCH_RADIUS_M = 8.0


def _role_heading_tag(rel_deg: float | None, role: str | None) -> str:
    if rel_deg is None or not role:
        return ""
    ad = abs(float(rel_deg))
    if role == "oncoming":
        if ad >= 120.0:
            return " [方向吻合-对向推荐]"
        if ad <= 60.0:
            return " [同向-不可强行掉头改对向]"
        return " [斜向-慎选]"
    if role in ("lead_vehicle", "adjacent_cut_in"):
        if ad <= 45.0:
            return " [方向吻合-同向推荐]"
        if ad >= 120.0:
            return " [对向-不可强行掉头改同向]"
        return " [斜向-慎选]"
    if role == "crossing":
        if 40.0 <= ad <= 140.0:
            return " [方向吻合-交叉推荐]"
        return " [非交叉向-慎选]"
    return ""


def _format_cam_vis_vehicle(vid: str, cam_meta: dict[str, Any] | None) -> str:
    if not cam_meta:
        return ""
    info = (cam_meta.get("vehicle_cam_visibility") or {}).get(vid)
    if not info:
        return " [CAM_F0关键帧未入画/较远]"
    ts = info.get("seen_at_s") or []
    ts_txt = "/".join(f"{float(t):.1f}s" for t in ts)
    reg = info.get("t0_region") or info.get("first_region") or "可见"
    return f" [CAM_F0 {ts_txt} {reg}可见]"


def _format_cam_vis_anchor(aid: str, cam_meta: dict[str, Any] | None) -> str:
    if not cam_meta:
        return ""
    info = (cam_meta.get("anchor_cam_visibility") or {}).get(aid)
    if not info:
        return " [CAM_F0 t=0视野外/侧后方]"
    return f" [CAM_F0 t=0 {info.get('t0_region', '可见')}可见]"


def build_v2_prompt(
    *,
    data: Any,
    rendered: dict[str, Any],
    op_scope: str,
    ego_traj_source: str,
    editable_nearby: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    expected_role: str | None = None,
    cam_meta: dict[str, Any] | None = None,
    ego_up: bool = True,
) -> str:
    """Build concise multimodal Tool 04 v2 prompt supporting imitate & corner_case + 1..3 branches."""
    mode = data.mode
    scenario = data.scenario_result
    cand = data.candidate
    fc = scenario.failure_context
    ek2 = rendered["ego_kinematics"]
    has_cam = bool(cam_meta and cam_meta.get("strip_path"))

    ego2_label = "当前策略闭环仿真轨迹" if ego_traj_source == "policy_simulation" else "原采集回放轨迹"
    ego2_txt = (
        f"0..{rendered['eval_duration_s']}s（共 {rendered['eval_frames']} 帧，{ego2_label}）："
        f"速度{ek2['speed_start_mps']:.1f}→{ek2['speed_violation_mps']:.1f}m/s，"
        f"位移{ek2['displacement_m']:.1f}m，全程{_yaw_text(ek2['yaw_change_deg'])}，"
        f"末段1秒{_yaw_text(ek2.get('tail_yaw_deg', 0.0))}"
    )

    # Format editable 3DGS vehicles table (V1..Vn)
    v_lines: list[str] = []
    if op_scope in ("auto_multi", "edit_existing") and editable_nearby:
        for v in editable_nearby[:10]:
            vk = v.get("kinematics") or {}
            sz = v.get("size_m") or [4.5, 2.0, 1.6]
            v0, v1 = vk.get("speed_start_mps", 0.0), vk.get("speed_violation_mps", 0.0)
            mtxt = "静止" if vk.get("is_stationary") else f"速度{v0:.1f}→{v1:.1f}m/s"
            pos_bits: list[str] = []
            lo0, la0 = v.get("rel_lon_at_start_m"), v.get("rel_lat_at_start_m")
            if isinstance(lo0, (int, float)) and isinstance(la0, (int, float)):
                fb = f"前{abs(lo0):.1f}m" if lo0 >= 0 else f"后{abs(lo0):.1f}m"
                lr = "居中" if abs(la0) < 0.5 else (f"偏左{abs(la0):.1f}m" if la0 > 0 else f"偏右{abs(la0):.1f}m")
                pos_bits.append(f"t=0相对自车{fb}{lr}")
            ry = v.get("relative_heading_at_violation_deg")
            if isinstance(ry, (int, float)):
                pos_bits.append(f"相对航向{float(ry):+.0f}°")
            htag = _role_heading_tag(ry if isinstance(ry, (int, float)) else None, expected_role) if mode == "imitate" else ""
            ctag = _format_cam_vis_vehicle(str(v["vehicle"]), cam_meta)
            v_lines.append(
                f"  - {v['vehicle']} (track={v['track'][:8]}): 长{sz[0]:.1f}m，最近间距{v['min_distance_m']}m，{mtxt}"
                + (("，" + "，".join(pos_bits)) if pos_bits else "")
                + htag + ctag
            )
    v_block = "\n".join(v_lines) if v_lines else "  无（本场景无可用的前方24帧独立3DGS可编辑车）"

    # Format verified smart anchors table (A1..An)
    a_lines: list[str] = []
    if op_scope in ("auto_multi", "add_vehicle") and anchors:
        for anc in anchors:
            role_match = " [角色匹配]" if (mode == "imitate" and expected_role and (
                anc["role"] == expected_role or (expected_role == "stationary" and anc["role"] == "lead_vehicle")
            )) else ""
            ctag = _format_cam_vis_anchor(str(anc["id"]), cam_meta)
            a_lines.append(f"  - {anc['id']} [{anc['role']}]: {anc['summary']}{role_match}{ctag}")
    a_block = "\n".join(a_lines) if a_lines else "  无（未采样到高程与隔离带校验通过的加车锚点）"

    # Memory hints
    mem_block = ""
    if data.memory_hints:
        cleaned = [str(h).strip() for h in data.memory_hints if str(h).strip()][:3]
        if cleaned:
            mem_block = "\n【历史记忆参考（软约束）】\n" + "\n".join(f"- {h}" for h in cleaned) + "\n"

    # Image legend header
    bev_orient = (
        "自车车头固定朝上（+Y=正前方，-X=左侧，+X=右侧，与前视视频左右100%对齐）；"
        "深灰底=路外/实体隔离带，白路面=可行驶区，绿虚线=3DGS有效高程边界；"
        "合法可放置车道按相对流向分色：青绿=同向、红/珊瑚=对向、紫=横向交叉；"
        "深蓝实牌 V1..Vn = 24帧独立3DGS可编辑既有车，带箭头菱形 A1..An = 已通过高程/碰撞/隔离带校验的加车候选锚点"
        if ego_up
        else "亮青色线=有效高程合法车道，深蓝标签 V1..Vn = 可编辑既有车，菱形 A1..An = 已校验加车锚点"
    )
    if mode == "corner_case":
        img_header = (
            "你是自动驾驶极端安全场景（Corner Case）红队设计专家（Tool04 v2）。你会收到：\n"
            f"- 【图1：真实底场景 16 帧 BEV（0–7.5s）】（亮品红=前1.5s历史段，橙色=1.5–7.5s {ego2_label}，标注了 0s/1.5s/3s/5s/7.5s 时间点；{bev_orient}）。\n"
            + (
                "- 【图2：底场景前视视频 CAM_F0 三联关键帧（t=0.0s / 2.5s / 5.0s）】（t=0 帧已投影蓝框 V1..Vn 与菱形地面标 A1..An，t=2.5/5.0s 持续追踪 V1..Vn；请务必据此核查真实光照逆光、施工围挡/封路路障、树木/大车遮挡与车辆清晰度）。\n\n"
                if has_cam else "\n"
            )
            + f"请充分结合道路拓扑与真实画面中的视觉隐患，自主设计 1~{data.max_branches} 个**高危、自然、物理可执行、且对安全驾驶策略仍保留合理逃逸解**的单车对抗分支。\n"
        )
        source_block = ""
    else:
        kin = scenario.kinematics or {}
        ek1 = kin.get("ego") or {}
        ok1 = kin.get("other")
        ego1_txt = (
            f"速度{ek1.get('speed_start_mps', 0):.1f}→{ek1.get('speed_violation_mps', 0):.1f}m/s，"
            f"位移{ek1.get('displacement_m', 0):.1f}m，全程{_yaw_text(ek1.get('yaw_change_deg', 0.0))}"
        ) if ek1 else "无"
        if isinstance(ok1, dict):
            oth1_txt = (
                f"长{ok1['size_m'][0]:.1f}m，"
                + ("静止" if ok1.get("is_stationary") else (
                    f"速度{ok1.get('speed_start_mps', 0):.1f}→{ok1.get('speed_violation_mps', 0):.1f}m/s，"
                    f"全程{_yaw_text(ok1.get('yaw_change_deg', 0.0))}"
                ))
            )
            ry1 = ok1.get("relative_heading_at_violation_deg")
            if isinstance(ry1, (int, float)):
                oth1_txt += f"，违规帧相对航向{float(ry1):+.0f}°"
        else:
            oth1_txt = "无目标车"
        img_header = (
            "你是自动驾驶对抗场景多分支规划专家（Tool04 v2）。你会收到：\n"
            "- 【图1：原危险失败场景仿真 BEV】（亮品红=前1.5s历史，橙色=1.5s后轨迹，亮红粗框=首次违规帧，蓝色=原他车）。\n"
            f"- 【图2：新检索底场景 16 帧 BEV（0–7.5s）】（亮品红=前1.5s历史，橙色=1.5–7.5s {ego2_label}，标注 0s/1.5s/3s/5s/7.5s；{bev_orient}）。\n"
            + (
                "- 【图3：底场景前视视频 CAM_F0 三联关键帧（t=0.0s / 2.5s / 5.0s）】（t=0 帧已投影 V1..Vn 蓝框与 A1..An 地面标，t=2.5/5.0s 追踪 V1..Vn；请务必检查真实围挡/施工/逆光/遮挡/车辆清晰度）。\n\n"
                if has_cam else "\n"
            )
            + f"请对照图1的核心危险交互意图，评估图2底场景是否可构造同类危险交互；若可行，输出 1~{data.max_branches} 个按优先级排序的独立编辑分支（供下游并行多进程执行）。\n"
        )
        source_block = (
            "\n【原失败场景信息（图1）】\n"
            f"- 失败类型：{fc.outcome} / {fc.failure_driver}，道路形态：{fc.map_context}"
            + (f"，预期冲突角色：{expected_role}" if expected_role else "") + "\n"
            f"- 目标场景：{scenario.target_scene}\n"
            f"- 原自车运动：{ego1_txt}\n"
            f"- 原目标车运动：{oth1_txt}\n"
            f"- 粗攻击策略：{cand.attack_edit_strategy}\n"
        )

    # Operation-specific branch policy
    if op_scope == "auto_multi":
        if editable_nearby and anchors:
            op_rule = (
                f"本轮允许混合使用 `edit_existing`（改既有车 V1..Vn）与 `add_vehicle`（在锚点 A1..An 处加车），共输出 1~{data.max_branches} 个独立分支。"
                "**异构优先原则**：当两类操作均可行时，请优先给出异构组合（至少含 1 个 `edit_existing` 和 1 个 `add_vehicle`，按真实感与成功概率排 priority=1,2,3）。"
            )
        elif editable_nearby:
            op_rule = f"当前仅具备可编辑既有车 V1..Vn，请从中挑选 1~{data.max_branches} 个不同方案（operation=\"edit_existing\"）。"
        else:
            op_rule = f"当前仅具备合法加车锚点 A1..An，请给出 1~{data.max_branches} 个差异化加车方案（operation=\"add_vehicle\"）。"
    elif op_scope == "edit_existing":
        op_rule = f"本轮限定 **operation=\"edit_existing\"**（只编辑既有真实 3DGS 车辆 V1..Vn，严禁输出 add_vehicle），最多输出 {data.max_branches} 个可选分支。"
    else:
        op_rule = f"本轮限定 **operation=\"add_vehicle\"**（只使用加车锚点 A1..An，严禁输出 edit_existing），最多输出 {data.max_branches} 个差异化加车分支（如不同来车支路或近/中/远距离段）。"

    # Late-entering vehicles (7.5..11.5s) warning so Tool 04 & Tool 05 avoid narrow-road late-frame collisions
    late_list = list(rendered.get("late_entering_vehicles") or [])
    late_block = ""
    if late_list:
        l_lines = []
        for idx_l, lv in enumerate(late_list[:3], start=1):
            lid = lv.get("id") or f"L{idx_l}"
            sz = lv.get("size_m") or [4.5, 2.0, 1.6]
            ent = lv.get("entry_local_xy_m") or [0.0, 0.0]
            ext = lv.get("exit_local_xy_m") or ent
            tag = "[大车占道风险!]" if lv.get("large_vehicle") else ""
            bg_tag = " [可安全delay/remove]" if lv.get("can_remove_or_delay") else ""
            l_lines.append(
                f"  - {lid} (track={str(lv.get('track', ''))[:8]}, {lv.get('label', 'vehicle')} 长{sz[0]:.1f}m×宽{sz[1]:.1f}m) "
                f"t={lv.get('first_t_s')}..{lv.get('last_t_s')}s 从前{ent[0]:.0f}m/左{ent[1]:+.1f}m驶向前{ext[0]:.0f}m/左{ext[1]:+.1f}m {tag}{bg_tag}"
            )
        late_block = "\n- 晚入场背景车（7.5..11.5s，工具⑤全24帧避碰；撞后需顺流驶离，或对标有[可安全delay/remove]的窄路封道车按需声明background_edits）：\n" + "\n".join(l_lines)

    return (
        img_header
        + source_block
        + f"\n【底场景信息（{data.scene_ref.scene_token}）】\n"
        f"- 评测窗：0..{rendered['eval_duration_s']}s（{rendered['eval_frames']} 帧，2Hz），底场景自车：{ego2_txt}\n"
        f"- 可编辑既有 3DGS 车辆（V1..Vn，蓝色实牌）：\n{v_block}\n"
        f"- 已通过高程/碰撞/隔离带校验的加车候选锚点（A1..An，菱形带箭头）：\n{a_block}{late_block}\n"
        + mem_block
        + "\n【输出 JSON 格式（严格只输出单个合法 JSON 对象）】\n"
        "{\n"
        "  \"suitability\": \"ready | unsuitable\",\n"
        "  \"scene_understanding\": {\n"
        "    \"visual_hazards\": \"≤40字：CAM_F0看到的遮挡/围挡/施工/逆光/车体清晰度（无CAM_F0填null）\",\n"
        "    \"road_summary\": \"≤25字：道路形态、隔离带与交汇区\"\n"
        "  },\n"
        "  \"checks\": {\"road\": \"pass | fail\", \"lanes\": \"pass | fail\", \"space\": \"pass | fail\"},\n"
        "  \"reasons\": [\"1-2条简短依据，每条≤30字\"],\n"
        "  \"branches\": [\n"
        "    {\n"
        "      \"branch_id\": \"B1\",\n"
        "      \"priority\": 1,\n"
        "      \"operation\": \"edit_existing | add_vehicle\",\n"
        "      \"conflict_role\": \"oncoming | crossing | adjacent_cut_in | lead_vehicle | stationary\",\n"
        "      \"target_vehicle_id\": \"edit_existing填V编号如V3，否则null\",\n"
        "      \"anchor_ids\": [\"add_vehicle填1-2个A编号如A1，否则null\"],\n"
        "      \"along_lane_shift_m\": 0,\n"
        "      \"custom_zone_xy\": null,\n"
        "      \"maneuver\": \"moving | stationary\",\n"
        "      \"target_window_s\": [3.0, 5.5],\n"
        "      \"attack_edit_strategy\": \"≤45字定性意图（如：沿对向车道加速前压并在路口浅压中线逼近自车，避开右侧施工区；禁写分段速度/角度算式）\",\n"
        "      \"ego_input_edit_strategy\": null,\n"
        "      \"background_edits\": [],\n"
        "      \"rationale\": \"≤30字：为何选该车/该锚点\"\n"
        "    }\n"
        "  ],\n"
        "  \"retrieval_suggestion\": \"unsuitable时≤48字新检索词，ready填null\"\n"
        "}\n\n"
        "【核心规则】\n"
        "0. **定性路由、严禁替工具⑤精算轨迹**：你的职责只是看图选出最优目标（V/A）与高层交互意图，**绝不要在思考或输出中计算分段速度、加速度、逐帧位移或精确偏航角**！具体轨迹与相遇时刻由下游工具⑤数值优化器自动求解。`along_lane_shift_m` 默认填 `0`（工具⑤会在锚点 ±8m 内自动搜索），仅在明显需粗调上游时填整 5 米（如 `-5`）。\n"
        f"1. {op_rule}\n"
        "2. **实拍视觉一票否决（看 CAM_F0！）**：若锚点 Ak 在 CAM_F0 中被施工围挡、工程机械、Road Closed 牌或路障挡住，严禁选用！优先利用真实视觉盲区（逆光/树荫/拐角/大车遮挡）或清晰无遮挡目标。\n"
        "3. **edit_existing 原车道约束**：工具⑤严禁把既有车跨车道横移（>1.5m）或掉头（>20°），只能选原车道行驶方向与目标冲突角色天然吻合的 V1..Vn。\n"
        "4. **add_vehicle 直接点选 A1..An**：所列锚点已 100% 通过高程、碰撞与隔离带预检，直接点选即可；仅当所有 Ak 都不满足意图时才填可选 `custom_zone_xy: [横向u, 前向v]`。\n"
        "5. **3DGS 约束与可解性**：自车不偏离原采集路线；冲突窗给粗略参考（落在 `[3.0, 7.5]` 内即可），确保安全策略仍留有反应/逃逸空间。若窄路被标有 `[可安全delay/remove]` 的晚入场干扰车封死退路，可在该分支填 `\"background_edits\": [{\"id\": \"L1\", \"action\": \"delay | remove\"}]`（优先 `delay` 保留车流，实在无空间再用 `remove`；无干扰车时留空 `[]`）。\n"
        "6. `unsuitable` 时 `checks` 至少一项为 `fail`、`branches` 为 `null` 并给 `retrieval_suggestion`；`ready` 时 `checks` 全为 `pass` 且至少 1 个有效分支。"
    )


def _clamp_window(win: Any) -> list[float]:
    if isinstance(win, list) and len(win) == 2 and all(isinstance(x, (int, float)) for x in win):
        t0, t1 = float(win[0]), float(win[1])
        t0 = max(EVAL_WINDOW_S[0], min(EVAL_WINDOW_S[1] - 0.5, t0))
        t1 = max(t0 + 0.5, min(EVAL_WINDOW_S[1], t1))
        return [round(t0, 2), round(t1, 2)]
    return [3.0, 5.5]


def parse_v2_decision(raw: str, *, max_branches: int = 3) -> dict[str, Any]:
    """Parse Tool 04 v2 JSON response (also gracefully accepts legacy single-plan payloads)."""
    answer = parse_json_object(raw)
    if not isinstance(answer, dict):
        raise ValueError("Tool 04 v2 VLM response must be a JSON object")
    suit = answer.get("suitability")
    if suit not in ("ready", "unsuitable"):
        raise ValueError(f"suitability must be ready or unsuitable, got {suit!r}")

    su_raw = answer.get("scene_understanding")
    scene_understanding = None
    if isinstance(su_raw, dict):
        vh = su_raw.get("visual_hazards")
        rs = su_raw.get("road_summary")
        scene_understanding = {
            "visual_hazards": str(vh).strip() if isinstance(vh, str) and vh.strip() else None,
            "road_summary": str(rs).strip() if isinstance(rs, str) and rs.strip() else None,
        }

    reasons_raw = answer.get("reasons")
    reasons = [str(r).strip() for r in (reasons_raw if isinstance(reasons_raw, list) else []) if str(r).strip()]
    checks_raw = answer.get("checks") if isinstance(answer.get("checks"), dict) else {}

    if suit == "unsuitable":
        checks = {
            k: (checks_raw.get(k) if checks_raw.get(k) in ("pass", "fail", "unknown") else "unknown")
            for k in ("road", "lanes", "space")
        }
        if "fail" not in checks.values():
            checks["space"] = "fail"
        sugg = answer.get("retrieval_suggestion")
        if not (isinstance(sugg, str) and sugg.strip()):
            sugg = "白天城市道路，符合目标车道拓扑与清晰交互视野"
        if not reasons:
            reasons = ["VLM判定当前底场景不满足目标交互条件。"]
        return {
            "suitability": "unsuitable",
            "scene_understanding": scene_understanding,
            "checks": checks,
            "reasons": reasons,
            "branches": None,
            "retrieval_suggestion": sugg.strip(),
        }

    checks = {"road": "pass", "lanes": "pass", "space": "pass"}
    if not reasons:
        reasons = ["底场景拓扑与实拍画面满足对抗编辑要求。"]

    raw_branches = answer.get("branches")
    # Graceful wrap if VLM emitted legacy single adapted_plan format
    if not isinstance(raw_branches, list) and isinstance(answer.get("adapted_plan"), dict):
        ap = answer["adapted_plan"]
        vid = answer.get("target_vehicle_id")
        op = "edit_existing" if vid else "add_vehicle"
        raw_branches = [{
            "branch_id": "B1",
            "priority": 1,
            "operation": op,
            "conflict_role": ap.get("conflict_role"),
            "target_vehicle_id": vid,
            "anchor_ids": None,
            "legacy_attack_plans": ap.get("attack_plans"),
            "maneuver": "stationary" if ap.get("conflict_role") == "stationary" else "moving",
            "target_window_s": answer.get("target_window_s"),
            "attack_edit_strategy": ap.get("attack_edit_strategy"),
            "ego_input_edit_strategy": ap.get("ego_input_edit_strategy"),
            "rationale": reasons[0],
        }]

    if not isinstance(raw_branches, list) or not raw_branches:
        raise ValueError("ready Tool 04 v2 response requires non-empty branches list")

    norm_branches: list[dict[str, Any]] = []
    for idx, br in enumerate(raw_branches[: max(max_branches, 5)], start=1):
        if not isinstance(br, dict):
            continue
        op = br.get("operation")
        if op not in ("edit_existing", "add_vehicle", "ego_only"):
            op = "edit_existing" if br.get("target_vehicle_id") else "add_vehicle"
        role = br.get("conflict_role")
        if role not in VALID_ROLES:
            role = None
        pri = br.get("priority")
        try:
            pri_i = max(1, min(5, int(pri)))
        except (TypeError, ValueError):
            pri_i = idx
        shift = br.get("along_lane_shift_m")
        try:
            shift_f = max(-15.0, min(15.0, float(shift))) if shift is not None else 0.0
        except (TypeError, ValueError):
            shift_f = 0.0
        aids_raw = br.get("anchor_ids")
        if isinstance(aids_raw, str) and aids_raw.strip():
            aids = [aids_raw.strip()]
        elif isinstance(aids_raw, list):
            aids = [str(a).strip() for a in aids_raw if str(a).strip()]
        else:
            aids = None
        man = br.get("maneuver")
        if man not in ("moving", "stationary"):
            man = "stationary" if role == "stationary" else "moving"
        strat = br.get("attack_edit_strategy")
        strat_s = str(strat).strip() if isinstance(strat, str) and strat.strip() else None
        ego_s = br.get("ego_input_edit_strategy")
        ego_s = str(ego_s).strip() if isinstance(ego_s, str) and ego_s.strip() else None
        rat = br.get("rationale")
        rat_s = str(rat).strip() if isinstance(rat, str) and rat.strip() else (strat_s or reasons[0])
        vid = br.get("target_vehicle_id")
        vid_s = str(vid).strip() if isinstance(vid, str) and vid.strip() else None
        cz = br.get("custom_zone_xy")
        cz_clean = (
            [float(cz[0]), float(cz[1])]
            if isinstance(cz, list) and len(cz) == 2 and all(isinstance(v, (int, float)) for v in cz)
            else None
        )
        raw_bg = br.get("background_edits")
        bg_clean: list[dict[str, Any]] | None = None
        if isinstance(raw_bg, list) and raw_bg:
            parsed_bg: list[dict[str, Any]] = []
            for item in raw_bg[:2]:
                if not isinstance(item, dict):
                    continue
                ref_id = str(item.get("id") or item.get("track_id") or item.get("track") or "").strip()
                act = str(item.get("action") or "").strip().lower()
                if not ref_id or act not in ("remove", "delay"):
                    continue
                ent_bg: dict[str, Any] = {"id": ref_id, "action": act}
                if act == "delay":
                    if isinstance(item.get("speed_scale"), (int, float)):
                        ent_bg["speed_scale"] = float(item["speed_scale"])
                    if isinstance(item.get("delay_s"), (int, float)):
                        ent_bg["delay_s"] = float(item["delay_s"])
                if isinstance(item.get("reason"), str) and item["reason"].strip():
                    ent_bg["reason"] = item["reason"].strip()[:160]
                parsed_bg.append(ent_bg)
            if parsed_bg:
                bg_clean = parsed_bg
        norm_branches.append({
            "branch_id": str(br.get("branch_id") or f"B{idx}").strip() or f"B{idx}",
            "priority": pri_i,
            "operation": op,
            "conflict_role": role,
            "target_vehicle_id": vid_s,
            "anchor_ids": aids,
            "along_lane_shift_m": round(shift_f, 2),
            "custom_zone_xy": cz_clean,
            "legacy_attack_plans": br.get("legacy_attack_plans"),
            "maneuver": man,
            "target_window_s": _clamp_window(br.get("target_window_s")),
            "attack_edit_strategy": strat_s,
            "ego_input_edit_strategy": ego_s,
            "background_edits": bg_clean,
            "rationale": rat_s,
        })

    norm_branches.sort(key=lambda b: b["priority"])
    return {
        "suitability": "ready",
        "scene_understanding": scene_understanding,
        "checks": checks,
        "reasons": reasons,
        "branches": norm_branches,
        "retrieval_suggestion": None,
    }


def _slide_along_polyline(
    poly_e0: list[list[float]],
    base_xy: list[float],
    shift_m: float,
    *,
    ox: float,
    oy: float,
    ego_hist_e0: list[list[float]],
    rhm_ok: Any,
) -> tuple[list[float], bool]:
    """Slide base_xy along directed E0-relative lane polyline by signed shift_m, verifying height & ego clearance."""
    if not poly_e0 or len(poly_e0) < 2 or abs(shift_m) < 0.4:
        return list(base_xy), False
    pts = [(float(p[0]), float(p[1])) for p in poly_e0]
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    total = cum[-1]
    if total < 1.0:
        return list(base_xy), False

    # Project base_xy onto polyline
    bx, by = float(base_xy[0]), float(base_xy[1])
    best_d = math.inf
    s_cur = 0.0
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        seg_l = math.hypot(dx, dy)
        if seg_l < 1e-6:
            continue
        t = max(0.0, min(1.0, ((bx - a[0]) * dx + (by - a[1]) * dy) / (seg_l * seg_l)))
        px, py = a[0] + t * dx, a[1] + t * dy
        d = math.hypot(bx - px, by - py)
        if d < best_d:
            best_d = d
            s_cur = cum[i] + t * seg_l

    s_target = max(0.0, min(total, s_cur + float(shift_m)))
    # Interpolate position + unit tangent at s_target
    nx, ny, ux, uy = bx, by, 1.0, 0.0
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        if cum[i] <= s_target <= cum[i + 1] + 1e-6:
            seg_l = max(1e-6, cum[i + 1] - cum[i])
            frac = max(0.0, min(1.0, (s_target - cum[i]) / seg_l))
            nx = a[0] + frac * (b[0] - a[0])
            ny = a[1] + frac * (b[1] - a[1])
            ux = (b[0] - a[0]) / seg_l
            uy = (b[1] - a[1]) / seg_l
            break

    # Verify >= 8m from ego 0..1.5s and valid 4-corner road_height_map
    if ego_hist_e0 and min(math.hypot(nx - ex, ny - ey) for ex, ey in ego_hist_e0) < 8.0:
        return list(base_xy), False
    if rhm_ok is not None and not rhm_ok(ox + nx, oy + ny, ux, uy):
        return list(base_xy), False
    return [round(nx, 2), round(ny, 2)], True


def _display_xy_to_e0_en(
    xy: list[float],
    rendered: dict[str, Any],
    frames_path: Path,
) -> list[float] | None:
    """Convert BEV display [u, v] (ego_up) or [dx, dy] (north_up) to E0-relative East/North [dx, dy]."""
    if not (isinstance(xy, list) and len(xy) == 2):
        return None
    if rendered.get("bev_frame") != "ego_up":
        return [float(xy[0]), float(xy[1])]
    yaw0 = rendered.get("ego_heading0_rad")
    if not isinstance(yaw0, (int, float)):
        try:
            frames = json.loads(frames_path.read_text(encoding="utf-8"))
            m = frames[0]["ego2global"]
            yaw0 = math.atan2(float(m[1][0]), float(m[0][0]))
        except Exception:
            return None
    u, v = float(xy[0]), float(xy[1])  # u = -lat (+right), v = lon (+fwd)
    c, s = math.cos(float(yaw0)), math.sin(float(yaw0))
    dx = v * c + u * s
    dy = v * s - u * c
    return [round(dx, 2), round(dy, 2)]


def _snap_custom_zone_to_lane(
    custom_e0_en: list[float],
    rendered: dict[str, Any],
    *,
    ox: float,
    oy: float,
    rhm_ok: Any,
    max_radius_m: float = 10.0,
) -> list[float] | None:
    """Snap a VLM custom_zone point onto the nearest road-height-valid placeable lane point (0 retries)."""
    lanes = rendered.get("placeable_lanes") or []
    ego = rendered.get("ego_bev_xy") or []
    ego_hist = ego[: min(4, len(ego))]
    sx, sy = float(custom_e0_en[0]), float(custom_e0_en[1])
    best: tuple[float, float, float] | None = None
    for lane in lanes:
        if not isinstance(lane, list) or len(lane) < 2:
            continue
        for (ax, ay), (bx, by) in zip(lane, lane[1:]):
            dx, dy = float(bx) - float(ax), float(by) - float(ay)
            seg_l = math.hypot(dx, dy)
            if seg_l < 1e-6:
                continue
            ux, uy = dx / seg_l, dy / seg_l
            t = max(0.0, min(1.0, ((sx - float(ax)) * ux + (sy - float(ay)) * uy) / seg_l))
            px, py = float(ax) + t * dx, float(ay) + t * dy
            d = math.hypot(px - sx, py - sy)
            if d > max_radius_m:
                continue
            if ego_hist and min(math.hypot(px - float(ex), py - float(ey)) for ex, ey in ego_hist) < 8.0:
                continue
            if rhm_ok is not None and not rhm_ok(ox + px, oy + py, ux, uy):
                continue
            if best is None or d < best[0]:
                best = (d, px, py)
    return [round(best[1], 2), round(best[2], 2)] if best is not None else None


def resolve_and_build_branches(
    *,
    data: Any,
    rendered: dict[str, Any],
    raw_branches: list[dict[str, Any]],
    op_scope: str,
    editable_nearby: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    planning_frames_path: Path,
    scene_dir: Path | None,
    map_xy_to_local_fn: Any,
    load_rhm_fn: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate VLM branches against V1..Vn / A1..An and build schema-valid AttackInputs."""
    frames_orig = Path(data.scene_ref.frames_path)
    try:
        f0 = json.loads(planning_frames_path.read_text(encoding="utf-8"))[0]
        ox = float(f0["ego2global"][0][3])
        oy = float(f0["ego2global"][1][3])
    except Exception:
        ox, oy = 0.0, 0.0
    rhm_ok = load_rhm_fn(scene_dir) if scene_dir is not None else None
    ego_bev = rendered.get("ego_bev_xy") or []
    ego_hist_e0 = ego_bev[: min(4, len(ego_bev))]

    v_by_id = {str(v["vehicle"]): v for v in editable_nearby if v.get("vehicle")}
    a_by_id = {str(a["id"]).upper(): a for a in anchors if a.get("id")}

    other_kin = (data.scenario_result.kinematics or {}).get("other") or {}
    kin_note = ""
    if other_kin:
        motion_desc = "静止" if other_kin.get("is_stationary") else (
            "左转" if float(other_kin.get("yaw_change_deg", 0.0)) >= 25.0 else (
                "右转" if float(other_kin.get("yaw_change_deg", 0.0)) <= -25.0 else "直行/小幅变向"
            )
        )
        kin_note = f" 目标车定性运动趋势：{motion_desc}（具体速度与轨迹数值由工具5结合当前道路微调）。"

    resolved: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    # Build lookup for validated 3DGS-safe background vehicle edits (strictly moving ckpt rigid_objects).
    from common.background_edits import eligible_background_tracks, normalize_background_edits
    sample_root_bg = Path(data.scene_ref.sample_root)
    try:
        frames_list_bg = (
            json.loads(frames_orig.read_text(encoding="utf-8"))
            if isinstance(frames_orig, Path) and frames_orig.is_file()
            else (frames_orig if isinstance(frames_orig, list) else [])
        )
    except Exception:
        frames_list_bg = []
    bg_eligible = eligible_background_tracks(sample_root_bg, frames_list_bg, require_ckpt=True) if frames_list_bg else {}
    bg_alias_map: dict[str, str] = {}
    for idx_l, lv in enumerate(rendered.get("late_entering_vehicles") or [], start=1):
        tid_l = str(lv.get("track") or "")
        if tid_l in bg_eligible:
            lid = str(lv.get("id") or f"L{idx_l}").upper()
            bg_alias_map[lid] = tid_l
            bg_alias_map[tid_l] = tid_l
            bg_alias_map[tid_l[:8]] = tid_l
    for v in editable_nearby:
        tid_v = str(v.get("track") or "")
        if tid_v in bg_eligible:
            bg_alias_map[str(v["vehicle"]).upper()] = tid_v
            bg_alias_map[tid_v] = tid_v
            bg_alias_map[tid_v[:8]] = tid_v
    for tid_e in bg_eligible:
        bg_alias_map.setdefault(tid_e, tid_e)
        bg_alias_map.setdefault(tid_e[:8], tid_e)

    def _resolve_branch_bg_edits(raw_bg_list: Any, *, exclude_target: str | None = None) -> list[dict[str, Any]] | None:
        if not isinstance(raw_bg_list, list) or not raw_bg_list:
            return None
        resolved_bg: list[dict[str, Any]] = []
        for item in raw_bg_list[:2]:
            if not isinstance(item, dict):
                continue
            key_raw = str(item.get("id") or item.get("track_id") or item.get("track") or "").strip()
            tid = bg_alias_map.get(key_raw) or bg_alias_map.get(key_raw.upper()) or bg_alias_map.get(key_raw[:8])
            if not tid or tid == exclude_target or tid not in bg_eligible:
                continue
            act = str(item.get("action") or "").strip().lower()
            if act == "delay" and not bg_eligible[tid].get("can_delay"):
                continue
            if act == "remove" and not bg_eligible[tid].get("can_remove"):
                continue
            entry: dict[str, Any] = {"track_id": tid, "action": act, "source": "tool04"}
            if act == "delay":
                if isinstance(item.get("speed_scale"), (int, float)):
                    entry["speed_scale"] = max(0.0, min(0.95, float(item["speed_scale"])))
                elif isinstance(item.get("delay_s"), (int, float)):
                    entry["delay_s"] = max(0.0, min(8.0, float(item["delay_s"])))
                else:
                    entry["speed_scale"] = 0.25
            if item.get("reason"):
                entry["reason"] = str(item["reason"])[:160]
            resolved_bg.append(entry)
        try:
            norm = normalize_background_edits(resolved_bg)
            return norm or None
        except ValueError:
            return None

    for br in raw_branches:
        if len(resolved) >= data.max_branches:
            break
        op = br["operation"]
        if op_scope != "auto_multi" and op != op_scope:
            dropped.append({"branch_id": br["branch_id"], "reason": f"operation {op!r} disallowed under scope {op_scope!r}"})
            continue

        strat = br.get("attack_edit_strategy") or br.get("rationale") or data.scenario_result.target_scene
        instruction = (
            f"{strat}{kin_note}".strip()
            if data.mode == "corner_case"
            else f"{data.scenario_result.target_scene} {strat}{kin_note}".strip()
        )
        win = br.get("target_window_s") or [3.0, 5.5]

        if op == "edit_existing":
            vid = br.get("target_vehicle_id")
            match = v_by_id.get(str(vid or ""))
            if match is None:
                dropped.append({"branch_id": br["branch_id"], "reason": f"target_vehicle_id {vid!r} not in editable 3DGS pool {sorted(v_by_id)}"})
                continue
            dedup_key = ("edit_existing", str(match["track"]))
            if dedup_key in seen_keys:
                dropped.append({"branch_id": br["branch_id"], "reason": f"duplicate edit_existing target {vid}"})
                continue
            seen_keys.add(dedup_key)

            bg_edits = _resolve_branch_bg_edits(br.get("background_edits"), exclude_target=str(match["track"]))
            req: dict[str, Any] = {
                "scene_ref": data.scene_ref.model_dump(mode="json"),
                "instruction": instruction,
                "operation": "edit_existing",
                "target_track": match["track"],
                "prepare_ego_history": False,
                "constraints": {"no_ego_contact_until_s": 3.0, "target_window_s": [3.0, 7.5]},
            }
            if bg_edits:
                req["background_edits"] = bg_edits
            if data.scenario_result.kinematics:
                req["reference_kinematics"] = data.scenario_result.kinematics
            if data.scenario_result.source_bev_image:
                req["reference_bev_image"] = data.scenario_result.source_bev_image
            validated_ai = AttackInput.model_validate(req).model_dump(mode="json")

            resolved.append({
                "branch_id": f"B{len(resolved) + 1}",
                "priority": len(resolved) + 1,
                "operation": "edit_existing",
                "conflict_role": br.get("conflict_role"),
                "target_vehicle_id": str(vid),
                "target_track": str(match["track"]),
                "anchor_ids": None,
                "along_lane_shift_m": None,
                "maneuver": br.get("maneuver") or "moving",
                "target_window_s": win,
                "attack_edit_strategy": strat,
                "ego_input_edit_strategy": br.get("ego_input_edit_strategy"),
                "background_edits": bg_edits,
                "rationale": br["rationale"],
                "attack_input": validated_ai,
                "_attack_plans_e0": None,
            })

        elif op == "add_vehicle":
            chosen_aids: list[str] = []
            plans_e0: list[dict[str, Any]] = []
            plans_local: list[dict[str, Any]] = []
            shift_m = float(br.get("along_lane_shift_m") or 0.0)
            slid_applied = False

            for raw_aid in (br.get("anchor_ids") or []):
                aid_norm = str(raw_aid).strip().upper()
                anc = a_by_id.get(aid_norm)
                if anc is None or aid_norm in chosen_aids:
                    continue
                e0_xy = list(anc["e0_en_xy"])
                if not chosen_aids and abs(shift_m) >= 0.4:
                    e0_xy, slid_applied = _slide_along_polyline(
                        anc.get("lane_polyline_e0") or [],
                        e0_xy,
                        shift_m,
                        ox=ox,
                        oy=oy,
                        ego_hist_e0=ego_hist_e0,
                        rhm_ok=rhm_ok,
                    )
                local_xy = map_xy_to_local_fn(frames_orig, e0_xy) or list(anc["local_xy_m"])
                chosen_aids.append(aid_norm)
                plans_e0.append({"start_xy": e0_xy, "rationale": f"{aid_norm}: {anc['summary']}"})
                plans_local.append({
                    "anchor_id": aid_norm,
                    "start_xy_m": local_xy,
                    "lane_yaw_rad": anc.get("lane_yaw_rad"),
                    "local_yaw_rad": anc.get("local_yaw_rad"),
                    "t_meet_s": anc.get("t_meet_s"),
                    "est_speed_mps": anc.get("est_speed_mps"),
                    "rationale": f"{aid_norm} ({anc['role']}): {br['rationale']}",
                })

            # Optional fallback: custom_zone_xy snapped deterministically onto legal road height map
            if not plans_local and br.get("custom_zone_xy") is not None:
                cz_e0 = _display_xy_to_e0_en(br["custom_zone_xy"], rendered, frames_orig)
                snapped = _snap_custom_zone_to_lane(cz_e0, rendered, ox=ox, oy=oy, rhm_ok=rhm_ok) if cz_e0 else None
                if snapped is not None:
                    loc = map_xy_to_local_fn(frames_orig, snapped)
                    if loc is not None:
                        plans_e0.append({"start_xy": snapped, "rationale": f"custom_zone_snapped: {br['rationale']}"})
                        plans_local.append({"start_xy_m": loc, "rationale": br["rationale"]})

            if not plans_local:
                dropped.append({
                    "branch_id": br["branch_id"],
                    "reason": f"add_vehicle branch has no valid anchor_ids (got {br.get('anchor_ids')!r}, available {sorted(a_by_id)})",
                })
                continue

            primary_key = chosen_aids[0] if chosen_aids else f"cz:{plans_local[0]['start_xy_m']}"
            dedup_key = ("add_vehicle", f"{primary_key}:{br.get('conflict_role')}:{br.get('maneuver')}")
            if dedup_key in seen_keys:
                dropped.append({"branch_id": br["branch_id"], "reason": f"duplicate add_vehicle branch on {primary_key}"})
                continue
            seen_keys.add(dedup_key)

            maneuver = br.get("maneuver") or ("stationary" if other_kin.get("is_stationary") else "moving")
            late_vehicles = list(rendered.get("late_entering_vehicles") or [])
            if late_vehicles and maneuver != "stationary":
                large_note = next((lv for lv in late_vehicles if lv.get("large_vehicle")), late_vehicles[0])
                instruction = (
                    f"{instruction}（注意：t={large_note.get('first_t_s')}..{large_note.get('last_t_s')}s "
                    f"有长{large_note['size_m'][0]:.1f}m背景车进入通道，冲突后请继续顺流驶离切勿停在窄路阻挡）"
                ).strip()
            bg_edits = _resolve_branch_bg_edits(br.get("background_edits"))
            req = {
                "scene_ref": data.scene_ref.model_dump(mode="json"),
                "instruction": instruction,
                "operation": "add_vehicle",
                "maneuver": maneuver,
                **({"vehicle": data.vehicle.model_dump(mode="json")} if data.vehicle is not None else
                   {"vehicle_catalog_class": data.vehicle_catalog_class or "any"}),
                "prepare_ego_history": False,
                "constraints": {"no_ego_contact_until_s": 3.0, "target_window_s": [3.0, 7.5]},
                **({"background_edits": bg_edits} if bg_edits else {}),
                "spatial_hint": {
                    "attack_start_xy_m": plans_local[0]["start_xy_m"],
                    "attack_start_candidates_xy_m": [p["start_xy_m"] for p in plans_local],
                    "attack_plans_local": plans_local,
                    "anchor_ids": chosen_aids or None,
                    "soft_search_radius_m": DEFAULT_SOFT_SEARCH_RADIUS_M,
                    "along_lane_shift_applied_m": shift_m if slid_applied else 0.0,
                    **({"late_entering_vehicles": late_vehicles} if late_vehicles else {}),
                },
            }
            if data.scenario_result.kinematics:
                req["reference_kinematics"] = data.scenario_result.kinematics
            if data.scenario_result.source_bev_image:
                req["reference_bev_image"] = data.scenario_result.source_bev_image
            validated_ai = AttackInput.model_validate(req).model_dump(mode="json")

            resolved.append({
                "branch_id": f"B{len(resolved) + 1}",
                "priority": len(resolved) + 1,
                "operation": "add_vehicle",
                "conflict_role": br.get("conflict_role") or (a_by_id[chosen_aids[0]]["role"] if chosen_aids else None),
                "target_vehicle_id": None,
                "target_track": None,
                "anchor_ids": chosen_aids or None,
                "along_lane_shift_m": round(shift_m, 2) if slid_applied else 0.0,
                "maneuver": maneuver,
                "target_window_s": win,
                "attack_edit_strategy": strat,
                "ego_input_edit_strategy": br.get("ego_input_edit_strategy"),
                "background_edits": bg_edits,
                "rationale": br["rationale"],
                "attack_input": validated_ai,
                "_attack_plans_e0": plans_e0,
            })

    return resolved, dropped

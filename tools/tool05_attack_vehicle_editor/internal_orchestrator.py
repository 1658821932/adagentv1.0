"""Tool 05 internal autonomous editor: freely coordinates delete_vehicles, edit_ego, add_attack_vehicle, and verify_attack."""
from __future__ import annotations

import base64
import json
import math
import time
import uuid
from pathlib import Path
from common.llm_audit import record_tool_exchange
from typing import Any

from common.vehicle_deletion import (
    apply_vehicle_deletion,
    list_deletable_rigid_tracks,
)


def _encode_image(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def _summarize_scene_vehicles(frames_path: Path, deletable_set: set[str], radius_m: float = 35.0) -> list[dict[str, Any]]:
    data = json.loads(frames_path.read_text(encoding="utf-8"))
    frames = data if isinstance(data, list) else data.get("frames", [])
    if not frames:
        return []
    f0 = frames[0]
    anns = f0.get("anns") or {}
    boxes = anns.get("gt_boxes") or []
    names = anns.get("gt_names") or []
    tids = anns.get("track_tokens") or []
    vels = anns.get("gt_velocity_3d") or []
    out: list[dict[str, Any]] = []
    for i, b in enumerate(boxes):
        name = str(names[i]) if i < len(names) else ""
        if name not in ("vehicle", "car", "truck", "bus", "bicycle", "motorcycle", "construction_vehicle"):
            continue
        tid = str(tids[i]) if i < len(tids) else ""
        x, y = float(b[0]), float(b[1])
        dist = math.hypot(x, y)
        if dist > radius_m:
            continue
        spd = 0.0
        if i < len(vels) and vels[i] is not None and len(vels[i]) >= 2:
            vx, vy = float(vels[i][0]), float(vels[i][1])
            if math.isfinite(vx) and math.isfinite(vy):
                spd = math.hypot(vx, vy)
        out.append({
            "track_id": tid,
            "label": name,
            "lon_m": round(x, 1),
            "lat_m": round(y, 1),
            "dist_m": round(dist, 1),
            "speed_mps": round(spd, 2),
            "deletable": tid in deletable_set,
        })
    out.sort(key=lambda r: r["dist_m"])
    return out[:14]


def _ego_speed_t0(frames_path: Path) -> float | None:
    data = json.loads(frames_path.read_text(encoding="utf-8"))
    frames = data if isinstance(data, list) else data.get("frames", [])
    if len(frames) < 2:
        return None
    p0 = frames[0].get("ego2global")
    p1 = frames[1].get("ego2global")
    t0 = frames[0].get("timestamp")
    t1 = frames[1].get("timestamp")
    if p0 and p1 and t0 is not None and t1 is not None and t1 > t0:
        dt = (t1 - t0) / 1e6
        dx = float(p1[0][3]) - float(p0[0][3])
        dy = float(p1[1][3]) - float(p0[1][3])
        return round(math.hypot(dx, dy) / dt, 2)
    return None


def _make_clean_scene_view(
    src_scene_dir: Path,
    orig_scene_dir: Path,
    deleted_json_path: Path | None = None,
    tag: str = "view",
) -> Path:
    """Create a zero-copy symlink view of a frozen edited scene WITHOUT stale ego-history.json / freeze-info.json,
    filling any missing top-level scene entries from orig_scene_dir so downstream edit_ego / add_attack_vehicle /
    delete_vehicles compose losslessly in ANY order."""
    out_root = (
        Path(__file__).resolve().parents[2]
        / "mcp_servers/scene_editing/runtime"
        / f"int_{tag}_{uuid.uuid4().hex[:10]}"
        / "scene"
    )
    out_root.mkdir(parents=True, exist_ok=True)
    skip = {"ego-history.json", "freeze-info.json", "official-map-source.json"}
    present: set[str] = set()
    for entry in src_scene_dir.iterdir():
        if entry.name in skip:
            continue
        (out_root / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
        present.add(entry.name)
    # Fill any missing top-level scene files (manifest.json, asset, asset_config.yaml, maps, etc.) from orig_scene_dir
    for entry in orig_scene_dir.iterdir():
        if entry.name in skip or entry.name in present:
            continue
        (out_root / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    if deleted_json_path and deleted_json_path.is_file():
        dst = out_root / "deleted_tracks.json"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.write_text(deleted_json_path.read_text(encoding="utf-8"), encoding="utf-8")
    return out_root


def _sync_result_metadata(
    inner: dict[str, Any],
    deleted_json_path: Path | None,
    merged_asset_folder_path: str | None,
    attack_target_track: str | None,
) -> None:
    """Ensure deleted_tracks.json and merged 3DGS attack asset path are preserved on every intermediate/final result."""
    if deleted_json_path and deleted_json_path.is_file():
        txt = deleted_json_path.read_text(encoding="utf-8")
        for k_dir in (
            inner.get("frozen_scene_path"),
            (inner.get("simulation_input") or {}).get("scenario_data_folder_path"),
        ):
            if k_dir and Path(k_dir).is_dir():
                dst = Path(k_dir) / "deleted_tracks.json"
                if dst.is_symlink():
                    dst.unlink()
                dst.write_text(txt, encoding="utf-8")
    if merged_asset_folder_path and Path(merged_asset_folder_path).is_dir():
        sim_in = inner.get("simulation_input")
        if isinstance(sim_in, dict):
            sim_in["asset_folder_path"] = merged_asset_folder_path
    if attack_target_track and not inner.get("target_track"):
        inner["target_track"] = attack_target_track


def _run_lightweight_sim(attack_result: dict[str, Any]) -> dict[str, Any]:
    """Run a fast closed-loop Tool 06 rollout (no video, no 8192 dense reward) to obtain fresh ego_sim_frames_path & PDM."""
    from tools.tool06_policy_runner.real import run as run_t06

    t0 = time.monotonic()
    r6 = run_t06({
        "attack_result": attack_result,
        "visualize_video": False,
        "with_dense_reward_manager": False,
    })
    elapsed = round(time.monotonic() - t0, 2)
    if r6.get("status") != "success":
        return {
            "status": "error",
            "elapsed_s": elapsed,
            "error": str((r6.get("error") or {}).get("message") or r6)[:300],
        }
    res = r6["result"]
    avg = (res.get("pdm_subscores") or {}).get("overall_average") or {}
    score = avg.get("score")
    fvs = avg.get("first_violation_step")
    return {
        "status": "ok",
        "elapsed_s": elapsed,
        "ego_sim_frames_path": res.get("ego_sim_frames_path"),
        "rollout_bev_image": res.get("rollout_bev_image"),
        "pdm_score": score,
        "no_at_fault_collisions": avg.get("no_at_fault_collisions"),
        "drivable_area_compliance": avg.get("drivable_area_compliance"),
        "time_to_collision_within_bound": avg.get("time_to_collision_within_bound"),
        "ego_progress": avg.get("ego_progress"),
        "first_violation_step": fvs,
        "triggered_failure": bool(score is not None and float(score) < 0.5 and fvs is not None),
    }


def _check_attack_track_present(frames_path: Path, track_id: str | None) -> dict[str, Any]:
    if not track_id:
        return {"present_frames": 0, "total_frames": 0}
    data = json.loads(frames_path.read_text(encoding="utf-8"))
    frames = data if isinstance(data, list) else data.get("frames", [])
    present = 0
    for fr in frames:
        tids = (fr.get("anns") or {}).get("track_tokens") or []
        if track_id in tids:
            present += 1
    return {"present_frames": present, "total_frames": len(frames)}


INTERNAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "delete_vehicles",
            "description": (
                "零拷贝删除背景动态车辆（仅可删除 deletable=true 的车辆，静态烘培车不可删）。"
                "可在任意步骤调用，清出同车道或邻道交互空间，不会丢失已有自车或攻击车编辑。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "track_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "要删除的车辆 track_id 列表（必须来自 deletable=true）",
                    },
                    "reason": {"type": "string", "description": "简述为何删除这些车"},
                },
                "required": ["track_ids", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_ego",
            "description": (
                "编辑自车 0-1.5s 历史速度或轨迹（优先传 target_speed_mps，仅需 ~10 秒）。"
                "支持在加攻击车之前或之后任意调用：若场景中已有攻击车，会通过精确 3D 重投影完整保留攻击车与删车结果！"
                "修改后若场景已有攻击车，需再调 verify_attack 验证新自车轨迹与攻击车的实际闭环效果。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_speed_mps": {"type": "number", "description": "1.5s 接管目标速度 (m/s)，沿原车道平滑调速"},
                    "ego_instruction": {"type": "string", "description": "需要改轨迹/航向时的自车编辑指令"},
                    "ego_zone": {
                        "type": "object",
                        "properties": {
                            "center_xy": {"type": "array", "items": {"type": "number"}},
                            "radius_m": {"type": "number"},
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_attack_vehicle",
            "description": (
                "在当前工作场景中添加一辆攻击车（静止 stationary 或运动 moving）。"
                "调用前若场景经过删车或改自车，系统会自动先跑一次轻量仿真刷新最新自车闭环轨迹再规划攻击车。"
                "添加成功后请调 verify_attack 验证闭环事故效果。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "attack_maneuver": {"type": "string", "enum": ["stationary", "moving"]},
                    "attack_instruction": {"type": "string", "description": "详细的攻击车位置、方向、速度与交互意图"},
                    "attack_vehicle_class": {"type": "string", "description": "如 car / suv / truck"},
                    "attack_zone": {
                        "type": "object",
                        "properties": {
                            "center_xy": {"type": "array", "items": {"type": "number"}},
                            "radius_m": {"type": "number"},
                        },
                    },
                },
                "required": ["attack_maneuver", "attack_instruction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_attack",
            "description": (
                "独立的攻击验证步骤（~25s 轻量闭环仿真，无视频/无稠密词表开销）："
                "基于当前已叠加的所有编辑（删车 + 自车编辑 + 攻击车），真实运行闭环并检查是否触发预期事故（PDM<0.5 且有 first_violation_step）。"
                "若效果不理想（例如自车提前刹停未撞上），可根据返回的 PDM/NC/DAC/EP 继续微调 edit_ego、delete_vehicles 或 add_attack_vehicle 再验证。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "note": {"type": "string", "description": "本次验证关注的重点"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_edit",
            "description": "完成编辑并提交最终场景。若场景中添加了攻击车，请确保最新状态已通过 verify_attack 验证。",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "总结你做了哪些编辑以及 verify_attack 的闭环验证结果"},
                },
                "required": ["summary"],
            },
        },
    },
]


SYSTEM_PROMPT = (
    "你是 Tool 05（统一场景编辑器）的内部执行专家。你可以按任意需要的顺序自由组合 4 个原子工具：\n"
    "1. `delete_vehicles`: ~2s 零拷贝删除挡路的可删动态车（只能删 deletable=true，绝不删静态车）；\n"
    "2. `edit_ego`: ~10s 调整自车 0-1.5s 速度或轨迹（可随时按需调用，不强制要求编辑自车；即使在加完攻击车后调用，也会精确 3D 保留攻击车）；\n"
    "3. `add_attack_vehicle`: 添加静止或运动攻击车（若之前删过车或改过自车，系统会自动先轻量仿真刷新自车轨迹再规划攻击车）；\n"
    "4. `verify_attack`: ~25s 独立攻击验证，真实闭环检查当前场景是否触发预期事故；若未触发，可继续微调自车/删车/攻击车后再验证。\n"
    "完成目标后调用 `finish_edit` 提交最终场景。\n\n"
    "核心原则：\n"
    "- 先看清周围车辆表（lon_m>0 在自车前方，lat_m>0 在自车左侧、lat_m<0 在自车右侧，|lat_m|<=1.5m 在同车道）。\n"
    "- 若同车道正前方或目标交互区域有 `deletable=true` 背景车挡路，可先 `delete_vehicles` 清障。\n"
    "- 不需要改自车就不要调 `edit_ego`；但若 `verify_attack` 显示自车太慢提前刹停，完全可以直接补调 `edit_ego` 提速再 `verify_attack`，无需重做攻击车！\n"
    "- **只要添加了攻击车，最后一步必须经由 `verify_attack` 确认闭环效果**。"
)


def run_autonomous_edit(
    *,
    scene_ref: dict[str, Any],
    goal_instruction: str,
    reference_bev_image: str | None = None,
    base_bev_image: str | None = None,
    ego_reference_frames_path: str | None = None,
    max_steps: int = 8,
    timeout: int = 480,
    llm_client: Any = None,
) -> dict[str, Any]:
    """Run Tool 05 internal ReAct coordinator with lossless arbitrary-order composition,
    pre-attack fresh ego simulation, and standalone verify_attack."""
    from agent.llm_client import LLMClient
    from tools.tool05_attack_vehicle_editor.real import run as run_atomic_t05

    client = llm_client or LLMClient(component="attack_editor")
    work_scene_ref = dict(scene_ref)
    work_frames = Path(work_scene_ref["frames_path"]).expanduser().resolve()
    orig_scene_dir = work_frames.parent.parent
    deletable_set = list_deletable_rigid_tracks(orig_scene_dir)

    last_atomic_result: dict[str, Any] | None = None
    merged_asset_folder_path: str | None = None
    attack_target_track: str | None = None
    deleted_tracks_accum: list[str] = []
    deleted_json_path: Path | None = None
    current_ego_ref: str | None = ego_reference_frames_path
    ego_ref_stale: bool = not bool(ego_reference_frames_path)
    attack_verified: bool = False
    last_verify_result: dict[str, Any] | None = None
    trace: list[dict[str, Any]] = []

    vehs = _summarize_scene_vehicles(work_frames, deletable_set)
    base_v0 = _ego_speed_t0(work_frames)

    user_text = (
        f"编辑目标:\n{goal_instruction}\n\n"
        f"当前底场景状态:\n"
        "- scene_token: " + str(work_scene_ref.get("scene_token")) + "\n"
        f"- 当前自车初速 base_v0: {base_v0} m/s\n"
        f"- t=0 附近车辆列表（lon_m>0前方, lat_m>0左侧, lat_m<0右侧; deletable=true 才可删）:\n"
        f"{json.dumps(vehs, ensure_ascii=False, indent=2)}\n\n"
        f"请自主决定编辑步骤；若添加了攻击车，完成后请调 verify_attack 确认效果再 finish_edit。"
    )
    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    if reference_bev_image and Path(reference_bev_image).is_file():
        user_content.append({"type": "image_url", "image_url": {"url": _encode_image(Path(reference_bev_image))}})
    if base_bev_image and Path(base_bev_image).is_file():
        user_content.append({"type": "image_url", "image_url": {"url": _encode_image(Path(base_bev_image))}})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    def _ensure_exportable_result() -> dict[str, Any] | None:
        nonlocal last_atomic_result
        if last_atomic_result is not None:
            _sync_result_metadata(last_atomic_result, deleted_json_path, merged_asset_folder_path, attack_target_track)
            return last_atomic_result
        if deleted_tracks_accum:
            res = run_atomic_t05({
                "scene_ref": scene_ref,
                "delete_vehicle_tracks": deleted_tracks_accum,
                "timeout": timeout,
            })
            if res.get("status") == "success":
                last_atomic_result = res["result"]
                _sync_result_metadata(last_atomic_result, deleted_json_path, merged_asset_folder_path, attack_target_track)
                return last_atomic_result
        return None

    for step in range(1, max_steps + 1):
        resp = client.call_functions(messages=messages, tools=INTERNAL_TOOLS)
        msg = resp.get("message") or resp
        tool_calls = msg.get("tool_calls") or resp.get("tool_calls") or []
        content = msg.get("content") or resp.get("content") or ""
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            assistant_msg["tool_calls"] = tool_calls
        messages.append(assistant_msg)

        if not tool_calls:
            messages.append({
                "role": "user",
                "content": "请直接调用工具（delete_vehicles / edit_ego / add_attack_vehicle / verify_attack / finish_edit）。",
            })
            continue

        finished = False
        for tc in tool_calls:
            tc_id = tc.get("id", f"tc_{step}")
            fn = tc.get("function") or {}
            fn_name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            t0 = time.monotonic()
            print(f"  [Tool05-Internal step {step}] -> {fn_name}({json.dumps(args, ensure_ascii=False)[:180]})", flush=True)

            if fn_name == "finish_edit":
                # Enforce: if an attack vehicle exists and latest state is not yet verified, run verify_attack first!
                if attack_target_track and not attack_verified:
                    exportable = _ensure_exportable_result()
                    if exportable is not None:
                        print("  [Tool05-Internal] auto-running final verify_attack before finish_edit...", flush=True)
                        v_out = _run_lightweight_sim(exportable)
                        v_out["attack_track_check"] = _check_attack_track_present(work_frames, attack_target_track)
                        last_verify_result = v_out
                        attack_verified = True
                        if v_out.get("ego_sim_frames_path"):
                            current_ego_ref = v_out["ego_sim_frames_path"]
                            ego_ref_stale = False
                        trace.append({"step": step, "tool": "auto_verify_attack", "args": {}, "result": v_out, "elapsed_s": v_out.get("elapsed_s", 0)})
                finished = True
                tool_out = {"status": "finished", "summary": args.get("summary", ""), "last_verify": last_verify_result}
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})
                break

            elif fn_name == "delete_vehicles":
                req_ids = [str(x) for x in (args.get("track_ids") or []) if str(x).strip()]
                try:
                    del_dir = Path(__file__).resolve().parents[2] / "mcp_servers/scene_editing/runtime" / f"int_del_{uuid.uuid4().hex[:10]}"
                    del_info = apply_vehicle_deletion(
                        scene_dir=work_frames.parent.parent,
                        out_scene_dir=del_dir / "scene",
                        track_ids=req_ids,
                    )
                    new_scene = Path(del_info["cleaned_scene_dir"])
                    work_frames = Path(del_info["frames_path"])
                    deleted_tracks_accum = list(del_info["deleted_tracks"])
                    deleted_json_path = Path(del_info["deleted_tracks_json"])
                    work_scene_ref = dict(
                        work_scene_ref,
                        sample_root=str(new_scene),
                        frames_path=str(work_frames),
                        cameras_path=str(new_scene / "metadata/cameras.json"),
                        manifest_path=str(new_scene / "manifest.json"),
                    )
                    ego_ref_stale = True
                    # If we already have last_atomic_result (e.g. after add_attack_vehicle), also update its frames/deleted_tracks
                    if last_atomic_result is not None:
                        attack_verified = False
                        # Re-export cleanly via lightweight ego_only? Better: update frozen_scene & native_attack deleted_tracks
                        _sync_result_metadata(last_atomic_result, deleted_json_path, merged_asset_folder_path, attack_target_track)
                    rem = _summarize_scene_vehicles(work_frames, deletable_set)
                    tool_out = {
                        "status": "ok",
                        "deleted_tracks": deleted_tracks_accum,
                        "removed_box_instances": del_info["removed_box_instances"],
                        "remaining_nearby_vehicles": rem[:10],
                    }
                except Exception as exc:
                    tool_out = {"status": "error", "error": str(exc)}
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})

            elif fn_name == "edit_ego":
                call_in: dict[str, Any] = {
                    "scene_ref": work_scene_ref,
                    "edit_ego": True,
                    "add_attack_vehicle": False,
                    "timeout": timeout,
                }
                if reference_bev_image:
                    call_in["reference_bev_image"] = reference_bev_image
                if args.get("target_speed_mps") is not None:
                    call_in["ego_target_speed_mps"] = float(args["target_speed_mps"])
                if args.get("ego_instruction"):
                    call_in["ego_instruction"] = str(args["ego_instruction"])
                if args.get("ego_zone"):
                    call_in["ego_zone"] = args["ego_zone"]
                res = run_atomic_t05(call_in)
                if res.get("status") == "success":
                    inner = res["result"]
                    _sync_result_metadata(inner, deleted_json_path, merged_asset_folder_path, attack_target_track)
                    last_atomic_result = inner
                    fp = inner.get("frozen_scene_path")
                    if fp and (Path(fp) / "metadata/frames.json").is_file():
                        clean_dir = _make_clean_scene_view(Path(fp), orig_scene_dir, deleted_json_path, tag="ego_view")
                        work_frames = clean_dir / "metadata/frames.json"
                        work_scene_ref = dict(
                            work_scene_ref,
                            sample_root=str(clean_dir),
                            frames_path=str(work_frames),
                            cameras_path=str(clean_dir / "metadata/cameras.json"),
                            manifest_path=str(clean_dir / "manifest.json"),
                        )
                    ego_ref_stale = True
                    if attack_target_track:
                        attack_verified = False
                    tool_out = {
                        "status": "ok",
                        "inner_status": inner.get("status"),
                        "new_ego_v0_mps": _ego_speed_t0(work_frames),
                        "attack_vehicle_preserved": bool(attack_target_track),
                        "attack_track_check": _check_attack_track_present(work_frames, attack_target_track) if attack_target_track else None,
                    }
                else:
                    tool_out = {
                        "status": "error",
                        "error": (res.get("error") or {}).get("message", str(res)),
                        "hint": "若因与前景/邻道背景车碰撞失败，可检查 remaining deletable=true 车辆并先 delete_vehicles 清障。",
                    }
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})

            elif fn_name == "add_attack_vehicle":
                # Pre-attack rule: if scene was modified (delete_vehicles / edit_ego) or ego_ref missing,
                # run a fast lightweight closed-loop sim FIRST to get the true up-to-date ego trajectory!
                pre_sim_info: dict[str, Any] | None = None
                if ego_ref_stale or not current_ego_ref:
                    exportable = _ensure_exportable_result()
                    if exportable is not None:
                        print("  [Tool05-Internal] running pre-attack lightweight sim to refresh ego trajectory...", flush=True)
                        pre_sim_info = _run_lightweight_sim(exportable)
                        if pre_sim_info.get("status") == "ok" and pre_sim_info.get("ego_sim_frames_path"):
                            current_ego_ref = pre_sim_info["ego_sim_frames_path"]
                            ego_ref_stale = False
                        trace.append({
                            "step": step,
                            "tool": "pre_attack_sim",
                            "args": {},
                            "result": {k: v for k, v in pre_sim_info.items() if k != "rollout_bev_image"},
                            "elapsed_s": pre_sim_info.get("elapsed_s", 0),
                        })

                if not current_ego_ref:
                    tool_out = {"status": "error", "error": "Missing ego_reference_frames_path and pre-attack sim failed."}
                else:
                    call_in = {
                        "scene_ref": work_scene_ref,
                        "edit_ego": False,
                        "add_attack_vehicle": True,
                        "ego_reference_frames_path": current_ego_ref,
                        "attack_maneuver": args["attack_maneuver"],
                        "attack_instruction": args["attack_instruction"],
                        "timeout": timeout,
                    }
                    if reference_bev_image:
                        call_in["reference_bev_image"] = reference_bev_image
                    if args.get("attack_zone"):
                        call_in["attack_zone"] = args["attack_zone"]
                    if args.get("attack_vehicle_class"):
                        call_in["attack_vehicle_class"] = args["attack_vehicle_class"]
                    res = run_atomic_t05(call_in)
                    if res.get("status") == "success" and (res.get("result") or {}).get("status") == "completed":
                        inner = res["result"]
                        attack_target_track = inner.get("target_track") or "synthetic_vehicle_001"
                        sim_in = inner.get("simulation_input") or {}
                        if sim_in.get("asset_folder_path"):
                            merged_asset_folder_path = sim_in["asset_folder_path"]
                        _sync_result_metadata(inner, deleted_json_path, merged_asset_folder_path, attack_target_track)
                        last_atomic_result = inner
                        attack_verified = False
                        fp = inner.get("frozen_scene_path")
                        if fp and (Path(fp) / "metadata/frames.json").is_file():
                            clean_dir = _make_clean_scene_view(Path(fp), orig_scene_dir, deleted_json_path, tag="atk_view")
                            work_frames = clean_dir / "metadata/frames.json"
                            work_scene_ref = dict(
                                work_scene_ref,
                                sample_root=str(clean_dir),
                                frames_path=str(work_frames),
                                cameras_path=str(clean_dir / "metadata/cameras.json"),
                                manifest_path=str(clean_dir / "manifest.json"),
                            )
                        tool_out = {
                            "status": "ok",
                            "inner_status": "completed",
                            "target_track": attack_target_track,
                            "used_fresh_ego_sim": pre_sim_info is not None,
                            "next_hint": "请调用 verify_attack 验证当前攻击车在闭环中的真实事故效果。",
                        }
                    else:
                        inner = res.get("result") or {}
                        err_msg = str(inner.get("reason") or (res.get("error") or {}).get("message") or res)
                        tool_out = {
                            "status": "unable_to_complete",
                            "stop_reason": inner.get("stop_reason"),
                            "reason": err_msg,
                        }
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})

            elif fn_name == "verify_attack":
                exportable = _ensure_exportable_result()
                if exportable is None:
                    tool_out = {"status": "error", "error": "尚无已编辑的场景可验证，请先执行编辑操作。"}
                else:
                    v_out = _run_lightweight_sim(exportable)
                    v_out["attack_track_check"] = _check_attack_track_present(work_frames, attack_target_track) if attack_target_track else None
                    last_verify_result = v_out
                    attack_verified = True
                    if v_out.get("ego_sim_frames_path"):
                        current_ego_ref = v_out["ego_sim_frames_path"]
                        ego_ref_stale = False
                    tool_out = v_out
                _el = round(time.monotonic() - t0, 2)
                trace.append({"step": step, "tool": fn_name, "args": args, "result": tool_out, "elapsed_s": _el})
                record_tool_exchange({"id": tc_id, "function": {"name": fn_name, "arguments": args}}, tool_out, f"internal_t05/{step}/{tc_id}", elapsed_seconds=_el)
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": json.dumps(tool_out, ensure_ascii=False)})

        if finished:
            break

    final_res = _ensure_exportable_result()
    return {
        "status": "completed" if final_res else "unable_to_complete",
        "deleted_tracks": deleted_tracks_accum,
        "target_track": attack_target_track,
        "last_verify": last_verify_result,
        "result": final_res,
        "trace": trace,
    }

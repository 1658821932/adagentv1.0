"""Deterministic, tool-specific decision views; full artifacts stay on disk."""
from copy import deepcopy
from pathlib import Path
import json

# Fields needed for orchestration, completion, recovery and the next tool.
FIELDS = {
    "failure_analyzer": ("token","result_path","report_path","violation_step","simulation","map_location","evidence_dir","bev_image","camera_grid_image","failure","kinematics",
                         "environment","verification"),
    "scene_instance_generator": ("minimal_script","failure_context","kinematics","source_bev_image","candidates"),
    "video_retriever": ("video_path","source_file","source_segment","match_score","mode","candidate_id"),
    "edit_planner": ("scene_id","scene_token","candidate_id","minimal_script","failure_context",
                     "source_bev_image","retrieved_bev_image","static_summary","attack_input"),
    "attack_vehicle_editor": ("status","stage","mode","run_dir","scene_id","scene_token","operation","plan_choice","shared_history","target_track","selected_candidate_id","frozen_scene_path","frames_path","trajectory_path","provenance_path","submission_path","simulation_input","native_export","rendered_videos","searched_ego_route","planned_zones_bev_image"),
    "policy_runner": ("result_dir","policy_result","collision_report","evaluation_scope","pdm_subscores","policy_behavior_summary","ego_sim_frames_path","rollout_bev_image","rollout_dir","reward_dir","candidate_rewards_present","rlft_training_data","rlft_data_report","rlft_annotations","vocab_solvability","pdm_challenge","startup_timing_report"),
    "failure_case_filter": ("is_failure_case","pdm_scores_file","scene_count","failure_cases","scene_results","rollout_bev_image","keyframe_grid_image"),
    "policy_trainer": ("checkpoint","training_mode","log_path","training_audit","data_preparation","work_dir","epochs","final_loss","training_config","export_dir"),
}
ANALYSIS_FIELDS = ("name","group_id","id","failure_type","failure_reason","base_scene",
                   "interaction","wrong_behavior","expected_behavior","key_scene_factors",
                   "official_metrics","uncertainty","risk_factors","supporting_case_ids","uncovered_case_ids")
SCENE_FIELDS = ("scene_id","scene_token","dataset","sample_root","matched_camera","frame_count","fps","images_complete")
BUSINESS_FIELDS = ("reason","stop_reason","failed_requirements","failed_requirements_scope",
                   "evidence_paths","scope","global_infeasibility_proven")

def pick(value, fields):
    return {k:deepcopy(value[k]) for k in fields if k in value}

def bounded_rows(rows, limit=8):
    if not isinstance(rows,list):
        return deepcopy(rows)
    return deepcopy(rows[:limit])

def check_view(value):
    if not isinstance(value,dict):
        return deepcopy(value)
    return pick(value, ("reference_screen","checks","report_path","physical_avoidance"))

def brief_metrics(value):
    if not isinstance(value,dict):
        return deepcopy(value)
    # Scalar counts and flags preserve actual measurements; tensors/log histories do not.
    return {k:deepcopy(v) for k,v in value.items() if v is None or isinstance(v,(str,int,float,bool))}

def summarize(tool, payload):
    result = pick(payload,FIELDS[tool])
    result.update(pick(payload,("mode","mock","status")))
    if tool=="failure_analyzer":
        analysis=payload.get("failure_analysis")
        if isinstance(analysis,dict):
            result["failure_analysis"]=pick(analysis,ANALYSIS_FIELDS)
    elif tool=="video_retriever":
        scene=payload.get("scene_ref")
        if isinstance(scene,dict):
            result["scene_ref"]=pick(scene,SCENE_FIELDS)
            cameras=scene.get("cameras")
            if isinstance(cameras,dict):
                result["available_cameras"]=list(cameras)
        else:
            result["scene_ref"]=deepcopy(scene)
        if isinstance(payload.get("scene_memory"), dict):
            result["scene_memory"] = deepcopy(payload["scene_memory"])
        top_cands = payload.get("top_candidates")
        if isinstance(top_cands, list) and top_cands:
            compact_cands = []
            for cand in top_cands[:4]:
                if not isinstance(cand, dict):
                    continue
                item = pick(cand, ("rank", "scene_token", "relevance_score", "match_score", "scene_memory"))
                cref = cand.get("scene_ref")
                if isinstance(cref, dict):
                    item["scene_ref"] = pick(cref, SCENE_FIELDS)
                compact_cands.append(item)
            if compact_cands:
                result["top_candidates"] = compact_cands
    elif tool=="edit_planner":
        evidence=payload.get("evidence")
        if isinstance(evidence,dict):
            result["evidence"]=pick(evidence,("source_bev_image","retrieved_bev_image","static_summary"))
    elif tool == "attack_vehicle_editor":
        if "checks" in payload:
            result["checks"]=check_view(payload["checks"])
        result.update(pick(payload,BUSINESS_FIELDS))
        if "attempts" in payload:
            result["attempt_count"]=len(payload["attempts"])
        # Keep measured recovery feedback, without archived internal requests.
        detail=payload.get("detail")
        if isinstance(detail,dict):
            result["recovery_feedback"]=pick(detail,("status","reason","stop_reason","search_stage","revision_feedback",
                "guidance","failed_requirements","measurements","reuse_completed_from",
                "rejected_initial_placements",
                "termination_evidence","request_count","attempt_count","remaining_budget",
                "api_budget","constructor_budget","resumable_candidate_ids","ready_to_submit_candidate_ids","retry_allowed",
                "recovery_action","recovery_hint","finalization_grace_used","request_timeout_recovery",
                "editing_timeout_recovery_used"))
    elif tool=="policy_runner":
        reports=payload.get("reports")
        if isinstance(reports,list):
            result["report_count"]=len(reports)
            # Only explicit scalar summaries; no candidate rewards or rollout arrays.
            result["report_summaries"]=[]
            for row in reports[:3]:
                item=brief_metrics(row)
                if isinstance(row,dict):
                    for key in ("metrics","summary","scores"):
                        if isinstance(row.get(key),dict):
                            item[key]=brief_metrics(row[key])
                result["report_summaries"].append(item)
            if len(reports)>3:
                result["reports_omitted"]=len(reports)-3
    elif tool=="policy_trainer":
        audit=payload.get("training_audit")
        if isinstance(audit,dict):
            result["training_audit"]=pick(audit,("finite_losses","changed_parameter_count"))
            if isinstance(audit.get("losses"),dict):
                result["training_audit"]["losses"]=brief_metrics(audit["losses"])
        prep=payload.get("data_preparation")
        if isinstance(prep,dict):
            result["data_preparation"]=brief_metrics(prep)
    if tool=="failure_case_filter":
        for field in ("failure_cases","scene_results"):
            if isinstance(payload.get(field),list):
                rows=payload[field]
                result[field]=bounded_rows(rows)
                result[field+"_count"]=len(rows)
                if len(rows)>8:
                    result[field+"_omitted"]=len(rows)-8
    return result

def compact_state(source):
    state=deepcopy(source)
    references=[]
    decisions=[]
    for entry in state["history"]:
        decision=entry.get("decision")
        if isinstance(decision,dict):
            decisions.append(entry)
            args=decision.get("arguments",{})
            if isinstance(args,dict):
                replace_references(decision.get("tool_name"),args,references)
        tool=entry.get("tool")
        envelope=entry.get("result")
        if not tool or not isinstance(envelope,dict):
            continue
        payload=envelope.get("result")
        reference=entry.get("result_ref")
        # Never discard data without a full saved result to hand downstream.
        if reference and isinstance(payload,dict) and envelope.get("status")=="success" and tool in FIELDS:
            original=deepcopy(payload)
            entry["result"]={**pick(envelope,("status","tool","job")), "result":summarize(tool,payload)}
            if isinstance(envelope.get("meta"),dict):
                entry["result"]["meta"]=pick(envelope["meta"],(
                    "mode","model","elapsed_seconds","attempts",
                    "scene_rev","verified_rev","edit_completed","sim_executed","verify_valid","target_hit","budget_exhausted","candidate_ready_for_t06","deleted_tracks","target_track","autonomous_finished","autonomous_timed_out","last_verify_stale"
                ))
                lv = envelope["meta"].get("last_verify")
                if isinstance(lv, dict):
                    entry["result"]["meta"]["last_verify"] = pick(lv, (
                        "status","pdm_score","no_at_fault_collisions","drivable_area_compliance",
                        "ego_progress","time_to_collision_within_bound","first_violation_step",
                        "pdm_threshold","scene_rev","sim_executed","verify_valid","early_violation","mode_match","triggered_failure","gate_reasons","error"
                    ))
            entry["context_view"]="summary"
            entry["result"]["result_ref"]=reference
            hint=HANDOFF_HINTS.get(tool)
            if hint:
                entry["result"]["handoff_hint"]=hint
            if tool=="edit_planner" and isinstance(entry["result"]["result"].get("attack_input"),dict):
                replace_references("attack_vehicle_editor",entry["result"]["result"]["attack_input"],references)
            references.append((tool,original,reference))
        elif reference and envelope.get("status")=="error":
            error=envelope.get("error",{})
            if isinstance(error,dict):
                entry["result"]=pick(envelope,("status","tool","job"))
                entry["result"]["error"]=pick(error,("type","message","validation_errors","log_path","run_dir","stage","retryable",
                                                    "failure_stage","backend_error_type","archive_validated","scene_validated",
                                                    "error_details","recovery_hint"))
                message=entry["result"]["error"].get("message")
                if isinstance(message,str) and len(message)>8000:
                    entry["result"]["error"]["message"]=message[:4000]+" [middle omitted; see result_ref] "+message[-4000:]
                    entry["result"]["error"]["message_omitted_characters"]=len(message)-8000
                # Unstructured diagnostics remain available in the original result_ref.
        # Successful historical calls don't need a second copy of their inputs.
        # Retain failed-call inputs verbatim for corrective retries.
        if envelope.get("status")=="success" and reference:
            previous=next((d for d in reversed(decisions) if d["decision"].get("tool_name")==tool and not d.get("arguments_ref")),None)
            input_path=Path(reference).parent/"input.json"
            if previous is not None and input_path.is_file():
                original_args=previous["decision"].get("arguments",{})
                kept,omitted={},[]
                for key,value in original_args.items():
                    if key=="failure_analysis" and isinstance(value,dict):
                        kept[key]=pick(value,ANALYSIS_FIELDS)
                    elif value is None or isinstance(value,(str,int,float,bool)) or len(json.dumps(value,ensure_ascii=False))<=2048:
                        kept[key]=deepcopy(value)
                    else:
                        omitted.append(key)
                previous["decision"]["arguments"]=kept
                if kept!=original_args:
                    previous["arguments_ref"]=str(input_path)
                if omitted:
                    previous["argument_fields_omitted"]=omitted
    return state

HANDOFF_HINTS = {
    "video_retriever": "Handoff: pass result_ref verbatim as edit_planner.retrieval_result (and optionally scene_token='<tok>' from top_candidates to pick rank 2-4 using scene_memory); never retype scene_ref JSON.",
    "attack_vehicle_editor": "Handoff: only call policy_runner (pass result_ref as attack_result) when meta.verify_valid is false/missing (unverified or stale) or meta.target_hit is true (meta.last_verify satisfies the active violation gate: PDM < pdm_threshold, integer first_violation_step >= 6, mode_match=true). If meta.verify_valid is true and meta.target_hit is false, SKIP policy_runner and directly revise attack_vehicle_editor or switch base scene.",
}

def replace_references(tool,args,references):
    field,expected = {
        "edit_planner":("retrieval_result","video_retriever"),
        "attack_vehicle_editor":("scene_ref","video_retriever"),
    }.get(tool,(None,None))
    if field not in args or not isinstance(args.get(field),dict):
        return
    value=args[field]
    if value.get("status")=="success" and value.get("tool")==expected:
        value=value.get("result")
    for name,payload,reference in reversed(references):
        if name!=expected:
            continue
        matches=value==payload
        if expected=="video_retriever":
            matches=matches or value==payload.get("scene_ref") or value=={"scene_ref":payload.get("scene_ref")}
        if matches:
            args[field]=reference
            return


# ============================================================================
# Conversational Context Layer (piagent-style projection + token compaction)
# ============================================================================

import base64
import mimetypes
import os

COMPACTION_SUMMARY_PREFIX = (
    "The conversation history before this point was compacted into the following summary:\n\n<summary>\n"
)
COMPACTION_SUMMARY_SUFFIX = "\n</summary>"

DEFAULT_CONTEXT_WINDOW = int(os.getenv("ADAGENT_CONTEXT_WINDOW", "128000"))
DEFAULT_RESERVE_TOKENS = int(os.getenv("ADAGENT_COMPACT_RESERVE", "16384"))
DEFAULT_KEEP_RECENT_TOKENS = int(os.getenv("ADAGENT_COMPACT_KEEP_RECENT", "24000"))


def extract_step_images(tool: str, result: dict) -> list[tuple[str, str]]:
    """Return [(label, existing_file_path)] for visual tools (T01/T04/T06/T07)."""
    if not isinstance(result, dict) or result.get("status") != "success":
        return []
    payload = result.get("result") if isinstance(result.get("result"), dict) else {}
    specs: list[tuple[str, str | None]] = []
    if tool == "failure_analyzer":
        specs = [
            ("source_failure_bev", payload.get("bev_image")),
            ("source_camera_grid", payload.get("camera_grid_image")),
        ]
    elif tool == "edit_planner":
        ev = payload.get("evidence") if isinstance(payload.get("evidence"), dict) else {}
        specs = [
            ("source_failure_bev", ev.get("source_bev_image")),
            ("retrieved_base_bev", payload.get("retrieved_bev_image") or ev.get("retrieved_bev_image")),
        ]
    elif tool == "policy_runner":
        specs = [("rollout_bev", payload.get("rollout_bev_image"))]
    elif tool == "failure_case_filter":
        specs = [
            ("rollout_bev", payload.get("rollout_bev_image")),
            ("edited_keyframes", payload.get("keyframe_grid_image")),
        ]
    images: list[tuple[str, str]] = []
    for label, raw in specs:
        if not raw:
            continue
        path = Path(str(raw))
        if path.is_file():
            images.append((label, str(path)))
    return images


def _encode_image_part(path: Path) -> dict:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def format_tool_result(tool: str, result: dict, result_ref: str | None = None) -> str:
    """Format a tool result cleanly for append-only role=tool messages, always keeping result_ref."""
    if not isinstance(result, dict):
        return json.dumps({"result": result, **({"result_ref": str(result_ref)} if result_ref else {})}, ensure_ascii=False)
    status = result.get("status")
    if status != "success":
        out = dict(result)
        if result_ref:
            out["result_ref"] = str(result_ref)
        return json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    inner = result.get("result")
    summarized = summarize(tool, inner) if isinstance(inner, dict) else inner
    out: dict = {"status": "success", "tool": tool, "result": summarized}
    if tool == "attack_vehicle_editor" and isinstance(result.get("meta"), dict):
        meta_out = pick(result["meta"], (
            "mode", "scene_rev", "verified_rev", "edit_completed", "sim_executed", "verify_valid", "target_hit", "budget_exhausted", "candidate_ready_for_t06", "deleted_tracks", "target_track", "autonomous_finished", "autonomous_timed_out", "last_verify_stale"
        ))
        lv = result["meta"].get("last_verify")
        if isinstance(lv, dict):
            meta_out["last_verify"] = pick(lv, (
                "status", "pdm_score", "no_at_fault_collisions", "drivable_area_compliance",
                "ego_progress", "time_to_collision_within_bound", "first_violation_step",
                "pdm_threshold", "scene_rev", "sim_executed", "verify_valid", "early_violation", "mode_match", "triggered_failure", "gate_reasons", "error"
            ))
        if meta_out:
            out["meta"] = meta_out
    if result_ref:
        out["result_ref"] = str(result_ref)
    hint = HANDOFF_HINTS.get(tool)
    if hint:
        out["handoff_hint"] = hint
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def _estimate_entry_tokens(entry: dict) -> int:
    """Conservative chars/4 token heuristic (matching piagent compaction)."""
    chars = len(json.dumps(entry, ensure_ascii=False))
    img_bonus = 1200 * len(entry.get("images") or [])
    return max(1, chars // 4) + img_bonus


def estimate_context_tokens(session) -> int:
    """Estimate current active context tokens using last assistant usage + trailing heuristic."""
    comp_summary, active = session.active_slice()
    last_tokens, last_idx = session.last_usage_info()
    if last_tokens is not None and last_idx is not None:
        trailing = sum(_estimate_entry_tokens(e) for e in active[last_idx + 1 :])
        return last_tokens + trailing
    total = (len(comp_summary) // 4) if comp_summary else 0
    return total + sum(_estimate_entry_tokens(e) for e in active)


def project_to_llm_messages(system_prompt: str, session) -> list[dict]:
    """Project SessionManager active slice into API-ready multi-turn messages with clean image lifecycle.

    Image policy:
      - Always pin `source_failure_bev` alongside the latest visual step's images for side-by-side comparison.
      - Older steps' images are NOT re-encoded as base64 (dehydrated to text paths only).
      - Images are attached in a lightweight trailing `user` visual-observation message for broad OpenAI/MiniMax compatibility.
    """
    comp_summary, active = session.active_slice()
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    if comp_summary:
        messages.append({
            "role": "user",
            "content": COMPACTION_SUMMARY_PREFIX + comp_summary + COMPACTION_SUMMARY_SUFFIX,
        })

    # Find the latest tool_result index that carries visual evidence
    latest_img_idx = None
    for i in range(len(active) - 1, -1, -1):
        if active[i].get("type") == "tool_result" and active[i].get("images"):
            latest_img_idx = i
            break

    for idx, entry in enumerate(active):
        etype = entry.get("type")
        if etype == "user":
            messages.append({"role": "user", "content": entry.get("content", "")})
        elif etype == "assistant":
            msg = dict(entry.get("message") or {"role": "assistant", "content": ""})
            messages.append(msg)
        elif etype == "tool_result":
            messages.append({
                "role": "tool",
                "tool_call_id": entry["tool_call_id"],
                "content": entry.get("content", "{}"),
            })
            if idx == latest_img_idx:
                parts: list[dict] = []
                step_imgs = [(lbl, Path(pth)) for lbl, pth in (entry.get("images") or []) if Path(pth).is_file()]
                seen_labels = {lbl for lbl, _ in step_imgs}
                # Pin source_failure_bev whenever available and not already in step_imgs
                if session.source_failure_bev and "source_failure_bev" not in seen_labels:
                    src_p = Path(session.source_failure_bev)
                    if src_p.is_file():
                        parts.append({"type": "text", "text": "[Visual Evidence: source_failure_bev (pinned reference)]"})
                        parts.append(_encode_image_part(src_p))
                for lbl, img_p in step_imgs:
                    parts.append({"type": "text", "text": f"[Visual Evidence: {lbl}]"})
                    parts.append(_encode_image_part(img_p))
                if parts:
                    messages.append({"role": "user", "content": parts})

    return messages


def compact_if_needed(
    session,
    llm_client,
    *,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    reserve_tokens: int = DEFAULT_RESERVE_TOKENS,
    keep_recent_tokens: int = DEFAULT_KEEP_RECENT_TOKENS,
) -> bool:
    """Compact older turns into a structured summary when estimated tokens exceed budget."""
    tokens_before = estimate_context_tokens(session)
    if tokens_before <= max(16000, context_window - reserve_tokens):
        return False

    comp_summary, active = session.active_slice()
    if len(active) < 6:
        return False

    # Walk backward to keep ~keep_recent_tokens, cutting only at a safe assistant or user boundary
    kept_tokens = 0
    cut_idx = None
    for i in range(len(active) - 1, 0, -1):
        kept_tokens += _estimate_entry_tokens(active[i])
        if kept_tokens >= keep_recent_tokens and active[i].get("type") in ("assistant", "user"):
            cut_idx = i
            break
    if cut_idx is None or cut_idx < 2:
        return False

    to_compact = active[:cut_idx]
    first_kept_id = active[cut_idx]["id"]

    # Build concise transcript for summarization (no base64)
    lines = []
    if comp_summary:
        lines.append(f"[Previous summary]\n{comp_summary}")
    for e in to_compact:
        t = e.get("type")
        if t == "user":
            lines.append(f"USER: {e.get('content', '')[:1200]}")
        elif t == "assistant":
            m = e.get("message") or {}
            calls = m.get("tool_calls") or []
            call_desc = ", ".join(
                f"{c.get('function', {}).get('name')}({str(c.get('function', {}).get('arguments', ''))[:300]})"
                for c in calls
            )
            lines.append(f"ASSISTANT: {str(m.get('content') or '')[:300]} | calls=[{call_desc}]")
        elif t == "tool_result":
            lines.append(
                f"TOOL({e.get('tool_name')}, err={e.get('is_error')}, ref={e.get('result_ref')}): "
                f"{str(e.get('content', ''))[:1000]}"
            )

    summary_prompt = [
        {
            "role": "system",
            "content": (
                "Summarize the earlier agent trajectory concisely for continuation. "
                "MUST preserve: (1) original task and failure diagnosis (minimal_script, failure_driver), "
                "(2) all exact file paths / result_ref values needed for downstream tools, "
                "(3) excluded/unsuitable base scene tokens and why, "
                "(4) key visual observations and closed-loop metrics from earlier attempts."
            ),
        },
        {"role": "user", "content": "\n".join(lines)},
    ]
    try:
        summary_text = llm_client.chat(summary_prompt).strip()
    except Exception:
        return False
    if not summary_text:
        return False

    session.append_compaction(
        summary=summary_text,
        first_kept_entry_id=first_kept_id,
        tokens_before=tokens_before,
    )
    return True

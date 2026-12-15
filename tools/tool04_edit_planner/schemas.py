"""Tool 04 contracts: Dual-BEV imitation planning and validated Tool 05 handoff."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
from pydantic import Field, model_validator

from common.artifacts import load_tool_result
from common.models import OutputModel
from common.scene_refs import SceneReference
from mcp_servers.scene_editing.adapter.schemas import AttackInput, VehicleAsset
from tools.llm_runtime import NonEmptyStr, ToolModel
from tools.tool02_scene_instance_generator.schemas import FailureContext, Output as ScenarioOutput

SCENARIO_TOOL = "scene_instance_generator"
RETRIEVAL_TOOL = "video_retriever"
CheckResult = Literal["pass", "fail", "unknown"]


class RetrievalAlternative(OutputModel):
    rank: int = Field(ge=2, le=5, description="Distinct rerank fallback position.")
    scene_ref: SceneReference
    video_path: NonEmptyStr | None = None
    source_file: NonEmptyStr | None = None
    source_segment: dict[str, float] | None = None
    match_score: float | None = None
    catalog_summary: dict[str, Any] | None = None


class RetrievalContext(OutputModel):
    scene_ref: SceneReference
    candidate_id: NonEmptyStr | None = Field(default=None, description="Optional tool02 candidate id.")
    video_path: NonEmptyStr | None = None
    source_file: NonEmptyStr | None = None
    source_segment: dict[str, float] | None = None
    mode: str | None = None
    match_score: float | None = None
    catalog_summary: dict[str, Any] | None = None
    retrieval_meta: dict[str, Any] | None = None
    alternatives: list[RetrievalAlternative] = Field(default_factory=list, max_length=4)


def _unwrap(value, tool):
    if isinstance(value, str):
        return load_tool_result(value, tool)
    if isinstance(value, dict) and ("tool" in value or ("status" in value and "result" in value)):
        if value.get("tool") != tool or value.get("status") != "success":
            raise ValueError("Expected a successful " + tool + " envelope")
        return value.get("result")
    return value


def normalize_retrieval(value):
    if isinstance(value, str):
        return load_tool_result(value, RETRIEVAL_TOOL)
    if isinstance(value, dict) and ("tool" in value or ("status" in value and "result" in value)):
        if value.get("tool") != RETRIEVAL_TOOL or value.get("status") != "success":
            raise ValueError("Expected a successful " + RETRIEVAL_TOOL + " envelope")
        return value.get("result")
    if isinstance(value, dict):
        scenes = [value.get("scene_ref")]
        scenes.extend(item.get("scene_ref") for item in value.get("alternatives") or [] if isinstance(item, dict))
        for scene in scenes:
            if not isinstance(scene, dict):
                continue
            missing = [k for k in ("frames_path", "cameras_path", "scenario_pkl")
                       if isinstance(scene.get(k), str) and not Path(scene[k]).exists()]
            if missing:
                raise ValueError(
                    "retrieval_result scene_ref paths do not exist on disk: "
                    + ", ".join(f"{k}={scene[k]}" for k in missing)
                )
    return value


def _synthesize_scenario_from_failure(
    fa: dict[str, Any],
    *,
    candidate_id: str,
    operation: str | None = None,
    target_scene: str | None = None,
    attack_edit_strategy: str | None = None,
    ego_input_edit_strategy: str | None = None,
) -> dict[str, Any]:
    failure = fa.get("failure") or {}
    kinematics = fa.get("kinematics") or {}
    if not isinstance(failure, dict) or not isinstance(kinematics, dict):
        raise ValueError("failure_analysis requires failure and kinematics objects")
    driver = failure.get("failure_driver")
    outcome = failure.get("outcome")
    map_ctx = failure.get("map_context")
    single = driver in ("departure_ego_only", "collision_non_vehicle")
    op = operation or ("ego_only" if single else "add_vehicle")
    other = kinematics.get("other") if isinstance(kinematics.get("other"), dict) else {}
    other_size = list(other.get("size_m") or [4.432, 2.033, 1.637])
    tcls = failure.get("target_class") if failure.get("target_class") in ("car", "bus", "truck") else "car"
    asset_req = None if (single or op not in ("add_vehicle", "auto_multi")) else {
        "vehicle_class": tcls,
        "size_m": [float(x) for x in other_size],
    }
    attack_strat = None if single else (
        attack_edit_strategy
        or (failure.get("other_behavior") or "").strip()
        or "复刻原场景唯一目标车的危险交互"
    )
    resolved_target = target_scene or (failure.get("summary") or "").strip() or f"{map_ctx} {driver}"
    other_cids = [c for c in ("direct_alt_2", "direct_alt_3") if c != candidate_id]
    while len(other_cids) < 2:
        other_cids.append(f"direct_alt_{len(other_cids) + 4}")
    candidates = [
        {
            "candidate_id": candidate_id,
            "base_video_requirement": f"{map_ctx}场景底视频",
            "retrieval_query": f"白天{map_ctx}道路清晰视野",
            "asset_requirement": asset_req,
            "attack_edit_strategy": attack_strat,
            "ego_input_edit_strategy": ego_input_edit_strategy,
        },
        {
            "candidate_id": other_cids[0],
            "base_video_requirement": f"{map_ctx}备选道路底视频 2",
            "retrieval_query": f"白天{map_ctx}开阔道路 2",
            "asset_requirement": asset_req,
            "attack_edit_strategy": None if single else f"{attack_strat}（方案2）",
            "ego_input_edit_strategy": ego_input_edit_strategy,
        },
        {
            "candidate_id": other_cids[1],
            "base_video_requirement": f"{map_ctx}备选道路底视频 3",
            "retrieval_query": f"白天{map_ctx}开阔道路 3",
            "asset_requirement": None,
            "attack_edit_strategy": None if single else f"{attack_strat}（方案3）",
            "ego_input_edit_strategy": ego_input_edit_strategy,
        },
    ]
    return {
        "target_scene": resolved_target,
        "failure_context": {
            "outcome": outcome,
            "failure_driver": driver,
            "map_context": map_ctx,
        },
        "kinematics": dict(kinematics),
        "source_bev_image": fa.get("bev_image"),
        "candidates": candidates,
    }


def _synthesize_corner_case_scenario(
    *,
    candidate_id: str,
    target_scene: str | None = None,
    attack_edit_strategy: str | None = None,
    ego_input_edit_strategy: str | None = None,
) -> dict[str, Any]:
    resolved_target = target_scene or "基于底场景真实路网与视频画面，自主发掘1-3个高危单车对抗极端场景"
    strategy = attack_edit_strategy or "结合真实视觉隐患、遮挡关系与车道拓扑构造高危且可逃逸的对抗交互"
    return {
        "target_scene": resolved_target,
        "failure_context": {
            "outcome": "collision",
            "failure_driver": "collision_with_vehicle",
            "map_context": "cross_intersection",
        },
        "kinematics": {},
        "source_bev_image": None,
        "candidates": [
            {
                "candidate_id": candidate_id,
                "base_video_requirement": "真实城市道路底场景",
                "retrieval_query": "真实城市道路底场景",
                "asset_requirement": {"vehicle_class": "car", "size_m": [4.432, 2.033, 1.637]},
                "attack_edit_strategy": strategy,
                "ego_input_edit_strategy": ego_input_edit_strategy,
            },
            {
                "candidate_id": "corner_alt_2",
                "base_video_requirement": "备选底场景 2",
                "retrieval_query": "备选底场景 2",
                "asset_requirement": {"vehicle_class": "car", "size_m": [4.432, 2.033, 1.637]},
                "attack_edit_strategy": f"{strategy}（方案2）",
                "ego_input_edit_strategy": ego_input_edit_strategy,
            },
            {
                "candidate_id": "corner_alt_3",
                "base_video_requirement": "备选底场景 3",
                "retrieval_query": "备选底场景 3",
                "asset_requirement": None,
                "attack_edit_strategy": f"{strategy}（方案3）",
                "ego_input_edit_strategy": ego_input_edit_strategy,
            },
        ],
    }


class Input(ToolModel):
    mode: Literal["imitate", "corner_case"] = Field(
        default="imitate",
        description="imitate: replicate Tool 01 failure on retrieved scene; corner_case: autonomously invent 1..3 high-risk adversarial branches from base scene BEV + CAM_F0 without Tool 01 failure.",
    )
    scenario_result: ScenarioOutput | None = Field(
        default=None,
        description="Optional legacy Tool02 envelope, result object or result_ref; omit when passing failure_analysis or using mode='corner_case'.",
    )
    candidate_id: NonEmptyStr | None = Field(
        default=None,
        description="Candidate id when using scenario_result; defaults to 'direct_1' / 'corner_case_1'.",
    )
    retrieval_result: RetrievalContext = Field(
        description="Tool03 successful envelope, result object or result_ref.",
    )
    failure_analysis: dict[str, Any] | NonEmptyStr | None = Field(
        default=None,
        description="Tool01 failure_analyzer result, envelope or result_ref for direct zero-LLM handoff (skips Tool02).",
    )
    operation: Literal["auto_multi", "add_vehicle", "edit_existing", "ego_only"] | None = Field(
        default=None,
        description="Optional operation scope: 'auto_multi' mixes edit_existing + add_vehicle branches; explicit values constrain branches to that operation.",
    )
    max_branches: int = Field(
        default=3,
        ge=1,
        le=3,
        description="Maximum number of heterogeneous edit branches (1..3) to generate per base scene.",
    )
    enable_ego_up: bool | None = Field(
        default=None,
        description="Tool 04 v2 feature toggle: render Ego-Up heading-aligned BEV with role-colored lanes (defaults to True / ADAGENT_TOOL04_EGO_UP).",
    )
    enable_smart_anchors: bool | None = Field(
        default=None,
        description="Tool 04 v2 feature toggle: sample discrete physically verified anchors A1..An instead of raw VLM xy coordinate reading (defaults to True / ADAGENT_TOOL04_SMART_ANCHORS).",
    )
    enable_cam_f0: bool | None = Field(
        default=None,
        description="Tool 04 v2 feature toggle: attach 3-frame CAM_F0 video strip with 2D projected V1..Vn and A1..An (defaults to True / ADAGENT_TOOL04_CAM_F0).",
    )
    target_scene: NonEmptyStr | None = Field(
        default=None,
        description="Optional target scene summary override.",
    )
    attack_edit_strategy: NonEmptyStr | None = Field(
        default=None,
        description="Optional attack strategy override.",
    )
    ego_input_edit_strategy: NonEmptyStr | None = Field(
        default=None,
        description="Optional ego approach note override.",
    )
    evaluate_all_candidates: bool = Field(
        default=False,
        description="When true, evaluate primary + retrieval_result.alternatives in parallel and populate ready_plans.",
    )
    vehicle_catalog_class: Literal["car", "bus", "truck"] | None = Field(
        default=None, description="Set only when the user explicitly requires this added-vehicle class.")
    vehicle: VehicleAsset | None = Field(
        default=None,
        description="Optional explicit vehicle asset override; otherwise the editor selects native-size catalog assets.",
    )
    memory_hints: list[str] | None = Field(
        default=None,
        description="Optional soft historical memory hints for the edit planner.",
    )
    avoid_existing_tracks: list[str] | None = Field(
        default=None,
        description="Optional existing vehicle track IDs known to fail initial-state or geometry checks on this scene.",
    )

    @model_validator(mode="before")
    @classmethod
    def resolve_references(cls, value):
        if isinstance(value, dict):
            value = dict(value)
            if value.get("scenario_result") is not None:
                value["scenario_result"] = _unwrap(value["scenario_result"], SCENARIO_TOOL)
            if "retrieval_result" in value:
                value["retrieval_result"] = normalize_retrieval(value["retrieval_result"])
            if value.get("failure_analysis") is not None:
                fa = _unwrap(value["failure_analysis"], "failure_analyzer")
                value["failure_analysis"] = fa
                if value.get("scenario_result") is None:
                    ret_cid = (
                        value["retrieval_result"].get("candidate_id")
                        if isinstance(value.get("retrieval_result"), dict) else None
                    )
                    cid = value.get("candidate_id") or ret_cid or "direct_1"
                    value["candidate_id"] = cid
                    value["scenario_result"] = _synthesize_scenario_from_failure(
                        fa,
                        candidate_id=cid,
                        operation=value.get("operation"),
                        target_scene=value.get("target_scene"),
                        attack_edit_strategy=value.get("attack_edit_strategy"),
                        ego_input_edit_strategy=value.get("ego_input_edit_strategy"),
                    )
            elif value.get("mode") == "corner_case" and value.get("scenario_result") is None:
                ret_cid = (
                    value["retrieval_result"].get("candidate_id")
                    if isinstance(value.get("retrieval_result"), dict) else None
                )
                cid = value.get("candidate_id") or ret_cid or "corner_case_1"
                value["candidate_id"] = cid
                if not value.get("operation"):
                    value["operation"] = "auto_multi"
                value["scenario_result"] = _synthesize_corner_case_scenario(
                    candidate_id=cid,
                    target_scene=value.get("target_scene"),
                    attack_edit_strategy=value.get("attack_edit_strategy"),
                    ego_input_edit_strategy=value.get("ego_input_edit_strategy"),
                )
        return value

    @model_validator(mode="after")
    def candidate_must_match(self):
        if self.scenario_result is None or self.candidate_id is None:
            raise ValueError("Either (scenario_result and candidate_id) or failure_analysis is required")
        candidates = [item.candidate_id for item in self.scenario_result.candidates]
        if self.candidate_id not in candidates:
            raise ValueError(f"candidate_id {self.candidate_id!r} is not one of the scenario candidates")
        if self.retrieval_result.candidate_id is not None and self.retrieval_result.candidate_id != self.candidate_id:
            raise ValueError(
                f"retrieval_result.candidate_id {self.retrieval_result.candidate_id!r} != {self.candidate_id!r}"
            )
        ranks = [item.rank for item in self.retrieval_result.alternatives]
        if len(set(ranks)) != len(ranks) or ranks != sorted(ranks):
            raise ValueError("retrieval_result.alternatives must have unique ascending ranks")
        return self

    @property
    def candidate(self):
        return next(item for item in self.scenario_result.candidates if item.candidate_id == self.candidate_id)

    @property
    def scene_ref(self):
        return self.retrieval_result.scene_ref


class Checks(ToolModel):
    road: CheckResult
    lanes: CheckResult
    space: CheckResult


class AttackPlanAnchor(ToolModel):
    start_xy: list[float] = Field(min_length=2, max_length=2, description="E0-relative [x_east, y_north] start on Figure 2.")
    rationale: NonEmptyStr = Field(description="Why this start lane pairs with this conflict zone.")


ConflictRole = Literal["oncoming", "crossing", "adjacent_cut_in", "lead_vehicle", "stationary"]

class AdaptedPlan(ToolModel):
    conflict_role: ConflictRole | None = None
    attack_edit_strategy: NonEmptyStr | None = None
    attack_plans: list[AttackPlanAnchor] | None = Field(
        default=None,
        min_length=1,
        max_length=3,
        description="1..3 attack start plans (start_xy, rationale) read directly from Figure 2 E0-relative grid.",
    )
    ego_input_edit_strategy: NonEmptyStr | None = None


class SceneUnderstanding(ToolModel):
    visual_hazards: str | None = Field(default=None, description="Visual context from CAM_F0 (glare, barriers, occlusions, vehicle clarity).")
    road_summary: str | None = Field(default=None, description="Concise summary of road geometry, dividers, and traffic flow.")


class EditBranch(ToolModel):
    branch_id: NonEmptyStr = Field(description="Branch identifier such as B1, B2, B3.")
    priority: int = Field(ge=1, le=5, description="1 = highest priority branch.")
    operation: Literal["edit_existing", "add_vehicle", "ego_only"]
    conflict_role: ConflictRole | None = None
    target_vehicle_id: NonEmptyStr | None = None
    target_track: NonEmptyStr | None = None
    anchor_ids: list[NonEmptyStr] | None = None
    along_lane_shift_m: float | None = Field(default=None, ge=-15.0, le=15.0)
    maneuver: Literal["moving", "stationary"] | None = None
    target_window_s: list[float] | None = Field(default=None, min_length=2, max_length=2)
    attack_edit_strategy: NonEmptyStr | None = None
    ego_input_edit_strategy: NonEmptyStr | None = None
    background_edits: list[dict[str, Any]] | None = Field(default=None, description="Optional verified 3DGS-safe background vehicle edits (delay/remove moving ckpt rigid_object blockers).")
    rationale: NonEmptyStr
    attack_input: dict[str, Any] = Field(description="Validated Tool 05 AttackInput for this branch.")


class Output(ToolModel):
    mode: Literal["imitate", "corner_case"] = "imitate"
    suitability: Literal["ready", "unsuitable", "needs_information"]
    reasons: list[NonEmptyStr] = Field(min_length=1)
    checks: Checks
    target_window_s: list[float] | None = Field(default=None, min_length=2, max_length=2)
    adapted_plan: AdaptedPlan | None = None
    scene_understanding: SceneUnderstanding | None = None
    branches: list[EditBranch] | None = Field(
        default=None,
        min_length=1,
        max_length=3,
        description="1..3 prioritized, heterogeneous edit branches for parallel MCTS-style Tool 05 execution.",
    )
    retrieval_suggestion: NonEmptyStr | None = None
    scene_id: NonEmptyStr
    scene_token: NonEmptyStr
    candidate_id: NonEmptyStr
    target_scene: NonEmptyStr
    failure_context: FailureContext
    retrieved_bev_image: str | None = None
    cam_f0_strip_image: str | None = None
    attack_input: dict[str, Any] | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    ready_plans: list[dict[str, Any]] | None = Field(
        default=None,
        description="All ready plans across evaluated retrieval ranks (for 1->N parallel production).",
    )
    candidate_evaluations: list[dict[str, Any]] | None = Field(
        default=None,
        description="Compact per-rank evaluation status when evaluating multiple retrieval candidates.",
    )

    @model_validator(mode="after")
    def verdict_and_handoff_are_consistent(self):
        values = (self.checks.road, self.checks.lanes, self.checks.space)
        single_vehicle = self.failure_context.failure_driver in ("departure_ego_only", "collision_non_vehicle")
        if self.suitability == "ready":
            if any(v != "pass" for v in values):
                raise ValueError("ready requires road, lanes and space to all pass")
            if self.adapted_plan is None:
                raise ValueError("ready requires adapted_plan")
            if single_vehicle:
                if self.adapted_plan.attack_edit_strategy is not None:
                    raise ValueError("single-vehicle ready plan must have null attack_edit_strategy")
                if self.attack_input is not None:
                    handoff = AttackInput.model_validate(self.attack_input)
                    if handoff.operation != "ego_only":
                        raise ValueError("single-vehicle ready attack_input must use operation='ego_only'")
                    ref = handoff.scene_ref if isinstance(handoff.scene_ref, SceneReference) else SceneReference.model_validate(handoff.scene_ref)
                    if (ref.scene_id, ref.scene_token) != (self.scene_id, self.scene_token):
                        raise ValueError("attack_input.scene_ref differs from reviewed scene")
            else:
                if self.attack_input is None:
                    raise ValueError("ready vehicle-driven plan requires validated attack_input for tool05")
                handoff = AttackInput.model_validate(self.attack_input)
                ref = handoff.scene_ref if isinstance(handoff.scene_ref, SceneReference) else SceneReference.model_validate(handoff.scene_ref)
                if (ref.scene_id, ref.scene_token) != (self.scene_id, self.scene_token):
                    raise ValueError("attack_input.scene_ref differs from reviewed scene")
            if self.branches:
                for br in self.branches:
                    bh = AttackInput.model_validate(br.attack_input)
                    bref = bh.scene_ref if isinstance(bh.scene_ref, SceneReference) else SceneReference.model_validate(bh.scene_ref)
                    if (bref.scene_id, bref.scene_token) != (self.scene_id, self.scene_token):
                        raise ValueError(f"branch {br.branch_id} attack_input.scene_ref differs from reviewed scene")
        else:
            if self.adapted_plan is not None or self.attack_input is not None or self.target_window_s is not None or self.branches is not None:
                raise ValueError("non-ready results cannot carry adapted_plan, target_window_s, attack_input, or branches")
            if self.suitability == "unsuitable":
                if "fail" not in values or not self.retrieval_suggestion:
                    raise ValueError("unsuitable requires at least one fail check and retrieval_suggestion")
            if self.suitability == "needs_information" and "fail" in values:
                raise ValueError("confirmed fail check must be unsuitable, not needs_information")
        return self

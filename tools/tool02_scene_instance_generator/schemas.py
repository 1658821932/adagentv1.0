"""Tool 02 contracts: Main-Agent-authored minimal failure script & 3 retrieval candidates (0 sub-LLM)."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import Field, field_validator, model_validator

from common.artifacts import load_tool_result
from tools.llm_runtime import NonEmptyStr, ToolModel

MapContext = Literal["straight_road", "curve", "t_junction", "cross_intersection", "merge", "roundabout"]
Outcome = Literal["collision", "road_departure"]
FailureDriver = Literal["collision_with_vehicle", "collision_non_vehicle", "departure_by_other", "departure_ego_only"]
VehicleClass = Literal["car", "bus", "truck"]

SOURCE_FIELDS = ("token", "simulation", "map_location", "evidence_dir", "bev_image")


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


class FailureContext(ToolModel):
    outcome: Outcome
    failure_driver: FailureDriver
    map_context: MapContext


class AssetRequirementInput(ToolModel):
    vehicle_class: VehicleClass = Field(description="Required added-vehicle class: car / bus / truck.")


class AssetRequirement(ToolModel):
    vehicle_class: VehicleClass
    size_m: list[float] = Field(default_factory=lambda: [4.432, 2.033, 1.637], min_length=3, max_length=3)


class CandidateResponse(ToolModel):
    candidate_id: NonEmptyStr = Field(description="Stable short id: cand_1, cand_2, cand_3.")
    base_video_requirement: NonEmptyStr = Field(description="What the base video must contain once edits are subtracted, in one sentence.")
    retrieval_query: NonEmptyStr = Field(
        min_length=6, max_length=48,
        description="Compact local-index query (6-48 chars): weather/time when material, road form, ego direction, required clear space. Omit editing/conflict/other-vehicle-action terms.",
    )
    asset_requirement: Optional[AssetRequirementInput] = Field(
        default=None,
        description="Required added-vehicle asset class when adding a vehicle; null when editing an existing vehicle or single-vehicle scene.",
    )
    attack_edit_strategy: Optional[NonEmptyStr] = Field(
        default=None,
        description="How the unique target vehicle is added/edited, or null for single-vehicle failures.",
    )
    ego_input_edit_strategy: Optional[NonEmptyStr] = Field(
        default=None,
        description="How ego approach speed/timing is adjusted, or null when recorded input suffices.",
    )

    @field_validator("retrieval_query")
    @classmethod
    def retrieval_query_is_not_an_edit_description(cls, value: str) -> str:
        banned = (
            "速度", "时机", "同步", "同时", "交汇", "冲突", "碰撞", "危险",
            "编辑", "调整", "可改", "轨迹", "左偏", "右偏", "偏移",
            "保持车道", "他车", "其他车辆", "一辆车",
        )
        found = [term for term in banned if term in value]
        if found:
            raise ValueError("retrieval_query must omit downstream editing terms: " + ", ".join(found))
        return value

    @model_validator(mode="after")
    def asset_requires_attack(self):
        if self.asset_requirement is not None and self.attack_edit_strategy is None:
            raise ValueError("asset_requirement cannot be set when attack_edit_strategy is null")
        return self


class Candidate(CandidateResponse):
    asset_requirement: Optional[AssetRequirement] = None


class Input(ToolModel):
    failure_analysis: dict[str, Any] | NonEmptyStr = Field(
        description="Successful failure_analyzer result, envelope or absolute result_ref."
    )
    failure_driver: FailureDriver = Field(
        description="Visual verdict from Tool 01 BEV + camera grid: collision_with_vehicle / collision_non_vehicle / departure_by_other / departure_ego_only."
    )
    map_context: MapContext = Field(
        description="Visual road topology from Tool 01 BEV: straight_road / curve / t_junction / cross_intersection / merge / roundabout."
    )
    target_scene: NonEmptyStr = Field(
        description="One sentence minimal failure script (environment, minimal road layout, ego and unique target vehicle behavior)."
    )
    candidates: list[CandidateResponse] = Field(
        min_length=3, max_length=3,
        description="Exactly three distinct retrieval/editing variants, prioritizing add_vehicle first when a target vehicle is involved.",
    )

    @field_validator("failure_analysis", mode="before")
    @classmethod
    def normalize_analysis(cls, value):
        if isinstance(value, str):
            value = load_tool_result(value, "failure_analyzer")
        elif isinstance(value, dict) and ("tool" in value or ("status" in value and "result" in value)):
            if value.get("tool") not in (None, "failure_analyzer") or value.get("status") != "success":
                raise ValueError("failure_analysis envelope must be a successful failure_analyzer result")
            value = value.get("result")
        if not isinstance(value, dict):
            raise ValueError("failure_analysis must be a successful failure_analyzer result")
        violation_step = value.get("violation_step")
        if isinstance(violation_step, bool) or not isinstance(violation_step, int):
            raise ValueError("failure_analysis requires integer violation_step")
        failure = value.get("failure")
        if not isinstance(failure, dict) or failure.get("outcome") not in ("collision", "road_departure"):
            raise ValueError("failure_analysis requires failure.outcome (collision / road_departure)")
        kinematics = value.get("kinematics")
        if not isinstance(kinematics, dict) or not isinstance(kinematics.get("ego"), dict):
            raise ValueError("failure_analysis requires kinematics.ego")
        environment = value.get("environment")
        if not isinstance(environment, dict) or not isinstance(environment.get("time"), str) or not environment["time"].strip():
            raise ValueError("failure_analysis requires environment.time")
        source = {k: value[k] for k in SOURCE_FIELDS if isinstance(value.get(k), str) and value[k].strip()}
        if isinstance(value.get("source"), dict):
            for k in SOURCE_FIELDS:
                v = value["source"].get(k)
                if isinstance(v, str) and v.strip():
                    source.setdefault(k, v)
        out = {
            "violation_step": violation_step,
            "failure": dict(failure),
            "kinematics": dict(kinematics),
            "environment": dict(environment),
        }
        if source:
            out["source"] = source
        return out

    @model_validator(mode="after")
    def validate_candidates(self):
        if len({c.candidate_id for c in self.candidates}) != 3:
            raise ValueError("candidate_id must be unique across the 3 candidates")
        has_target = self.failure_driver in ("collision_with_vehicle", "departure_by_other")
        if not has_target:
            for c in self.candidates:
                if c.attack_edit_strategy is not None or c.asset_requirement is not None:
                    raise ValueError("single-vehicle/non-vehicle failure must have null attack_edit_strategy and null asset_requirement")
        else:
            if self.candidates[0].asset_requirement is None:
                raise ValueError("cand_1 must prioritize adding a vehicle (asset_requirement cannot be null)")
            for c in self.candidates:
                if c.attack_edit_strategy is None:
                    raise ValueError("vehicle-driven failure requires non-empty attack_edit_strategy on every candidate")
        combos = {
            (normalized(c.base_video_requirement), normalized(c.attack_edit_strategy or "null"),
             normalized(c.ego_input_edit_strategy or "null"), "add" if c.asset_requirement else "no_add")
            for c in self.candidates
        }
        if len(combos) != 3:
            raise ValueError("Provide three distinct base-video, asset-mode, and editing-strategy alternatives")
        return self


class Output(ToolModel):
    target_scene: NonEmptyStr
    failure_context: FailureContext
    kinematics: dict[str, Any]
    source_bev_image: str | None = Field(default=None)
    candidates: list[Candidate] = Field(min_length=3, max_length=3)

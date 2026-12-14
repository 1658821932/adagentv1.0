"""Tool 04 contracts: Pure-static base-scene BEV inspector & Tool 05 handoff packager (1 call, 0 LLM)."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import Field, field_validator, model_validator

from common.artifacts import load_tool_result
from mcp_servers.scene_editing.adapter.schemas import SceneReference
from tools.contracts import OutputModel
from tools.llm_runtime import NonEmptyStr, ToolModel
from tools.tool02_scene_instance_generator.schemas import (
    FailureContext,
    Output as ScenarioResult,
    VehicleClass,
)


class RetrievalContext(OutputModel):
    scene_ref: SceneReference
    match_score: float | None = Field(default=None, ge=0, le=1)
    candidate_id: NonEmptyStr | None = None
    top_candidates: list[dict[str, Any]] = Field(default_factory=list)


class Input(ToolModel):
    scenario_result: ScenarioResult = Field(
        description="Successful scene_instance_generator (Tool 02) result_ref path or result object."
    )
    candidate_id: NonEmptyStr = Field(description="Selected candidate_id from Tool 02.")
    retrieval_result: RetrievalContext = Field(
        description="Successful video_retriever (Tool 03) result_ref path or result object."
    )
    scene_token: NonEmptyStr | None = Field(
        default=None,
        description="Optional scene_token from video_retriever.top_candidates (rank 1-4) to select a non-top-1 base scene directly using scene_memory.",
    )
    vehicle_catalog_class: VehicleClass | None = Field(
        default=None,
        description="Optional vehicle catalog class override (car / bus / truck) for add_vehicle.",
    )

    @field_validator("scenario_result", mode="before")
    @classmethod
    def check_scenario(cls, raw: Any) -> Any:
        if isinstance(raw, dict):
            if isinstance(raw.get("result_ref"), str) and "minimal_script" not in raw:
                return load_tool_result(raw["result_ref"], expected_tool="scene_instance_generator")
            if isinstance(raw.get("result"), dict):
                return raw["result"]
            return raw
        return load_tool_result(raw, expected_tool="scene_instance_generator")

    @field_validator("retrieval_result", mode="before")
    @classmethod
    def check_retrieval(cls, raw: Any) -> Any:
        if isinstance(raw, dict):
            if isinstance(raw.get("result_ref"), str) and "scene_ref" not in raw:
                return load_tool_result(raw["result_ref"], expected_tool="video_retriever")
            if isinstance(raw.get("result"), dict):
                return raw["result"]
            return raw
        return load_tool_result(raw, expected_tool="video_retriever")

    @model_validator(mode="after")
    def match_candidate(self):
        if self.retrieval_result.candidate_id and self.retrieval_result.candidate_id != self.candidate_id:
            raise ValueError("candidate_id must match retrieval_result.candidate_id")
        if not any(c.candidate_id == self.candidate_id for c in self.scenario_result.candidates):
            raise ValueError(f"candidate_id {self.candidate_id!r} not found in scenario_result.candidates")
        return self

    @property
    def candidate(self):
        return next(c for c in self.scenario_result.candidates if c.candidate_id == self.candidate_id)

    @model_validator(mode="after")
    def resolve_selected_candidate(self):
        if self.scene_token:
            want = self.scene_token.strip().split("-")[-1]
            cur = self.retrieval_result.scene_ref.scene_token.strip().split("-")[-1]
            if want != cur:
                for cand in self.retrieval_result.top_candidates:
                    if not isinstance(cand, dict):
                        continue
                    ctok = str(cand.get("scene_token") or (cand.get("scene_ref") or {}).get("scene_token") or "").strip().split("-")[-1]
                    if ctok == want and isinstance(cand.get("scene_ref"), dict):
                        self.retrieval_result.scene_ref = SceneReference.model_validate(cand["scene_ref"])
                        return self
                raise ValueError(f"scene_token {self.scene_token!r} not found in retrieval_result.top_candidates")
        return self

    @property
    def scene_ref(self) -> SceneReference:
        return self.retrieval_result.scene_ref


class Output(ToolModel):
    scene_id: NonEmptyStr
    scene_token: NonEmptyStr
    candidate_id: NonEmptyStr
    minimal_script: NonEmptyStr
    failure_context: FailureContext
    source_bev_image: str
    retrieved_bev_image: str
    static_summary: dict[str, Any] = Field(default_factory=dict)
    attack_input: dict[str, Any] = Field(
        description="Pre-packed base arguments for attack_vehicle_editor (Tool 05). Pass this output.json as attack_input_ref and specify operation, prepare_ego_history, maneuver, and lane-level instruction."
    )
    evidence: dict[str, Any] = Field(default_factory=dict)

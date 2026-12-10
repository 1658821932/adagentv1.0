"""Tool 02 contracts: Main-Agent-distilled failure info, minimal script, and 3 Tool 03 retrieval inputs (0 sub-LLM)."""
from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import Field, field_validator, model_validator

from common.artifacts import load_tool_result
from tools.llm_runtime import NonEmptyStr, ToolModel

Outcome = Literal["collision", "road_departure"]
FailureDriver = Literal["collision_with_vehicle", "collision_non_vehicle", "departure_by_other", "departure_ego_only"]
VehicleClass = Literal["car", "bus", "truck"]

SOURCE_FIELDS = ("token", "simulation", "map_location", "evidence_dir", "bev_image")


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


class FailureContext(ToolModel):
    outcome: Outcome
    failure_driver: FailureDriver
    failure_process: NonEmptyStr = Field(
        description="Concise 1-2 sentence summary of how the source failure unfolded."
    )


class CandidateInput(ToolModel):
    candidate_id: NonEmptyStr = Field(description="Stable short id: cand_1, cand_2, cand_3.")
    retrieval_query: NonEmptyStr = Field(
        min_length=6,
        max_length=48,
        description="Compact Tool 03 query (6-48 chars): weather/time when material, minimal road form, ego direction, required clear space. Omit editing/conflict/other-vehicle-action terms.",
    )
    interaction_intent: Optional[NonEmptyStr] = Field(
        default=None,
        description="One-sentence high-level interaction intent for vehicle-driven failures, or null for single-vehicle failures.",
    )
    vehicle_class: Optional[VehicleClass] = Field(
        default=None,
        description="Optional target vehicle class (car / bus / truck) when relevant; null for single-vehicle failures.",
    )


class Candidate(ToolModel):
    candidate_id: NonEmptyStr
    retrieval_query: NonEmptyStr
    interaction_intent: Optional[NonEmptyStr] = None
    vehicle_class: Optional[VehicleClass] = None
    vehicle_size_m: Optional[list[float]] = Field(default=None, min_length=3, max_length=3)


class Input(ToolModel):
    failure_analysis: str | dict[str, Any] = Field(
        description="Successful failure_analyzer (Tool 01) result_ref path or result object."
    )
    failure_process: NonEmptyStr = Field(
        description="Main Agent's 1-2 sentence summary of how the source failure occurred (from Tool 01 BEV + 8-cam + kinematics)."
    )
    failure_driver: FailureDriver = Field(
        description="Dominant cause: collision_with_vehicle / collision_non_vehicle / departure_by_other / departure_ego_only."
    )
    minimal_script: NonEmptyStr = Field(
        description="Minimal transferable failure script: essential road geometry and core interaction stripped of source-specific details."
    )
    candidates: list[CandidateInput] = Field(
        min_length=3,
        max_length=3,
        description="Three distinct retrieval candidates serving Tool 03 (video_retriever).",
    )

    @field_validator("failure_analysis", mode="before")
    @classmethod
    def check_failure_analysis(cls, raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            if isinstance(raw.get("result_ref"), str) and "violation_step" not in raw:
                value = load_tool_result(raw["result_ref"], expected_tool="failure_analyzer")
            elif isinstance(raw.get("result"), dict):
                value = raw["result"]
            else:
                value = raw
        else:
            value = load_tool_result(raw, expected_tool="failure_analyzer")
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
                if c.interaction_intent is not None or c.vehicle_class is not None:
                    raise ValueError("single-vehicle/non-vehicle failure must have null interaction_intent and null vehicle_class")
        else:
            for c in self.candidates:
                if c.interaction_intent is None:
                    raise ValueError("vehicle-driven failure requires non-empty interaction_intent on every candidate")
        combos = {
            (normalized(c.retrieval_query), normalized(c.interaction_intent or "null"), c.vehicle_class or "null")
            for c in self.candidates
        }
        if len(combos) != 3:
            raise ValueError("Provide three distinct candidates (retrieval_query / interaction_intent / vehicle_class)")
        return self


class Output(ToolModel):
    failure_context: FailureContext
    minimal_script: NonEmptyStr
    kinematics: dict[str, Any]
    source_bev_image: str | None = Field(default=None)
    candidates: list[Candidate] = Field(min_length=3, max_length=3)

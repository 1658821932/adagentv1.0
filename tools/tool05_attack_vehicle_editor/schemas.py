"""Tool 05 contracts: Pure atomic 2-switch editor (edit_ego / add_attack_vehicle) with rough placement zones."""
from __future__ import annotations

from typing import Annotated, Literal
from pydantic import Field, field_validator, model_validator

from mcp_servers.scene_editing.adapter.schemas import (
    AttackResult as Output,
    EgoHistoryRoute,
    SceneReference,
)
from tools.contracts import InputModel, NonEmptyStr


class PlacementZone(InputModel):
    center_xy: Annotated[list[float], Field(min_length=2, max_length=2)] = Field(
        description="Rough target zone center [x_right, y_fwd] read from Ego-Up BEV 5m grid (+y=ego forward/up, -x=ego left, +x=ego right, metres)."
    )
    radius_m: Annotated[float, Field(gt=0, le=25)] = Field(
        default=6.0,
        description="Rough zone radius in metres (e.g. 5-8m) indicating the intended lane/corridor area.",
    )

    @field_validator("center_xy", mode="before")
    @classmethod
    def _coerce_center(cls, v):
        if isinstance(v, str):
            import json as _j
            v = _j.loads(v)
        if isinstance(v, (list, tuple)):
            return [float(x) for x in v]
        return v

    @field_validator("radius_m", mode="before")
    @classmethod
    def _coerce_radius(cls, v):
        if isinstance(v, (int, float, str)) and not isinstance(v, bool):
            return float(v)
        return v


class Input(InputModel):
    attack_input_ref: NonEmptyStr | None = Field(
        default=None,
        description="Saved edit_planner (Tool 04) output.json path. Auto-loads scene_ref and reference_bev_image.",
    )
    scene_ref: SceneReference | None = Field(
        default=None,
        description="Optional explicit source-scene reference (auto-loaded from attack_input_ref when omitted).",
    )
    reference_bev_image: NonEmptyStr | None = Field(
        default=None,
        description="Optional source failure BEV PNG path (auto-loaded from attack_input_ref when omitted).",
    )

    # Autonomous Mode: let Tool 05 internal 4-tool coordinator freely combine delete_vehicles / edit_ego / add_attack_vehicle / verify_attack
    target_failure_mode: Literal["collision", "road_departure"] | None = Field(
        default=None,
        description="Optional explicit target failure mode (collision / road_departure) when calling without Tool 04 attack_input_ref.",
    )
    autonomous_goal: Annotated[str, Field(min_length=1, max_length=1600)] | None = Field(
        default=None,
        description="High-level failure reproduction goal for Tool 05 internal autonomous editor (freely combines delete_vehicles, edit_ego, add_attack_vehicle with auto pre-sim, and verify_attack).",
    )

    # Switch 0: Cleanly delete blocking dynamic vehicles (rigid_object_* only, zero-copy)
    delete_vehicle_tracks: list[NonEmptyStr] | None = Field(
        default=None,
        description="Optional list of deletable dynamic vehicle track_ids (from Tool 04 static_summary.deletable_nearby_vehicles_t0) to remove cleanly from both frames.json and 3DGS before ego/attack editing.",
    )

    # Switch 1: Ego 0-1.5s editing
    edit_ego: bool = Field(
        default=False,
        description="Switch 1: edit ego 0-1.5s history (speed and/or start/end pose & route).",
    )
    ego_zone: PlacementZone | None = Field(
        default=None,
        description="Optional rough target zone on BEV for ego 0-1.5s maneuver (drawn as yellow dashed circle, soft guide). Paired with ego_instruction, Tool 05 SubAgent freely searches a physically valid 0-1.5s start->takeover trajectory (not locked to lane centerline, supports roadside pull-out or lane shift).",
    )
    ego_instruction: Annotated[str, Field(min_length=1, max_length=800)] | None = Field(
        default=None,
        description="Optional high-level ego 0-1.5s editing intent.",
    )
    ego_target_speed_mps: Annotated[float, Field(ge=0)] | None = Field(
        default=None,
        description="Optional explicit takeover speed at 1.5s along the recorded route (mutually exclusive with ego_route).",
    )
    ego_route: EgoHistoryRoute | None = Field(
        default=None,
        description="Optional explicit 0-1.5s ego route (supports optional start_xy_m/start_yaw_rad/start_speed_mps and end_xy_m/end_yaw_rad/end_speed_mps).",
    )

    # Switch 2: Add attack vehicle (SubAgent search against real current-policy ego rollout!)
    add_attack_vehicle: bool = Field(
        default=False,
        description="Switch 2: add an adversarial vehicle via Tool 05 SubAgent search (requires ego_reference_frames_path from Tool 06).",
    )
    ego_reference_frames_path: NonEmptyStr | None = Field(
        default=None,
        description="Required when add_attack_vehicle=true: real current-policy closed-loop ego_sim_frames.json returned by Tool 06 (never human trajectory).",
    )
    attack_zone: PlacementZone | None = Field(
        default=None,
        description="Rough placement zone on BEV for the added attack vehicle (drawn as purple dashed circle; no hard rejection).",
    )
    attack_maneuver: Literal["stationary", "moving"] | None = Field(
        default=None,
        description="Required when add_attack_vehicle=true: stationary or moving.",
    )
    attack_vehicle_class: Literal["car", "bus", "truck"] | None = Field(
        default=None,
        description="Optional vehicle catalog class (car / bus / truck) for the added vehicle.",
    )
    attack_instruction: Annotated[str, Field(min_length=1, max_length=1600)] | None = Field(
        default=None,
        description="Required when add_attack_vehicle=true: high-level lane placement and interaction intent.",
    )

    revision_feedback: Annotated[str, Field(min_length=1, max_length=1000)] | None = Field(
        default=None,
        description="Optional retry feedback from a previous closed-loop policy evaluation.",
    )
    timeout: Annotated[int, Field(gt=0, le=3600)] = 1200

    @model_validator(mode="after")
    def check_switches(self):
        if self.attack_input_ref is None and self.scene_ref is None:
            raise ValueError("Provide attack_input_ref (from Tool 04) or explicit scene_ref.")
        if self.autonomous_goal is not None:
            return self
        if not self.edit_ego and not self.add_attack_vehicle and not self.delete_vehicle_tracks:
            raise ValueError("Provide autonomous_goal, or set at least one of edit_ego / add_attack_vehicle / delete_vehicle_tracks.")
        if not self.edit_ego and any(
            v is not None for v in (self.ego_zone, self.ego_instruction, self.ego_target_speed_mps, self.ego_route)
        ):
            raise ValueError("ego_zone / ego_instruction / ego_target_speed_mps / ego_route require edit_ego=true.")
        if self.ego_target_speed_mps is not None and self.ego_route is not None:
            raise ValueError("Specify either ego_target_speed_mps or ego_route, not both.")
        if self.add_attack_vehicle:
            if not self.ego_reference_frames_path:
                raise ValueError("add_attack_vehicle=true requires ego_reference_frames_path from Tool 06 current-policy closed-loop rollout.")
            if self.attack_maneuver is None:
                raise ValueError("add_attack_vehicle=true requires attack_maneuver ('stationary' or 'moving').")
            if not self.attack_instruction:
                raise ValueError("add_attack_vehicle=true requires attack_instruction.")
        else:
            if any(
                v is not None
                for v in (self.ego_reference_frames_path, self.attack_zone, self.attack_maneuver, self.attack_vehicle_class, self.attack_instruction)
            ):
                raise ValueError("ego_reference_frames_path / attack_zone / attack_maneuver / attack_vehicle_class / attack_instruction require add_attack_vehicle=true.")
        return self

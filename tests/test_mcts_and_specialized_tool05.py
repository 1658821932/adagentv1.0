"""Unit tests for MCTS multi-branch Tool 05 runner and specialized worker helpers."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from unittest import mock

from mcp_servers.scene_editing.adapter import service as se_service


def _import_specialized_workers():
    adv_dir = str(Path(__file__).resolve().parents[1] / "mcp_servers/scene_editing/core/adversarial")
    if adv_dir not in sys.path:
        sys.path.insert(0, adv_dir)
    import specialized_workers
    return specialized_workers


def test_mcts_shared_state_reader(tmp_path: Path, monkeypatch) -> None:
    sw = _import_specialized_workers()
    state_p = tmp_path / "mcts_state.json"

    monkeypatch.delenv("ADAGENT_MCTS_SHARED_STATE_PATH", raising=False)
    assert sw.read_mcts_sibling_remaining_s() == (None, None)

    state_p.write_text(json.dumps({"first_completed_wall_s": None, "grace_after_first_s": 90.0}), encoding="utf-8")
    monkeypatch.setenv("ADAGENT_MCTS_SHARED_STATE_PATH", str(state_p))
    assert sw.read_mcts_sibling_remaining_s() == (None, None)

    now = time.time()
    state_p.write_text(
        json.dumps({"first_completed_wall_s": now - 30.0, "first_branch_id": "B1", "grace_after_first_s": 90.0}),
        encoding="utf-8",
    )
    rem, st = sw.read_mcts_sibling_remaining_s()
    assert rem is not None and 55.0 <= rem <= 62.0
    assert st["first_branch_id"] == "B1"


def test_pick_fast_add_asset_selects_narrow_sedan_or_large_proxy() -> None:
    sw = _import_specialized_workers()
    assets = [
        {"asset_id": "wide_suv", "size_m": [4.9, 2.25, 1.8]},
        {"asset_id": "compact_car", "size_m": [4.45, 1.92, 1.5]},
        {"asset_id": "big_van", "size_m": [5.8, 2.35, 2.3]},
    ]
    assert sw.pick_fast_add_asset(assets, {})["asset_id"] == "compact_car"
    bus_constraints = {"reference_kinematics": {"other": {"size_m": [11.5, 2.6, 3.1]}}}
    assert sw.pick_fast_add_asset(assets, bus_constraints)["asset_id"] == "big_van"


def test_run_attack_branches_accepts_all_and_writes_grace_signal(tmp_path: Path) -> None:
    branches = [
        {"branch_id": "B1", "operation": "edit_existing", "target_vehicle_id": "V3", "attack_input": {"operation": "edit_existing", "target_track": "trk1"}},
        {"branch_id": "B2", "operation": "add_vehicle", "anchor_ids": ["A1"], "attack_input": {"operation": "add_vehicle", "maneuver": "moving"}},
    ]
    seen_calls: list[dict] = []
    observed_state_in_b2: dict = {}

    def _fake_single(ai, *, session_suffix="", key_slot=None, cancel_event=None, mcts_state_path=None):
        seen_calls.append({"suffix": session_suffix, "slot": key_slot, "mcts_state_path": mcts_state_path})
        if session_suffix == "_B1":
            time.sleep(0.05)
            return {"status": "completed", "run_dir": str(tmp_path / "r1"), "simulation_input": {"scenario_data_folder_path": str(tmp_path), "scenario_pkl_file_name": "b1.pkl", "asset_folder_path": str(tmp_path)}}
        # B2 waits slightly so parent writes first_completed_wall_s after B1 finishes
        time.sleep(0.25)
        if mcts_state_path and Path(mcts_state_path).is_file():
            observed_state_in_b2.update(json.loads(Path(mcts_state_path).read_text(encoding="utf-8")))
        return {"status": "completed", "run_dir": str(tmp_path / "r2"), "simulation_input": {"scenario_data_folder_path": str(tmp_path), "scenario_pkl_file_name": "b2.pkl", "asset_folder_path": str(tmp_path)}}

    with mock.patch.object(se_service, "_run_single_attack_rank", side_effect=_fake_single):
        out = se_service.run_attack_branches(
            branches, grace_after_first_s=60.0, start_slot=1, shared_state_dir=tmp_path,
        )

    assert out["status"] == "completed"
    assert out["completed_count"] == 2
    assert out["total_branches"] == 2
    assert out["first_completed_branch_id"] == "B1"
    assert out["mcts_grace_triggered"] is True
    assert len(out["batch_scenario_pkls"]) == 2
    assert {c["slot"] for c in seen_calls} == {1, 2}
    assert {c["suffix"] for c in seen_calls} == {"_B1", "_B2"}
    assert observed_state_in_b2.get("first_branch_id") == "B1"
    assert isinstance(observed_state_in_b2.get("first_completed_wall_s"), float)

"""Comprehensive isolated regression tests for all 12 audit items (P0 #1-#3, P1 #4-#7, P2 #8-#12).

All runtime artifacts, pools, and state files are strictly confined to pytest tmp_path — never writes to production dirs.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
import multiprocessing
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_native_export(
    export_dir: Path,
    frames_json_path: Path,
    *,
    asset_dir: Path | None = None,
    added_vehicle_assets: list[dict] | None = None,
) -> dict:
    """Create a realistic separate native_attack/ export directory with a real pickled all_scenarios.pkl."""
    import pickle

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    if asset_dir is None:
        asset_dir = export_dir / "assets_backing"
    asset_dir = Path(asset_dir)
    asset_dir.mkdir(parents=True, exist_ok=True)
    frames = json.loads(Path(frames_json_path).read_text(encoding="utf-8"))
    obj_tracks: dict = {}
    odi: dict = {}
    for fi, fr in enumerate(frames):
        anns = fr.get("anns") or {}
        toks = list(anns.get("track_tokens") or [])
        boxes = list(anns.get("gt_boxes") or [])
        names = list(anns.get("gt_names") or [])
        for tid in toks:
            obj_tracks.setdefault(str(tid), {"track_token": str(tid), "frames": []})["frames"].append(fi)
        odi[f"frame_{fi:03d}"] = {
            "timestamp": fr.get("timestamp", fi * 500000),
            "anns": {
                "track_tokens": toks,
                "gt_boxes": boxes,
                "gt_names": names,
            },
        }
    native_meta = {"added_vehicle_assets": list(added_vehicle_assets or [])}
    scenes = {
        "scene_0": {
            "object_track": obj_tracks,
            "metadata": {
                "openscene_data_infos_dict": odi,
                "native_export": native_meta,
            },
        }
    }
    pkl_name = "all_scenarios.pkl"
    (export_dir / pkl_name).write_bytes(pickle.dumps(scenes))
    return {
        "scenario_data_folder_path": str(export_dir),
        "asset_folder_path": str(asset_dir),
        "scenario_pkl_file_name": pkl_name,
    }
ADV_CORE_DIR = PROJECT_ROOT / "mcp_servers" / "scene_editing" / "core" / "adversarial"
if str(ADV_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(ADV_CORE_DIR))


def _mp_claim_worker(pool_path_str: str, token: str, run_id: str, barrier, hold_ev, out_q) -> None:
    from common.scene_pool import claim_scene_token

    barrier.wait(timeout=10)
    ok, reason = claim_scene_token(pool_path_str, token, owner_pid=os.getpid(), run_id=run_id)
    out_q.put((run_id, ok, reason))
    hold_ev.wait(timeout=10)


# =====================================================================
# P0 #1: Immutable original E0, world-frame attack preservation, atomic delete, map sync
# =====================================================================

def test_p0_1_real_scene_idempotent_e0_all_sequences_and_attack_preservation(tmp_path):
    """Real scene 429bbb65947e59c8 + real ego_history.prepare + real delete across all 4 sequences + yaw/multi-attack."""
    import ego_history
    import acceptance_policy as ap
    from common.vehicle_deletion import list_deletable_rigid_tracks
    from tools.tool05_attack_vehicle_editor import internal_orchestrator as io_mod

    cands = list((PROJECT_ROOT / "data" / "navtrain_ep_per1" / "samples").glob("429bbb65*"))
    if not cands:
        pytest.skip("Real scene 429bbb65 not present on this machine")
    sdir = cands[0]
    orig_frames = json.loads((sdir / "metadata" / "frames.json").read_text())
    orig_e0 = np.asarray(orig_frames[0]["ego2global"], float)
    orig_xy = orig_e0[:2, 3]
    orig_yaw = float(np.arctan2(orig_e0[1, 0], orig_e0[0, 0]))
    del_tracks = sorted(list_deletable_rigid_tracks(sdir))
    assert del_tracks
    del_tok = del_tracks[0]

    def measure_e0_offset(fp: Path) -> tuple[float, float, float]:
        frs = json.loads(fp.read_text())
        e0 = np.asarray(frs[0]["ego2global"], float)
        dx, dy = e0[0, 3] - orig_xy[0], e0[1, 3] - orig_xy[1]
        c, s = math.cos(orig_yaw), math.sin(orig_yaw)
        lon = c * dx + s * dy
        lat = -s * dx + c * dy
        yaw_e = math.atan2(e0[1, 0], e0[0, 0])
        dyaw = math.atan2(math.sin(yaw_e - orig_yaw), math.cos(yaw_e - orig_yaw))
        return lon, lat, dyaw

    def run_sequence(sub_name: str, actions: list[tuple[str, dict]], *, route_specs: list[tuple[float, float, float]]):
        sub_dir = tmp_path / sub_name
        rt_dir = sub_dir / "rt"
        acc = ap.for_new_run()
        offsets: list[tuple[float, float, float]] = []
        atk_world_by_track: dict[str, np.ndarray] = {}
        edit_idx = [0]
        atk_idx = [0]
        call_n = [0]

        def fake_t05(inp):
            call_n[0] += 1
            sc_in = Path(inp["scene_ref"]["frames_path"]).parent.parent
            if inp.get("edit_ego"):
                dx_req, dy_req, dyaw_req = route_specs[edit_idx[0]]
                edit_idx[0] += 1
                route = {
                    "start_xy_m": [dx_req, dy_req],
                    "start_yaw_rad": dyaw_req,
                    "start_speed_mps": 6.0,
                    "end_xy_m": [dx_req + 9.0 * math.cos(dyaw_req), dy_req + 9.0 * math.sin(dyaw_req)],
                    "end_yaw_rad": dyaw_req,
                    "end_speed_mps": 6.0,
                }
                out_sc = sub_dir / f"ego_{call_n[0]}"
                ego_history.prepare(sc_in, out_sc, None, acc, route=route)
                offsets.append(measure_e0_offset(out_sc / "metadata" / "frames.json"))
                # Verify map_features.json stayed synchronized with moved E0
                mf_orig = json.loads((sdir / "metadata" / "map_features.json").read_text())
                mf_new = json.loads((out_sc / "metadata" / "map_features.json").read_text())
                new_e0 = np.asarray(json.loads((out_sc / "metadata" / "frames.json").read_text())[0]["ego2global"], float)
                expected_shift = orig_e0[:2, 3] - new_e0[:2, 3]
                k0 = next(k for k, v in mf_orig.items() if v.get("polygon"))
                p_o = np.asarray(mf_orig[k0]["polygon"][0][:2], float)
                p_n = np.asarray(mf_new[k0]["polygon"][0][:2], float)
                assert np.allclose(p_n - p_o, expected_shift, atol=1e-5)
                # Verify every added attack vehicle stayed at its exact 3D world pose!
                frs = json.loads((out_sc / "metadata" / "frames.json").read_text())
                l2g0 = np.asarray(frs[0]["ego2global"], float) @ np.asarray(frs[0]["lidar2ego"], float)
                for tid, pw_ref in atk_world_by_track.items():
                    idx = frs[0]["anns"]["track_tokens"].index(tid)
                    box = frs[0]["anns"]["gt_boxes"][idx]
                    pw = (l2g0 @ np.array([box[0], box[1], box[2], 1.0]))[:3]
                    assert float(np.linalg.norm(pw - pw_ref)) < 1e-5
                exp_dir = sub_dir / f"native_ego_{call_n[0]}"
                sim_in = _make_fake_native_export(exp_dir, out_sc / "metadata" / "frames.json")
                return {
                    "status": "success",
                    "result": {
                        "status": "completed",
                        "operation": "ego_only",
                        "frozen_scene_path": str(out_sc),
                        "simulation_input": sim_in,
                    },
                }
            if inp.get("add_attack_vehicle"):
                atk_idx[0] += 1
                tid = f"synthetic_atk_{atk_idx[0]:02d}"
                out_sc = sub_dir / f"atk_{call_n[0]}"
                (out_sc / "metadata").mkdir(parents=True)
                frs = json.loads((sc_in / "metadata" / "frames.json").read_text())
                lx, ly = 18.0 + atk_idx[0] * 3.0, -3.0
                for fi, f in enumerate(frs):
                    anns = f["anns"]
                    anns["gt_boxes"].append([lx + fi * 0.5, ly, 0.8, 4.5, 1.9, 1.5, 0.1])
                    anns["gt_names"].append("vehicle")
                    anns["gt_velocity_3d"].append([1.0, 0.0, 0.0])
                    anns["instance_tokens"].append(f"inst_{tid}")
                    anns["track_tokens"].append(tid)
                l2g0 = np.asarray(frs[0]["ego2global"], float) @ np.asarray(frs[0]["lidar2ego"], float)
                atk_world_by_track.clear()
                atk_world_by_track[tid] = (l2g0 @ np.array([lx, ly, 0.8, 1.0]))[:3]
                (out_sc / "metadata" / "frames.json").write_text(json.dumps(frs))
                for mf in ("map_features.json", "map_drivable_official.json", "cameras.json"):
                    if (sc_in / "metadata" / mf).is_file():
                        (out_sc / "metadata" / mf).write_bytes((sc_in / "metadata" / mf).read_bytes())
                exp_dir = sub_dir / f"native_atk_{call_n[0]}"
                merged_assets = sub_dir / f"merged_assets_{call_n[0]}"
                added_meta = [{"track_id": tid, "render_token": f"rigid_object_{tid}"}]
                sim_in = _make_fake_native_export(
                    exp_dir,
                    out_sc / "metadata" / "frames.json",
                    asset_dir=merged_assets,
                    added_vehicle_assets=added_meta,
                )
                return {
                    "status": "success",
                    "result": {
                        "status": "completed",
                        "operation": "add_attack",
                        "target_track": tid,
                        "frozen_scene_path": str(out_sc),
                        "simulation_input": sim_in,
                        "native_export": {"added_vehicle_assets": added_meta},
                    },
                }
            raise AssertionError(f"Unexpected call: {inp}")

        class SeqLLM:
            def __init__(self):
                self.i = 0

            def call_functions(self, *, messages, tools):
                fn, args = actions[self.i]
                self.i += 1
                return {"message": {"role": "assistant", "tool_calls": [{"id": f"c{self.i}", "function": {"name": fn, "arguments": json.dumps(args)}}]}}

        def fake_sim(exportable, *, target_failure_mode=None):
            return {
                "status": "ok",
                "sim_executed": True,
                "verify_valid": True,
                "ego_sim_frames_path": str(sdir / "metadata" / "frames.json"),
                "pdm_score": 0.0,
                "triggered_failure": True,
                "mode_match": True,
            }

        with patch("tools.tool05_attack_vehicle_editor.real.run", side_effect=fake_t05), \
             patch.object(io_mod, "_run_lightweight_sim", side_effect=fake_sim):
            out = io_mod.run_autonomous_edit(
                scene_ref={"scene_token": sdir.name, "frames_path": str(sdir / "metadata" / "frames.json")},
                goal_instruction="test idempotent E0",
                ego_reference_frames_path=str(sdir / "metadata" / "frames.json"),
                target_failure_mode="collision",
                llm_client=SeqLLM(),
                runtime_dir=rt_dir,
            )
        assert len(offsets) == len(route_specs)
        for (lon, lat, dyaw), (rx, ry, ryaw) in zip(offsets, route_specs):
            assert abs(lon - rx) < 1e-3 and abs(lat - ry) < 1e-3 and abs(dyaw - ryaw) < 1e-3, (offsets, route_specs)
        if any(a[0] == "delete_vehicles" for a in actions):
            final_frs = json.loads((Path(out["result"]["frozen_scene_path"]) / "metadata" / "frames.json").read_text())
            assert all(del_tok not in f["anns"]["track_tokens"] for f in final_frs)
        return out

    # 1) delete -> edit -> edit
    run_sequence("seq1", [
        ("delete_vehicles", {"track_ids": [del_tok]}),
        ("edit_ego", {"ego_instruction": "s1"}),
        ("edit_ego", {"ego_instruction": "s2"}),
        ("finish_edit", {"summary": "ok"}),
    ], route_specs=[(0.0, 0.25, 0.0), (0.0, 0.25, 0.0)])

    # 2) edit -> delete -> edit
    run_sequence("seq2", [
        ("edit_ego", {"ego_instruction": "s1"}),
        ("delete_vehicles", {"track_ids": [del_tok]}),
        ("edit_ego", {"ego_instruction": "s2"}),
        ("finish_edit", {"summary": "ok"}),
    ], route_specs=[(0.0, 0.25, 0.0), (0.0, 0.25, 0.0)])

    # 3) edit -> add_attack -> edit -> edit (was 0.25/0.50/0.50; now strictly 0.25/0.25/0.25 even with yaw & combined lon/lat!)
    run_sequence("seq3", [
        ("edit_ego", {"ego_instruction": "s1"}),
        ("add_attack_vehicle", {"attack_maneuver": "moving", "attack_instruction": "a1"}),
        ("edit_ego", {"ego_instruction": "s2"}),
        ("edit_ego", {"ego_instruction": "s3"}),
        ("finish_edit", {"summary": "ok"}),
    ], route_specs=[(0.0, 0.25, 0.02), (0.5, 0.25, -0.03), (0.0, 0.25, 0.04)])

    # 4) add_attack -> delete -> edit -> add_attack2 -> edit (repeated attack + delete + combined offsets)
    out4 = run_sequence("seq4", [
        ("add_attack_vehicle", {"attack_maneuver": "moving", "attack_instruction": "a1"}),
        ("delete_vehicles", {"track_ids": [del_tok]}),
        ("edit_ego", {"ego_instruction": "s1"}),
        ("add_attack_vehicle", {"attack_maneuver": "moving", "attack_instruction": "a2"}),
        ("edit_ego", {"ego_instruction": "s2"}),
        ("finish_edit", {"summary": "ok"}),
    ], route_specs=[(0.0, 0.25, 0.03), (0.4, 0.15, -0.02)])
    final_frs4 = json.loads((Path(out4["result"]["frozen_scene_path"]) / "metadata" / "frames.json").read_text())
    # Singular 1-to-1 physics-to-3DGS asset binding: 2nd add_attack_vehicle replaces 1st cleanly!
    assert "synthetic_atk_01" not in final_frs4[0]["anns"]["track_tokens"]
    assert "synthetic_atk_02" in final_frs4[0]["anns"]["track_tokens"]


def test_p0_1_delete_failure_is_atomic(tmp_path):
    """If apply_vehicle_deletion raises mid-step, scene_rev and deleted_tracks remain untouched."""
    from tools.tool05_attack_vehicle_editor import internal_orchestrator as io_mod

    sc = tmp_path / "orig"
    (sc / "metadata").mkdir(parents=True)
    frames = [
        {"ego2global": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 0, "anns": {"gt_boxes": [], "gt_names": [], "track_tokens": []}},
        {"ego2global": [[1, 0, 0, 4], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 500000, "anns": {"gt_boxes": [], "gt_names": [], "track_tokens": []}},
    ]
    fp = sc / "metadata" / "frames.json"
    fp.write_text(json.dumps(frames))

    class FailDelLLM:
        def __init__(self): self.n = 0
        def call_functions(self, *, messages, tools):
            self.n += 1
            if self.n == 1:
                return {"message": {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "delete_vehicles", "arguments": '{"track_ids":["bad_static"]}'}}]}}
            return {"message": {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "finish_edit", "arguments": '{"summary":"stop"}'}}]}}

    with patch.object(io_mod, "apply_vehicle_deletion", side_effect=ValueError("non-deletable static vehicle")), \
         patch.object(io_mod, "list_deletable_rigid_tracks", return_value=set()):
        out = io_mod.run_autonomous_edit(
            scene_ref={"scene_token": "tok", "frames_path": str(fp)},
            goal_instruction="test atomic delete",
            llm_client=FailDelLLM(),
            runtime_dir=tmp_path / "rt",
        )
    assert out["scene_rev"] == 0
    assert out["deleted_tracks"] == []
    assert out["trace"][0]["result"]["status"] == "error"


# =====================================================================
# P0 #2 & P2 #9: Verification contract, scene_rev, max_steps=0, multimodal & protocol edge cases
# =====================================================================

def test_p0_2_and_p2_9_verify_contract_and_multimodal_edge_cases(tmp_path):
    from tools.tool05_attack_vehicle_editor import internal_orchestrator as io_mod

    sc = tmp_path / "orig"
    (sc / "metadata").mkdir(parents=True)
    frames = [
        {"ego2global": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 0, "anns": {"gt_boxes": [], "gt_names": [], "track_tokens": []}},
        {"ego2global": [[1, 0, 0, 4], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 500000, "anns": {"gt_boxes": [], "gt_names": [], "track_tokens": []}},
    ]
    fp = sc / "metadata" / "frames.json"
    fp.write_text(json.dumps(frames))
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82"
    ref_bev = tmp_path / "ref.png"
    base_bev = tmp_path / "base.png"
    v_bev1 = tmp_path / "v1.png"
    for p in (ref_bev, base_bev, v_bev1):
        p.write_bytes(png_bytes)

    # 1) max_steps=0 must NOT raise UnboundLocalError
    with patch.object(io_mod, "list_deletable_rigid_tracks", return_value=set()):
        out0 = io_mod.run_autonomous_edit(
            scene_ref={"scene_token": "tok", "frames_path": str(fp)},
            goal_instruction="zero steps",
            max_steps=0,
            llm_client=object(),
            runtime_dir=tmp_path / "rt0",
        )
    assert out0["finished"] is False and out0["verify_valid"] is False and out0["status"] == "unable_to_complete"

    # 2) Failed verify -> verify_valid=False, sim_executed=False; same-turn verify->edit -> stale BEV not attached;
    #    unknown tool, invalid JSON, duplicate tc_id, finish_edit mid-turn -> valid tool_call_id pairing!
    recorded_msgs = []
    sim_seq = [
        {"status": "ok", "sim_executed": True, "verify_valid": True, "rollout_bev_image": str(v_bev1), "pdm_score": 0.8, "triggered_failure": False},
        {"status": "error", "sim_executed": False, "verify_valid": False, "error": "sim crashed"},
    ]
    sim_i = [0]

    def fake_sim(exportable, *, target_failure_mode=None):
        res = sim_seq[min(sim_i[0], len(sim_seq) - 1)]
        sim_i[0] += 1
        return res

    exp_counter = [0]

    def fake_t05(inp):
        exp_counter[0] += 1
        exp_dir = tmp_path / f"native_edge_{exp_counter[0]}"
        sim_in = _make_fake_native_export(exp_dir, fp)
        return {
            "status": "success",
            "result": {
                "status": "completed",
                "operation": "ego_only",
                "frozen_scene_path": str(sc),
                "simulation_input": sim_in,
            },
        }

    class EdgeLLM:
        def __init__(self): self.t = 0
        def call_functions(self, *, messages, tools):
            self.t += 1
            recorded_msgs.append(json.loads(json.dumps(messages)))
            if self.t == 1:
                # Turn 1: text-only (no tool calls)
                return {"message": {"role": "assistant", "content": "thinking..."}}
            if self.t == 2:
                # Turn 2: edit_ego + verify_attack + edit_ego (same-turn verify followed by edit -> BEV is stale, MUST NOT attach!)
                # Also duplicate tc_id "dup" and unknown tool + invalid JSON!
                return {"message": {"role": "assistant", "tool_calls": [
                    {"id": "dup", "function": {"name": "edit_ego", "arguments": '{"target_speed_mps": 6.0}'}},
                    {"id": "dup", "function": {"name": "verify_attack", "arguments": "{}"}},
                    {"id": "", "function": {"name": "edit_ego", "arguments": '{"target_speed_mps": 7.0}'}},
                    {"id": "u1", "function": {"name": "nonexistent_tool", "arguments": "{}"}},
                    {"id": "j1", "function": {"name": "edit_ego", "arguments": "{broken json"}},
                ]}}
            if self.t == 3:
                # Turn 3: verify_attack (fails!) -> MUST NOT mark verify_valid=True, MUST NOT leave old BEV!
                return {"message": {"role": "assistant", "tool_calls": [
                    {"id": "v_fail", "function": {"name": "verify_attack", "arguments": "{}"}},
                ]}}
            # Turn 4: finish_edit in the MIDDLE of 2 tool_calls -> trailing tool_call must get skipped response!
            return {"message": {"role": "assistant", "tool_calls": [
                {"id": "fin", "function": {"name": "finish_edit", "arguments": '{"summary": "done"}'}},
                {"id": "after_fin", "function": {"name": "verify_attack", "arguments": "{}"}},
            ]}}

    with patch.object(io_mod, "_run_lightweight_sim", side_effect=fake_sim), \
         patch("tools.tool05_attack_vehicle_editor.real.run", side_effect=fake_t05), \
         patch.object(io_mod, "list_deletable_rigid_tracks", return_value=set()):
        out = io_mod.run_autonomous_edit(
            scene_ref={"scene_token": "tok", "frames_path": str(fp)},
            goal_instruction="edge cases",
            reference_bev_image=str(ref_bev),
            base_bev_image=str(base_bev),
            target_failure_mode="road_departure",
            llm_client=EdgeLLM(),
            runtime_dir=tmp_path / "rt_edge",
        )

    assert out["finished"] is True
    assert out["sim_executed"] is False
    assert out["verify_valid"] is False
    assert out["last_verify_stale"] is True
    assert out["verified_rev"] == 1 and out["scene_rev"] == 2
    # Check Turn 3 received ZERO verify BEV images (Turn 2 verify was invalidated by Turn 2's subsequent edit_ego!),
    # while initial messages[1] STILL preserved both ref_bev and base_bev!
    t3_msgs = recorded_msgs[2]
    init_imgs = sum(1 for p in t3_msgs[1]["content"] if isinstance(p, dict) and p.get("type") == "image_url")
    verify_imgs_t3 = sum(
        1 for m in t3_msgs[2:] if isinstance(m.get("content"), list)
        for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url"
    )
    assert init_imgs == 2
    assert verify_imgs_t3 == 0
    # Verify OpenAI pairing: every assistant tool_call_id has a matching role="tool" message right after it
    last_msgs = recorded_msgs[-1]
    for i, m in enumerate(last_msgs):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            want_ids = [tc["id"] for tc in m["tool_calls"]]
            assert len(want_ids) == len(set(want_ids)), "Duplicate tool_call_id leaked!"
            got_ids = [last_msgs[i + 1 + k]["tool_call_id"] for k in range(len(want_ids))]
            assert got_ids == want_ids


# =====================================================================
# P0 #3: Single canonical violation gate parity between Tool 05 & Tool 06
# =====================================================================

@pytest.mark.parametrize(
    "score,nc,dac,fvs,mode,threshold,expected",
    [
        (0.0, 0.0, 1.0, 6, "collision", 0.5, True),
        (0.0, 0.0, 1.0, 6, "road_departure", 0.5, False),
        (0.0, 0.0, 1.0, 6.5, "collision", 0.5, False),
        (0.0, 0.0, 1.0, 6, "", 0.5, False),
        (0.0, 0.0, 1.0, 6, None, 0.5, False),
        (0.0, 0.0, 1.0, 6, "unknown_mode", 0.5, False),
        (0.0, 1.0, 0.0, 6.0, "road_departure", 0.5, True),
        (0.5, 0.0, 1.0, 6, "collision", 0.5, False),
        (0.49, 0.0, 1.0, 6, "collision", 0.5, True),
        (0.4, 0.0, 1.0, 6, "collision", 0.3, False),
        (0.0, 0.0, 1.0, 5, "collision", 0.5, False),
        (float("nan"), 0.0, 1.0, 6, "collision", 0.5, False),
        (float("inf"), 0.0, 1.0, 6, "collision", 0.5, False),
        (0.0, float("nan"), 1.0, 6, "collision", 0.5, False),
        (0.0, 0.0, float("nan"), 6, "collision", 0.5, False),
        (0.0, 0.0, 1.0, float("nan"), "collision", 0.5, False),
    ],
)
def test_p0_3_single_violation_gate_parity(score, nc, dac, fvs, mode, threshold, expected):
    from common.scene_pool import audit_tool06_result, evaluate_violation_gate

    res = {
        "pdm_subscores": {
            "overall_average": {
                "score": score,
                "no_at_fault_collisions": nc,
                "drivable_area_compliance": dac,
                "first_violation_step": fvs,
            }
        },
        "rlft_data_report": {"status": "ready", "eligible_scene_count": 1},
    }
    g = evaluate_violation_gate(res, target_failure_mode=mode, threshold=threshold)
    t06_ok, _, _ = audit_tool06_result(res, src_outcome=str(mode or ""), src_v0=None, threshold=threshold)
    assert g["triggered_failure"] is expected
    assert t06_ok is expected


# =====================================================================
# P1 #4: Kernel driving-direction counterexamples A, B, C & unified entry
# =====================================================================

def test_p1_4_driving_direction_counterexamples_a_b_c():
    from ego_road_checks import check_driving_direction

    # A: Sparse sampling miss (61 pts at 12 m/s, short opposing connector between old 7-pt checkpoints)
    t61 = np.linspace(0.0, 1.5, 61)
    xy61 = np.column_stack([t61 * 12.0, np.zeros_like(t61)])
    yaw61 = np.zeros_like(t61)
    mf_a = {
        "short_opp": {
            "type": "LANE_CONNECTOR",
            "polygon": [[1.2, -2.0], [2.2, -2.0], [2.2, 2.0], [1.2, 2.0]],
            "polyline": [[2.2, 0.0], [1.2, 0.0]],
        }
    }
    res_a = check_driving_direction(t61, xy61, yaw61, mf_a, 0.0)
    assert res_a["passed"] is False and res_a["status"] == "failed" and len(res_a["violations"]) >= 1

    # B: Curved centerline (0,0)->(10,0)->(8,1), vehicle at (9.75, 0.125) moving along (-2, 1)
    mf_b = {
        "curve": {
            "type": "LANE_SURFACE_STREET",
            "polygon": [[-2, -2], [12, -2], [12, 4], [-2, 4]],
            "polyline": [[0.0, 0.0], [10.0, 0.0], [8.0, 1.0]],
        }
    }
    res_b = check_driving_direction(
        np.array([0.0]), np.array([[9.75, 0.125]]), np.array([math.atan2(1.0, -2.0)]), mf_b, 0.0
    )
    assert res_b["passed"] is True and res_b["status"] == "passed" and abs(res_b["worst_cos"] - 1.0) < 1e-6

    # C: Missing lane evidence explicitly marked insufficient_evidence (worst_cos=None, not fake 1.0)
    res_c = check_driving_direction(np.array([0.0, 0.5]), np.array([[50.0, 50.0], [55.0, 50.0]]), np.array([0.0, 0.0]), {}, 0.0)
    assert res_c["passed"] is True and res_c["status"] == "insufficient_evidence" and res_c["worst_cos"] is None


# =====================================================================
# P1 #5: Hardened active_claims concurrency, fail-closed lock, host/TTL/PID-reuse, corrupt JSON
# =====================================================================

def test_p1_5_scene_pool_concurrency_lock_host_ttl_pid_reuse_and_corrupt_json(tmp_path):
    from common import scene_pool as sp

    # 1) Multi-process contention: 6 processes race for same token -> strictly 1 wins!
    pool_mp = tmp_path / "mp_pool.json"
    q = multiprocessing.Queue()
    barrier = multiprocessing.Barrier(6)
    hold_ev = multiprocessing.Event()
    procs = [
        multiprocessing.Process(target=_mp_claim_worker, args=(str(pool_mp), "tok_race", f"run_{i}", barrier, hold_ev, q))
        for i in range(6)
    ]
    for p in procs:
        p.start()
    results = [q.get(timeout=15) for _ in procs]
    hold_ev.set()
    for p in procs:
        p.join(timeout=15)
    winners = [r for r in results if r[1] is True]
    assert len(winners) == 1, results

    # 2) Lock acquisition OSError MUST fail closed (never yield unlocked!)
    pool_lock_err = tmp_path / "lock_err.json"
    with patch("fcntl.flock", side_effect=OSError("lock unavailable")):
        with pytest.raises(RuntimeError, match="Failed to acquire scene pool lock"):
            sp.claim_scene_token(pool_lock_err, "tok_x", owner_pid=os.getpid(), run_id="r1")

    # 3) Foreign-host claim MUST NOT be pruned by local os.kill while unexpired, and IS pruned once expired!
    pool_host = tmp_path / "host_pool.json"
    now = datetime.now(timezone.utc)
    pool_host.write_text(json.dumps({
        "used_scene_tokens": [],
        "records": [],
        "active_claims": {
            "tok_foreign_live": {
                "host": "remote-gpu-server-99",
                "owner_pid": 99999999,
                "run_id": "remote_run_1",
                "lease_id": "lease_remote_1",
                "claimed_at": now.isoformat(),
                "expires_at": (now + timedelta(seconds=600)).isoformat(),
            },
            "tok_foreign_expired": {
                "host": "remote-gpu-server-99",
                "owner_pid": 99999999,
                "run_id": "remote_run_2",
                "lease_id": "lease_remote_2",
                "claimed_at": (now - timedelta(seconds=7200)).isoformat(),
                "expires_at": (now - timedelta(seconds=60)).isoformat(),
            },
            "tok_pid_reused": {
                "host": sp._current_host(),
                "owner_pid": os.getpid(),
                "pid_start_ticks": 1,  # does not match current process start ticks!
                "run_id": "old_reused_run",
                "lease_id": "lease_reused",
                "claimed_at": now.isoformat(),
                "expires_at": (now + timedelta(seconds=600)).isoformat(),
            },
        },
    }), encoding="utf-8")
    ok_live, reason_live = sp.claim_scene_token(pool_host, "tok_foreign_live", owner_pid=os.getpid(), run_id="local_r1")
    assert ok_live is False and "remote-gpu-server-99" in str(reason_live)
    ok_exp, _ = sp.claim_scene_token(pool_host, "tok_foreign_expired", owner_pid=os.getpid(), run_id="local_r2")
    assert ok_exp is True
    # Wrong owner cannot release or clobber tok_foreign_live!
    assert sp.release_scene_claims(pool_host, owner_pid=os.getpid(), run_id="local_r1") == []
    with pytest.raises(RuntimeError, match="actively claimed by another live owner"):
        sp.record_used_scene_token(pool_host, "tok_foreign_live", run_id="local_r1", owner_pid=os.getpid())
    # PID-reused claim on same host (wrong start_ticks) is pruned on Linux (/proc available)
    if sp._pid_start_ticks(os.getpid()) is not None:
        ok_reuse, _ = sp.claim_scene_token(pool_host, "tok_pid_reused", owner_pid=os.getpid(), run_id="local_r3")
        assert ok_reuse is True

    # 4) Corrupt JSON pool file MUST fail closed (ValueError)
    corrupt = tmp_path / "corrupt_pool.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt scene pool JSON"):
        sp.load_excluded_scene_tokens(corrupt)


# =====================================================================
# P1 #6, P1 #7, P2 #8, P2 #10, P2 #11, P2 #12
# =====================================================================

def test_p1_7_allowlist_fail_closed(tmp_path):
    from mcp_servers.sentry_video_search.adapter import service as adp_svc

    # Missing default/explicit file -> FileNotFoundError
    with patch.dict(os.environ, {adp_svc.ALLOWED_TOKENS_ENV_VAR: str(tmp_path / "missing.txt")}):
        with pytest.raises(FileNotFoundError):
            adp_svc._load_allowed_scene_tokens()
    # Empty file -> ValueError
    empty = tmp_path / "empty.txt"
    empty.write_text("# comment only\n", encoding="utf-8")
    with patch.dict(os.environ, {adp_svc.ALLOWED_TOKENS_ENV_VAR: str(empty)}):
        with pytest.raises(ValueError, match="contains no valid tokens"):
            adp_svc._load_allowed_scene_tokens()
    # Explicit 'off' -> None
    with patch.dict(os.environ, {adp_svc.ALLOWED_TOKENS_ENV_VAR: "off"}):
        assert adp_svc._load_allowed_scene_tokens() is None


def test_p2_10_tool03_search_edge_cases(tmp_path):
    from mcp_servers.sentry_video_search.core import service as core_svc
    from mcp_servers.sentry_video_search.core.config import SearchConfig

    (tmp_path / ".sentrysearch" / "db").mkdir(parents=True)
    # 10 chunks all from 1 scene followed by 3 distinct eligible scenes
    all_items = [
        ({"source_file": "/data/same_scene.mp4", "start_time": float(i), "end_time": float(i + 5)}, 0.01 + i * 0.001)
        for i in range(10)
    ] + [
        ({"source_file": f"/data/scene_{i}.mp4", "start_time": 0.0, "end_time": 5.0}, 0.20 + i * 0.01)
        for i in range(3)
    ]
    embed_calls = []

    class FakeEmbedder:
        def embed_query(self, q):
            embed_calls.append(q)
            return [0.1, 0.2]

    class FakeCollection:
        def count(self): return len(all_items)
        def query(self, *, query_embeddings, n_results, include, where=None):
            sl = all_items[:n_results]
            return {"metadatas": [[m for m, _ in sl]], "distances": [[d for _, d in sl]]}

    class FakeStore:
        def __init__(self, *a, **kw): self.collection = FakeCollection()

    cfg = SearchConfig(runtime_home=tmp_path, search_results=4)
    with patch("mcp_servers.sentry_video_search.core.vendor.sentrysearch.embedder.get_embedder", return_value=FakeEmbedder()), \
         patch("mcp_servers.sentry_video_search.core.vendor.sentrysearch.embedder.reset_embedder"), \
         patch("mcp_servers.sentry_video_search.core.vendor.sentrysearch.store.SentryStore", FakeStore):
        # Empty source_files=[] must return [] (strict intersection, NOT unrestricted!)
        assert core_svc._search_index("q", cfg, source_files=[]) == []
        # search_results <= 0 must return []
        assert core_svc._search_index("q", SearchConfig(runtime_home=tmp_path, search_results=0)) == []
        # Multiple chunks from same_scene must not stop expansion before finding distinct scenes
        hits = core_svc._search_index("q", cfg, source_filter=lambda s: True, initial_fetch=4)
        assert len(embed_calls) == 1
        assert len(hits) == 4


def test_p1_6_and_p2_11_batch_decoupling_and_api_classification(tmp_path):
    from scripts import run_batch_generation as rbg

    # P1 #6: custom pool_file.parent has a decoy checkpoint.pth; _run_single_scene must NOT load it when exp_dir is elsewhere!
    decoy_dir = tmp_path / "other_exp"
    decoy_dir.mkdir()
    (decoy_dir / "checkpoint.pth").write_bytes(b"decoy")
    exp_dir = tmp_path / "my_exp"
    exp_dir.mkdir()
    (exp_dir / "checkpoint.pth").write_bytes(b"real")

    captured_env = {}

    class FakeProc:
        pid = 12345
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def wait(self, timeout=None): return 0

    def fake_popen(cmd, *, cwd, env, stdout, stderr, start_new_session):
        captured_env.update(env)
        return FakeProc()

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("WORLDENGINE_POLICY_CHECKPOINT", None)
        with patch.object(rbg.subprocess, "Popen", side_effect=fake_popen):
            rbg._run_single_scene(
                python_bin="python",
                simulation="/sim",
                token="tok1",
                round_idx=1,
                prev_bucket=None,
                pdm_threshold=0.5,
                tool05_timeout_s=60,
                run_timeout_s=120,
                pool_file=decoy_dir / "shared_pool.json",
                logs_root=tmp_path / "logs",
                exp_dir=exp_dir,
            )
    assert captured_env["WORLDENGINE_POLICY_CHECKPOINT"] == str((exp_dir / "checkpoint.pth").resolve())

    # P1 #6 resume guard: mismatched checkpoint raises ValueError
    st_path = exp_dir / "batch_state.json"
    st = rbg._load_state(st_path, simulation="/sim", pdm_threshold=0.5, tool05_timeout_s=60, pool_file=decoy_dir / "p.json", policy_checkpoint=exp_dir / "checkpoint.pth")
    rbg._save_state(st_path, st)
    with pytest.raises(ValueError, match="Policy checkpoint mismatch"):
        rbg._load_state(st_path, simulation="/sim", pdm_threshold=0.5, tool05_timeout_s=60, pool_file=decoy_dir / "p.json", policy_checkpoint=decoy_dir / "checkpoint.pth")

    # P2 #11: _is_api_failure catches APITimeoutError & NoOutputTimeout
    assert rbg._is_api_failure({"reason": "agent_exit_1: APITimeoutError: Request timed out."}) is True
    assert rbg._is_api_failure({"reason": "NoOutputTimeout after 120s"}) is True


def test_p2_8_and_p2_12_budget_scope_and_zone_schema_and_executed_route(tmp_path):
    from business_outcome import attack_retry_policy
    from tools.tool05_attack_vehicle_editor import internal_orchestrator as io_mod
    from tools.tool05_attack_vehicle_editor import real as t05_real

    # P2 #8 structured budget_scope
    assert attack_retry_policy("cumulative_attack_api_budget_exhausted", {})["budget_scope"] == "cumulative_api"
    assert attack_retry_policy("constructor_budget_exhausted_without_qualified_candidate", {})["budget_scope"] == "constructor"
    p_obj = attack_retry_policy("object_selection_budget_exhausted", {})
    assert p_obj["budget_exhausted"] is False and p_obj["retry_allowed"] is True and p_obj["budget_scope"] == "object_selection"
    p_rev = attack_retry_policy("request_timeout", {"resumable_candidate_ids": ["c1"]})
    assert p_rev["budget_exhausted"] is False and p_rev["retry_allowed"] is True and p_rev["budget_scope"] == "candidate_review"

    # P2 #12: Ego-Up helpers & no monkeypatch / legacy names
    assert t05_real._egoup_to_local([2.0, 10.0]) == [10.0, -2.0]
    src = Path(t05_real.__file__).read_text(encoding="utf-8")
    assert "orig_savefig" not in src and "start_xy_en" not in src and "end_xy_en" not in src

    # Bug #21 & #22: zone schema declares [x_right, y_fwd], _summarize_ego_history_egoup returns ground truth
    by_name = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in io_mod.INTERNAL_TOOLS}
    for tname, zkey in (("edit_ego", "ego_zone"), ("add_attack_vehicle", "attack_zone")):
        desc = by_name[tname][zkey]["properties"]["center_xy"].get("description", "")
        assert "x_right" in desc and "y_fwd" in desc

    orig = [{"ego2global": [[0, -1, 0, 100.0], [1, 0, 0, 200.0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 0}]
    edited = [
        {"ego2global": [[0, -1, 0, 101.0], [1, 0, 0, 200.0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 0},
        {"ego2global": [[0, -1, 0, 101.0], [1, 0, 0, 203.0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 500000},
        {"ego2global": [[0, -1, 0, 101.0], [1, 0, 0, 206.0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 1000000},
        {"ego2global": [[0, -1, 0, 101.0], [1, 0, 0, 209.0], [0, 0, 1, 0], [0, 0, 0, 1]], "timestamp": 1500000},
    ]
    fp_o, fp_e = tmp_path / "orig.json", tmp_path / "edited.json"
    fp_o.write_text(json.dumps(orig))
    fp_e.write_text(json.dumps(edited))
    summary = io_mod._summarize_ego_history_egoup(fp_e, fp_o)
    assert summary["start_xy_egoup"] == [1.0, 0.0] and summary["end_xy_egoup"] == [1.0, 9.0] and summary["start_speed_mps"] == 6.0


# ==============================================================================
# Round 3 Structural Root-Cause Regression Tests (All 13 Audit Items)
# ==============================================================================


def test_r3_p0_1_all_seven_delete_export_sequences_and_t06_schema(tmp_path):
    """P0-1: All 7 required edit/add/delete/verify/finish sequences preserve distinct native_attack PKL,
    update all_scenarios.pkl + deleted_tracks.json + frames.json, and validate with real Tool06 Input schema."""
    from common.native_package import read_native_package_metadata, validate_native_simulation_input
    from tools.tool05_attack_vehicle_editor import internal_orchestrator as io_mod
    from tools.tool06_policy_runner.schemas import Input as Tool06Input

    orig = tmp_path / "orig_scene"
    (orig / "metadata").mkdir(parents=True)
    del_a, del_b, keep_c = "track_del_a", "track_del_b", "track_keep_c"
    base_frames = []
    for fi in range(4):
        base_frames.append({
            "timestamp": fi * 500000,
            "ego2global": [[1, 0, 0, fi * 2.0], [0, 1, 0, 0.0], [0, 0, 1, 0.0], [0, 0, 0, 1]],
            "lidar2ego": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            "anns": {
                "track_tokens": [del_a, del_b, keep_c],
                "gt_boxes": [
                    [10.0, 0.0, 0.5, 4.5, 2.0, 1.5, 0.0],
                    [15.0, 3.0, 0.5, 4.5, 2.0, 1.5, 0.0],
                    [20.0, -3.0, 0.5, 4.5, 2.0, 1.5, 0.0],
                ],
                "gt_velocity_3d": [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                "gt_names": ["vehicle", "vehicle", "vehicle"],
                "instance_tokens": ["ia", "ib", "ic"],
            },
        })
    (orig / "metadata" / "frames.json").write_text(json.dumps(base_frames))

    sequences = [
        ("seq1_edit_del_verify", [("edit_ego", {"target_speed_mps": 6.0}), ("delete_vehicles", {"track_ids": [del_a]}), ("verify_attack", {}), ("finish_edit", {"summary": "s1"})], [del_a], False),
        ("seq2_edit_del_finish", [("edit_ego", {"target_speed_mps": 6.0}), ("delete_vehicles", {"track_ids": [del_a]}), ("finish_edit", {"summary": "s2"})], [del_a], False),
        ("seq3_add_del_verify", [("add_attack_vehicle", {"attack_maneuver": "moving", "attack_instruction": "a"}), ("delete_vehicles", {"track_ids": [del_a]}), ("verify_attack", {}), ("finish_edit", {"summary": "s3"})], [del_a], True),
        ("seq4_add_del_finish", [("add_attack_vehicle", {"attack_maneuver": "moving", "attack_instruction": "a"}), ("delete_vehicles", {"track_ids": [del_a]}), ("finish_edit", {"summary": "s4"})], [del_a], True),
        ("seq5_edit_add_del_finish", [("edit_ego", {"target_speed_mps": 6.0}), ("add_attack_vehicle", {"attack_maneuver": "moving", "attack_instruction": "a"}), ("delete_vehicles", {"track_ids": [del_a]}), ("finish_edit", {"summary": "s5"})], [del_a], True),
        ("seq6_edit_del_edit_del_finish", [("edit_ego", {"target_speed_mps": 6.0}), ("delete_vehicles", {"track_ids": [del_a]}), ("edit_ego", {"target_speed_mps": 7.0}), ("delete_vehicles", {"track_ids": [del_b]}), ("finish_edit", {"summary": "s6"})], [del_a, del_b], False),
        ("seq7_del_edit_add_del_verify", [("delete_vehicles", {"track_ids": [del_a]}), ("edit_ego", {"target_speed_mps": 6.0}), ("add_attack_vehicle", {"attack_maneuver": "moving", "attack_instruction": "a"}), ("delete_vehicles", {"track_ids": [del_b]}), ("verify_attack", {}), ("finish_edit", {"summary": "s7"})], [del_a, del_b], True),
    ]

    for name, actions, expected_deleted, expect_attack in sequences:
        sub = tmp_path / name
        call_n = [0]
        verify_checked = []

        def fake_t05(inp):
            call_n[0] += 1
            sc_in = Path(inp["scene_ref"]["frames_path"]).parent.parent
            frs = json.loads((sc_in / "metadata" / "frames.json").read_text())
            out_sc = sub / f"phys_{call_n[0]}"
            (out_sc / "metadata").mkdir(parents=True)
            tid = None
            added_meta = []
            if inp.get("add_attack_vehicle"):
                tid = f"atk_{name}"
                for fr in frs:
                    anns = fr["anns"]
                    anns["track_tokens"].append(tid)
                    anns["gt_boxes"].append([12.0, -2.0, 0.5, 4.5, 2.0, 1.5, 0.0])
                    anns["gt_velocity_3d"].append([2.0, 0.0, 0.0])
                    anns["gt_names"].append("vehicle")
                    anns["instance_tokens"].append(f"inst_{tid}")
                added_meta = [{"track_id": tid, "render_token": f"rigid_object_{tid}"}]
            (out_sc / "metadata" / "frames.json").write_text(json.dumps(frs))
            exp_dir = sub / f"native_{call_n[0]}"
            assets_dir = sub / f"assets_{call_n[0]}"
            sim_in = _make_fake_native_export(exp_dir, out_sc / "metadata" / "frames.json", asset_dir=assets_dir, added_vehicle_assets=added_meta)
            return {
                "status": "success",
                "result": {
                    "status": "completed",
                    "operation": "add_attack" if tid else "ego_only",
                    "target_track": tid,
                    "frozen_scene_path": str(out_sc),
                    "simulation_input": sim_in,
                    "native_export": {"added_vehicle_assets": added_meta},
                },
            }

        def fake_sim(exportable, *, target_failure_mode=None):
            # Verify simulation receives a valid distinct PKL!
            si = exportable["simulation_input"]
            assert Path(exportable["frozen_scene_path"]).resolve() != Path(si["scenario_data_folder_path"]).resolve()
            assert (Path(si["scenario_data_folder_path"]) / si["scenario_pkl_file_name"]).is_file()
            verify_checked.append(si["scenario_data_folder_path"])
            return {
                "status": "ok",
                "sim_executed": True,
                "verify_valid": True,
                "pdm_score": 0.0,
                "triggered_failure": True,
                "mode_match": True,
                "ego_sim_frames_path": str(orig / "metadata" / "frames.json"),
            }

        class SeqLLM:
            def __init__(self):
                self.i = 0
            def call_functions(self, *, messages, tools):
                fn, args = actions[self.i]
                self.i += 1
                return {"message": {"role": "assistant", "tool_calls": [{"id": f"c{self.i}", "function": {"name": fn, "arguments": json.dumps(args)}}]}}

        with patch("tools.tool05_attack_vehicle_editor.real.run", side_effect=fake_t05),              patch.object(io_mod, "_run_lightweight_sim", side_effect=fake_sim),              patch("common.vehicle_deletion.list_deletable_rigid_tracks", return_value={del_a, del_b}),              patch.object(io_mod, "list_deletable_rigid_tracks", return_value={del_a, del_b}):
            out = io_mod.run_autonomous_edit(
                scene_ref={"scene_token": "tok_r3", "frames_path": str(orig / "metadata" / "frames.json")},
                goal_instruction=f"test {name}",
                ego_reference_frames_path=str(orig / "metadata" / "frames.json"),
                target_failure_mode="collision" if expect_attack else "road_departure",
                llm_client=SeqLLM(),
                runtime_dir=sub / "rt",
            )

        assert out["status"] == "completed", (name, out)
        assert out["candidate_ready_for_t06"] is True, (name, out)
        res = out["result"]
        sim_in = res["simulation_input"]
        frozen = Path(res["frozen_scene_path"]).resolve()
        pkl_dir = Path(sim_in["scenario_data_folder_path"]).resolve()
        assert frozen != pkl_dir, name

        t06_in = Tool06Input.model_validate({"attack_result": res})
        t06_pkl = Path(t06_in.scenario_data_folder_path, t06_in.scenario_pkl_file_name)
        assert t06_pkl.is_file(), name
        assert Path(t06_in.asset_folder_path).is_dir(), name

        pkg = read_native_package_metadata(t06_in.scenario_data_folder_path, t06_in.scenario_pkl_file_name)
        out_frs = json.loads((frozen / "metadata" / "frames.json").read_text())
        del_json = json.loads((pkl_dir / "deleted_tracks.json").read_text())
        for dt in expected_deleted:
            assert dt in del_json, (name, dt, del_json)
            assert dt not in pkg["object_tracks"], (name, dt)
            assert all(dt not in fr["anns"]["track_tokens"] for fr in out_frs), (name, dt)
        assert keep_c in pkg["object_tracks"], name
        if expect_attack:
            atk_tid = f"atk_{name}"
            assert res["target_track"] == atk_tid
            assert t06_in.collision_target_track == atk_tid
            assert atk_tid in pkg["object_tracks"]
            assert any(a.get("track_id") == atk_tid for a in pkg["added_vehicle_assets"])
        val_ok, val_err = validate_native_simulation_input(
            sim_in, frozen_scene_path=str(frozen), deleted_tracks=expected_deleted, expected_target_track=res.get("target_track")
        )
        assert val_ok, (name, val_err)
        if any(a[0] == "verify_attack" for a in actions):
            assert len(verify_checked) >= 1 and Path(verify_checked[-1]).resolve() == pkl_dir


def test_r3_p0_2_non_planar_se3_velocity_and_heading_conservation(tmp_path):
    """P0-2: Non-planar lidar2ego (roll=8, pitch=-12, yaw=20 deg) + ego yaw edit=30 deg conserves
    exact 3D world position, 3D world velocity, and world planar heading in both ego_history and orchestrator."""
    from scipy.spatial.transform import Rotation
    import ego_history
    from run_ego_reference import ego_path_from_frames
    from tools.tool05_attack_vehicle_editor.internal_orchestrator import (
        _extract_world_actor_trajectory,
        _build_canonical_ego_input_scene,
    )

    cands = list((PROJECT_ROOT / "data" / "navtrain_ep_per1" / "samples").glob("429bbb65*"))
    if not cands:
        pytest.skip("Real scene 429bbb65 not present")
    frames = json.loads((cands[0] / "metadata" / "frames.json").read_text())
    R_l2e = Rotation.from_euler("xyz", [8.0, -12.0, 20.0], degrees=True).as_matrix()
    l2e = np.eye(4)
    l2e[:3, :3] = R_l2e
    l2e[:3, 3] = [1.0, 0.5, 1.7]

    test_frames = []
    for idx in range(4):
        fi = json.loads(json.dumps(frames[idx]))
        fi["lidar2ego"] = l2e.tolist()
        e2g = np.asarray(fi["ego2global"], float)
        fi["lidar2global"] = (e2g @ l2e).tolist()
        fi["anns"] = {
            "gt_boxes": [[5.0 + idx, -2.0, 0.5, 4.5, 2.0, 1.6, 0.7]],
            "gt_velocity_3d": [[10.0, 2.0, 0.1]],
            "gt_names": ["vehicle"],
            "track_tokens": ["actor_se3"],
        }
        test_frames.append(fi)

    _, old_xy, old_yaw = ego_path_from_frames(test_frames)
    new_xy = old_xy + np.array([0.4, -0.3])
    new_yaw = old_yaw + math.radians(30.0)

    l2g_old = np.asarray(test_frames[0]["lidar2global"], float)
    p_w_old = l2g_old[:3, :3] @ np.array([5.0, -2.0, 0.5]) + l2g_old[:3, 3]
    v_w_old = l2g_old[:3, :3] @ np.array([10.0, 2.0, 0.1])
    d_w_old = l2g_old[:3, :3] @ np.array([math.cos(0.7), math.sin(0.7), 0.0])
    h_w_old = math.atan2(d_w_old[1], d_w_old[0])

    # 1) ego_history.reproject_frames
    reproj = ego_history.reproject_frames(json.loads(json.dumps(test_frames)), new_xy, new_yaw)
    rl2g = np.asarray(reproj[0]["lidar2global"], float)
    rb = reproj[0]["anns"]["gt_boxes"][0]
    rv = reproj[0]["anns"]["gt_velocity_3d"][0]
    p_w_r = rl2g[:3, :3] @ np.array(rb[:3]) + rl2g[:3, 3]
    v_w_r = rl2g[:3, :3] @ np.array(rv)
    d_w_r = rl2g[:3, :3] @ np.array([math.cos(rb[6]), math.sin(rb[6]), 0.0])
    h_err_r = abs(math.degrees(math.atan2(math.sin(math.atan2(d_w_r[1], d_w_r[0]) - h_w_old), math.cos(math.atan2(d_w_r[1], d_w_r[0]) - h_w_old))))
    assert float(np.linalg.norm(p_w_r - p_w_old)) < 1e-11
    assert float(np.linalg.norm(v_w_r - v_w_old)) < 1e-11
    assert h_err_r < 1e-10

    # 2) internal_orchestrator extract -> canonical inject
    src_fp = tmp_path / "src_frames.json"
    src_fp.write_text(json.dumps(test_frames))
    orig_sc = tmp_path / "orig_reproj"
    (orig_sc / "metadata").mkdir(parents=True)
    empty_reproj = json.loads(json.dumps(reproj))
    for fr in empty_reproj:
        fr["anns"] = {"gt_boxes": [], "gt_velocity_3d": [], "gt_names": [], "track_tokens": []}
    (orig_sc / "metadata" / "frames.json").write_text(json.dumps(empty_reproj))

    w_traj = _extract_world_actor_trajectory(src_fp, "actor_se3")
    canon_ref = _build_canonical_ego_input_scene(
        orig_scene_dir=orig_sc,
        base_scene_ref={"scene_token": "429bbb65947e59c8"},
        deleted_tracks=[],
        attack_actor={"track_id": "actor_se3", "world_traj": w_traj},
        runtime_root=tmp_path / "rt",
    )
    cf0 = json.loads(Path(canon_ref["frames_path"]).read_text())[0]
    cl2g = np.asarray(cf0["lidar2global"], float)
    cb = cf0["anns"]["gt_boxes"][0]
    cv = cf0["anns"]["gt_velocity_3d"][0]
    p_w_c = cl2g[:3, :3] @ np.array(cb[:3]) + cl2g[:3, 3]
    v_w_c = cl2g[:3, :3] @ np.array(cv)
    d_w_c = cl2g[:3, :3] @ np.array([math.cos(cb[6]), math.sin(cb[6]), 0.0])
    h_err_c = abs(math.degrees(math.atan2(math.sin(math.atan2(d_w_c[1], d_w_c[0]) - h_w_old), math.cos(math.atan2(d_w_c[1], d_w_c[0]) - h_w_old))))
    assert float(np.linalg.norm(p_w_c - p_w_old)) < 1e-11
    assert float(np.linalg.norm(v_w_c - v_w_old)) < 1e-11
    assert h_err_c < 1e-10


def test_r3_p0_3_and_p0_4_empty_metrics_and_sim_exception_and_atomic_exception(tmp_path):
    """P0-3 & P0-4: Empty PDM metrics MUST NOT pass verify_valid; sim/atomic exceptions must be caught cleanly."""
    from tools.tool05_attack_vehicle_editor import internal_orchestrator as io_mod

    sc = tmp_path / "orig"
    (sc / "metadata").mkdir(parents=True)
    fp = sc / "metadata" / "frames.json"
    fp.write_text(json.dumps([
        {"timestamp": 0, "ego2global": np.eye(4).tolist(), "anns": {"track_tokens": [], "gt_boxes": [], "gt_names": []}},
        {"timestamp": 500000, "ego2global": [[1, 0, 0, 2], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "anns": {"track_tokens": [], "gt_boxes": [], "gt_names": []}},
    ]))
    exp_dir = tmp_path / "native_exp"
    sim_in = _make_fake_native_export(exp_dir, fp)
    exportable = {"frozen_scene_path": str(sc), "simulation_input": sim_in}

    # P0-3: empty pdm_subscores -> metrics_valid=False -> status=error, verify_valid=False
    with patch("tools.tool06_policy_runner.real.run", return_value={"status": "success", "result": {"pdm_subscores": {}}}):
        v_empty = io_mod._run_lightweight_sim(exportable, target_failure_mode="road_departure")
    assert v_empty["status"] == "error"
    assert v_empty["sim_executed"] is True
    assert v_empty["verify_valid"] is False
    assert v_empty["triggered_failure"] is False

    # P0-4a: run_t06 raises RuntimeError -> caught cleanly, no crash
    with patch("tools.tool06_policy_runner.real.run", side_effect=RuntimeError("simengine crashed")):
        v_exc = io_mod._run_lightweight_sim(exportable, target_failure_mode="road_departure")
    assert v_exc["status"] == "error"
    assert v_exc["sim_executed"] is False
    assert v_exc["verify_valid"] is False
    assert "simengine crashed" in v_exc["error"]

    # P0-4b: run_atomic_t05 raises inside run_autonomous_edit -> caught cleanly, no crash
    class OneTurnLLM:
        def __init__(self): self.t = 0
        def call_functions(self, *, messages, tools):
            self.t += 1
            if self.t == 1:
                return {"message": {"role": "assistant", "tool_calls": [{"id": "e1", "function": {"name": "edit_ego", "arguments": '{"target_speed_mps": 6.0}'}}]}}
            return {"message": {"role": "assistant", "tool_calls": [{"id": "f1", "function": {"name": "finish_edit", "arguments": '{"summary": "abort"}'}}]}}

    with patch("tools.tool05_attack_vehicle_editor.real.run", side_effect=RuntimeError("atomic export boom")),          patch.object(io_mod, "list_deletable_rigid_tracks", return_value=set()):
        out = io_mod.run_autonomous_edit(
            scene_ref={"scene_token": "tok_exc", "frames_path": str(fp)},
            goal_instruction="test exception safety",
            target_failure_mode="road_departure",
            llm_client=OneTurnLLM(),
            runtime_dir=tmp_path / "rt_exc",
        )
    assert out["status"] == "unable_to_complete"
    assert out["candidate_ready_for_t06"] is False
    assert any("atomic export boom" in str(t.get("result", {}).get("error", "")) for t in out["trace"])


def test_r3_p1_1_delete_attack_target_clears_target_track_and_assets(tmp_path):
    """P1-1: Deleting the active added attack vehicle clears target_track=None, resets operation=ego_only,
    and strips it from frames.json, all_scenarios.pkl, and added_vehicle_assets."""
    from common.native_package import read_native_package_metadata
    from tools.tool05_attack_vehicle_editor import internal_orchestrator as io_mod
    from tools.tool06_policy_runner.schemas import Input as Tool06Input

    orig = tmp_path / "orig"
    (orig / "metadata").mkdir(parents=True)
    fp = orig / "metadata" / "frames.json"
    base_frames = [
        {"timestamp": i * 500000, "ego2global": [[1, 0, 0, i * 2.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], "lidar2ego": np.eye(4).tolist(), "anns": {"track_tokens": ["bg_1"], "gt_boxes": [[10, 0, 0.5, 4.5, 2, 1.5, 0]], "gt_velocity_3d": [[1, 0, 0]], "gt_names": ["vehicle"], "instance_tokens": ["i1"]}}
        for i in range(4)
    ]
    fp.write_text(json.dumps(base_frames))
    atk_tid = "atk_target_99"

    def fake_t05(inp):
        out_sc = tmp_path / "atk_sc"
        (out_sc / "metadata").mkdir(parents=True, exist_ok=True)
        frs = json.loads(fp.read_text())
        for fr in frs:
            fr["anns"]["track_tokens"].append(atk_tid)
            fr["anns"]["gt_boxes"].append([14, -2, 0.5, 4.5, 2, 1.5, 0])
            fr["anns"]["gt_velocity_3d"].append([1, 0, 0])
            fr["anns"]["gt_names"].append("vehicle")
            fr["anns"]["instance_tokens"].append("iatk")
        (out_sc / "metadata" / "frames.json").write_text(json.dumps(frs))
        added_meta = [{"track_id": atk_tid, "render_token": f"rigid_object_{atk_tid}"}]
        sim_in = _make_fake_native_export(tmp_path / "native_atk", out_sc / "metadata" / "frames.json", added_vehicle_assets=added_meta)
        return {
            "status": "success",
            "result": {
                "status": "completed",
                "operation": "add_attack",
                "target_track": atk_tid,
                "frozen_scene_path": str(out_sc),
                "simulation_input": sim_in,
                "native_export": {"added_vehicle_assets": added_meta},
            },
        }

    turns = [
        ("add_attack_vehicle", {"attack_maneuver": "moving", "attack_instruction": "a"}),
        ("delete_vehicles", {"track_ids": [atk_tid]}),
        ("finish_edit", {"summary": "deleted attack"}),
    ]

    class SeqLLM:
        def __init__(self): self.i = 0
        def call_functions(self, *, messages, tools):
            fn, args = turns[self.i]; self.i += 1
            return {"message": {"role": "assistant", "tool_calls": [{"id": f"c{self.i}", "function": {"name": fn, "arguments": json.dumps(args)}}]}}

    with patch("tools.tool05_attack_vehicle_editor.real.run", side_effect=fake_t05),          patch("common.vehicle_deletion.list_deletable_rigid_tracks", return_value={atk_tid}),          patch.object(io_mod, "list_deletable_rigid_tracks", return_value={atk_tid}):
        out = io_mod.run_autonomous_edit(
            scene_ref={"scene_token": "tok_del_atk", "frames_path": str(fp)},
            goal_instruction="add then delete attack",
            ego_reference_frames_path=str(fp),
            target_failure_mode="road_departure",
            llm_client=SeqLLM(),
            runtime_dir=tmp_path / "rt",
        )

    assert out["status"] == "completed" and out["candidate_ready_for_t06"] is True
    assert out["target_track"] is None
    res = out["result"]
    assert res["target_track"] is None
    assert res["operation"] == "ego_only"
    t06_in = Tool06Input.model_validate({"attack_result": res})
    assert t06_in.collision_target_track is None
    pkg = read_native_package_metadata(t06_in.scenario_data_folder_path, t06_in.scenario_pkl_file_name)
    assert atk_tid not in pkg["object_tracks"]
    assert pkg["added_vehicle_assets"] == []


def test_r3_p1_3_expired_owner_post_takeover_cannot_commit(tmp_path):
    """P1-3: Once owner A's lease expires and owner B takes over (still active, committed, or released),
    expired owner A must be rejected on commit."""
    import time
    from common.scene_pool import claim_scene_token, release_scene_claims, record_used_scene_token

    pool = tmp_path / "pool.json"
    tok = "a" * 16
    ok_a, _ = claim_scene_token(pool, tok, owner_pid=os.getpid(), run_id="run_A", host="host1", ttl_s=0.05)
    assert ok_a
    lease_a = json.loads(pool.read_text())["active_claims"][tok]["lease_id"]
    time.sleep(0.08)

    # Worker B takes over expired lease
    ok_b, _ = claim_scene_token(pool, tok, owner_pid=os.getpid(), run_id="run_B", host="host2", ttl_s=60.0)
    assert ok_b
    lease_b = json.loads(pool.read_text())["active_claims"][tok]["lease_id"]
    assert lease_b != lease_a

    # 1) While B holds active claim -> A cannot commit
    with pytest.raises(RuntimeError, match="actively claimed"):
        record_used_scene_token(pool, tok, owner_pid=os.getpid(), run_id="run_A", host="host1")

    # 2) B commits with its lease -> A STILL cannot double-commit afterwards (even without run_dir/source_token!)
    record_used_scene_token(pool, tok, owner_pid=os.getpid(), run_id="run_B", host="host2", expected_lease_id=lease_b)
    with pytest.raises(RuntimeError, match="already committed"):
        record_used_scene_token(pool, tok, owner_pid=os.getpid(), run_id="run_A", host="host1")

    # 3) Separate token: A expires, B takes over & releases without committing -> A with expected_lease_id or require_claim is rejected
    tok2 = "b" * 16
    ok_a2, _ = claim_scene_token(pool, tok2, owner_pid=os.getpid(), run_id="run_A2", host="host1", ttl_s=0.05)
    assert ok_a2
    lease_a2 = json.loads(pool.read_text())["active_claims"][tok2]["lease_id"]
    time.sleep(0.08)
    ok_b2, _ = claim_scene_token(pool, tok2, owner_pid=os.getpid(), run_id="run_B2", host="host2", ttl_s=60.0)
    assert ok_b2
    release_scene_claims(pool, owner_pid=os.getpid(), run_id="run_B2", host="host2")
    with pytest.raises(RuntimeError, match="expired, missing, or taken over"):
        record_used_scene_token(pool, tok2, owner_pid=os.getpid(), run_id="run_A2", host="host1", expected_lease_id=lease_a2)
    with pytest.raises(RuntimeError, match="active claim missing or expired"):
        record_used_scene_token(pool, tok2, owner_pid=os.getpid(), run_id="run_A2", host="host1", require_claim=True)


def test_r3_p1_4_and_p1_5_checkpoint_content_hash_and_locked_batch_init(tmp_path):
    """P1-4 & P1-5: Replacing checkpoint bytes at the same path raises ValueError;
    _load_and_init_state atomically merges without dropping concurrent results."""
    import scripts.run_batch_generation as rbg

    ckpt = tmp_path / "model.pth"
    ckpt.write_bytes(b"CHECKPOINT_V1_BYTES_0001")
    state_path = tmp_path / "batch_state.json"

    st1 = rbg._load_and_init_state(
        state_path,
        ["tok_1"],
        simulation="closed_loop",
        pdm_threshold=0.5,
        tool05_timeout_s=480,
        pool_file=tmp_path / "pool.json",
        policy_checkpoint=ckpt,
        dry_run=False,
    )
    assert st1["policy_checkpoint"]["sha256"]

    # Simulate a concurrent worker updating batch_state under flock on tok_1
    with rbg._state_file_lock(state_path):
        cur = json.loads(state_path.read_text(encoding="utf-8"))
        cur["items"]["tok_1"]["round1"] = {"bucket": "class_1_success", "pdm_score": 0.0}
        state_path.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")

    # Re-initializing with an additional token tok_2 preserves tok_1's round1 result
    st2 = rbg._load_and_init_state(
        state_path,
        ["tok_1", "tok_2"],
        simulation="closed_loop",
        pdm_threshold=0.5,
        tool05_timeout_s=480,
        pool_file=tmp_path / "pool.json",
        policy_checkpoint=ckpt,
        dry_run=False,
    )
    assert st2["items"]["tok_1"]["round1"]["bucket"] == "class_1_success"
    assert "tok_2" in st2["items"]

    # Overwrite checkpoint at the EXACT SAME PATH with same byte length -> must be detected via SHA-256!
    ckpt.write_bytes(b"CHECKPOINT_V2_BYTES_9999")
    with pytest.raises(ValueError, match="checkpoint"):
        rbg._load_and_init_state(
            state_path,
            ["tok_1"],
            simulation="closed_loop",
            pdm_threshold=0.5,
            tool05_timeout_s=480,
            pool_file=tmp_path / "pool.json",
            policy_checkpoint=ckpt,
            dry_run=False,
        )


def test_r3_p1_6_tool03_deduplicates_per_scene_under_filter(tmp_path):
    """P1-6: With 10 high-scoring chunks from 1 scene + 3 other scenes, filtered search returns 4 distinct scenes."""
    from mcp_servers.sentry_video_search.core import service as core_svc
    from mcp_servers.sentry_video_search.core.config import SearchConfig

    (tmp_path / ".sentrysearch" / "db").mkdir(parents=True)
    all_items = [
        ({"source_file": "/data/same_scene.mp4", "start_time": float(i), "end_time": float(i + 5)}, 0.01 + i * 0.001)
        for i in range(10)
    ] + [
        ({"source_file": f"/data/scene_{k}.mp4", "start_time": 0.0, "end_time": 5.0}, 0.20 + k * 0.01)
        for k in (1, 2, 3)
    ]
    embed_calls = []

    class FakeEmbedder:
        def embed_query(self, q):
            embed_calls.append(q)
            return [0.1, 0.2]

    class FakeCollection:
        def count(self): return len(all_items)
        def query(self, *, query_embeddings, n_results, include, where=None):
            sl = all_items[:n_results]
            return {"metadatas": [[m for m, _ in sl]], "distances": [[d for _, d in sl]]}

    class FakeStore:
        def __init__(self, *a, **kw): self.collection = FakeCollection()

    cfg = SearchConfig(runtime_home=tmp_path, search_results=4)
    with patch("mcp_servers.sentry_video_search.core.vendor.sentrysearch.embedder.get_embedder", return_value=FakeEmbedder()),          patch("mcp_servers.sentry_video_search.core.vendor.sentrysearch.embedder.reset_embedder"), patch("mcp_servers.sentry_video_search.core.vendor.sentrysearch.store.SentryStore", FakeStore):
        hits = core_svc._search_index(
            "highway cut-in",
            cfg,
            source_filter=lambda sf: sf in {"/data/same_scene.mp4", "/data/scene_1.mp4", "/data/scene_2.mp4", "/data/scene_3.mp4"},
        )
    assert len(embed_calls) == 1
    assert len(hits) == 4
    assert len({h["source_file"] for h in hits}) == 4


def test_r3_p2_1_p2_2_p2_3_honest_route_lidar_to_ego_and_protocol_guards(tmp_path):
    """P2-1, P2-2, P2-3: executed_route never fakes requested route; _summarize_scene_vehicles applies
    non-identity lidar2ego; _normalize_turn_tool_calls avoids dup-suffix collision; budget handles None."""
    from tools.tool05_attack_vehicle_editor import internal_orchestrator as io_mod
    from mcp_servers.scene_editing.core.adversarial.business_outcome import _classify_budget_exhaustion

    # P2-2: Non-identity lidar2ego (90 deg yaw + translation [1.5, 0.5, 1.7])
    fp = tmp_path / "frames_l2e.json"
    l2e = [
        [0.0, -1.0, 0.0, 1.5],
        [1.0,  0.0, 0.0, 0.5],
        [0.0,  0.0, 1.0, 1.7],
        [0.0,  0.0, 0.0, 1.0],
    ]
    # Box at lidar [2.0, -4.0, 0.0] -> ego = [0*2 - 1*(-4) + 1.5, 1*2 + 0*(-4) + 0.5] = [5.5, 2.5]
    fp.write_text(json.dumps([{
        "timestamp": 0,
        "ego2global": np.eye(4).tolist(),
        "lidar2ego": l2e,
        "anns": {
            "track_tokens": ["v_rot"],
            "gt_boxes": [[2.0, -4.0, 0.0, 4.5, 2.0, 1.5, 0.0]],
            "gt_names": ["vehicle"],
        },
    }]))
    vehs = io_mod._summarize_scene_vehicles(fp, {"v_rot"})
    assert len(vehs) == 1
    assert abs(vehs[0]["lon_m"] - 5.5) < 1e-2
    assert abs(vehs[0]["lat_m"] - 2.5) < 1e-2

    # P2-1: _summarize_ego_history_egoup reports explicit chord speed semantics & returns None on bad path
    assert io_mod._summarize_ego_history_egoup(tmp_path / "missing.json", tmp_path / "missing.json") is None
    fp2 = tmp_path / "frames_spd.json"
    fp2.write_text(json.dumps([
        {"timestamp": 0, "ego2global": [[1, 0, 0, 0.0], [0, 1, 0, 0.0], [0, 0, 1, 0.0], [0, 0, 0, 1]]},
        {"timestamp": 500000, "ego2global": [[1, 0, 0, 3.0], [0, 1, 0, 0.0], [0, 0, 1, 0.0], [0, 0, 0, 1]]},
        {"timestamp": 1000000, "ego2global": [[1, 0, 0, 7.0], [0, 1, 0, 0.0], [0, 0, 1, 0.0], [0, 0, 0, 1]]},
    ]))
    rt_sum = io_mod._summarize_ego_history_egoup(fp2, fp2)
    assert rt_sum is not None
    assert rt_sum["speed_definition"] == "rear_axle_frame_interval_chord_mps"
    assert abs(rt_sum["start_interval_speed_mps"] - 6.0) < 1e-2
    assert abs(rt_sum["end_interval_speed_mps"] - 8.0) < 1e-2

    # P2-3a: Collision-free tool_call_id normalization even with adversarial ["a", "a", "a__dup2", ""]
    seen = set()
    n1 = io_mod._normalize_turn_tool_calls(
        [
            {"id": "a", "function": {"name": "edit_ego", "arguments": "{}"}},
            {"id": "a", "function": {"name": "edit_ego", "arguments": "{}"}},
            {"id": "a__dup2", "function": {"name": "edit_ego", "arguments": "{}"}},
            {"id": "", "function": {"name": "edit_ego", "arguments": "{}"}},
        ],
        step=1,
        session_seen_ids=seen,
    )
    n2 = io_mod._normalize_turn_tool_calls(
        [{"id": "a", "function": {"name": "edit_ego", "arguments": "{}"}}],
        step=2,
        session_seen_ids=seen,
    )
    all_ids = [x["id"] for x in n1 + n2]
    assert len(all_ids) == len(set(all_ids)) == 5

    # P2-3b: _classify_budget_exhaustion handles None budget values & non-dict detail safely
    ex1, sc1 = _classify_budget_exhaustion("other", {"api_budget": {"requests_remaining": None, "api_seconds_remaining": 10}}, qualified=False)
    assert ex1 is False and sc1 is None
    ex2, sc2 = _classify_budget_exhaustion("other", "not_a_dict", qualified=False)
    assert ex2 is False and sc2 is None

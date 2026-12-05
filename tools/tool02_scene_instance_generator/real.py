"""Tool 02: pure deterministic validation & persistence for Main-Agent-authored minimal failure script."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from mcp_servers.runtime import write_json
from .schemas import Input, Output

RECORDS_ROOT = Path(__file__).resolve().parents[2] / "logs" / "tool02_scene_instance_generator"


def execute(input_data: dict, *, mock_result=None) -> dict:
    data = Input.model_validate({k: v for k, v in input_data.items() if k != "_llm_client"})
    kinematics = data.failure_analysis["kinematics"]
    other_size = (kinematics.get("other") or {}).get("size_m")

    enriched = []
    for item in data.candidates:
        cand = item.model_dump()
        if cand["asset_requirement"] is not None:
            size = [float(x) for x in other_size] if isinstance(other_size, list) and len(other_size) == 3 else [4.432, 2.033, 1.637]
            cand["asset_requirement"] = {"vehicle_class": cand["asset_requirement"]["vehicle_class"], "size_m": size}
        enriched.append(cand)

    output = Output.model_validate({
        "target_scene": data.target_scene,
        "failure_context": {
            "outcome": data.failure_analysis["failure"]["outcome"],
            "failure_driver": data.failure_driver,
            "map_context": data.map_context,
        },
        "kinematics": dict(kinematics),
        "source_bev_image": (data.failure_analysis.get("source") or {}).get("bev_image"),
        "candidates": enriched,
    })

    run_dir = RECORDS_ROOT / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "input.json", data.model_dump(mode="json"))
    result = {
        "status": "success",
        "tool": "scene_instance_generator",
        "result": output.model_dump(),
        "meta": {"mode": "deterministic", "record_dir": str(run_dir)},
    }
    write_json(run_dir / "output.json", result)
    return result


def run(input_data: dict) -> dict:
    return execute(input_data)

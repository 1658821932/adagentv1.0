import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ADV_DIR = Path(__file__).resolve().parents[1] / "core" / "adversarial"
if str(ADV_DIR) not in sys.path:
    sys.path.insert(0, str(ADV_DIR))

from initial_pose_edit import adjusted_seed, search_specs


def _make_editor(operation: str = "edit_existing", yaw0: float = math.pi):
    times = np.linspace(0.0, 7.5, 16)
    vx, vy = 5.0 * math.cos(yaw0), 5.0 * math.sin(yaw0)
    seed_xy = np.column_stack([50.0 + vx * times, 3.5 + vy * times])
    seed_yaw = np.full_like(times, yaw0)
    ego = np.column_stack([4.0 * times, np.zeros_like(times)])
    ego_yaw = np.zeros_like(times)
    return SimpleNamespace(
        times=times,
        seed_xy=seed_xy,
        seed_yaw=seed_yaw,
        ego=ego,
        ego_yaw=ego_yaw,
        target={"operation": operation, "track_id": "trk1", "size_m": [4.5, 2.0, 1.5]},
        constraints={"event_window_s": [3.0, 7.5]},
    )


def test_edit_existing_allows_native_lane_longitudinal_shift() -> None:
    editor = _make_editor("edit_existing", yaw0=math.pi)
    parent = {"xy": editor.seed_xy}
    # Shift +12m along vehicle's own heading (yaw=pi => dx=-12, dy=0) with 0.5m lateral nudge
    adj_xy, adj_yaw, rec = adjusted_seed(
        editor, parent,
        {"position_offset_m": {"forward_m": -12.0, "left_m": 0.5}, "yaw_mode": "preserve"},
    )
    assert abs(adj_xy[0, 0] - 38.0) < 1e-6
    assert abs(adj_xy[0, 1] - 4.0) < 1e-6
    assert abs(adj_yaw[0] - math.pi) < 1e-6
    assert rec["yaw_change_rad"] == 0.0


def test_edit_existing_rejects_cross_lane_shift_and_large_yaw_flip() -> None:
    editor = _make_editor("edit_existing", yaw0=math.pi)
    parent = {"xy": editor.seed_xy}
    # 8m cross-lane lateral jump must be rejected
    with pytest.raises(ValueError, match="lateral shift"):
        adjusted_seed(
            editor, parent,
            {"position_offset_m": {"forward_m": 0.0, "left_m": -8.0}, "yaw_mode": "preserve"},
        )
    # 45 deg yaw change must be rejected (> 20 deg bound)
    with pytest.raises(ValueError, match="yaw change"):
        adjusted_seed(
            editor, parent,
            {"position_offset_m": {"forward_m": 0.0, "left_m": 0.0}, "yaw_mode": "offset", "yaw_offset_rad": math.radians(45.0)},
        )


def test_edit_existing_search_specs_stay_within_native_lane() -> None:
    editor = _make_editor("edit_existing", yaw0=math.pi / 4.0)
    parent = {"xy": editor.seed_xy}
    specs = search_specs({"parent_candidate_id": "seed_000"}, editor=editor, parent=parent)
    assert len(specs) >= 2
    fwd = np.array([math.cos(math.pi / 4.0), math.sin(math.pi / 4.0)])
    lat = np.array([-math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)])
    for sp in specs:
        if sp is None:
            continue
        vec = np.array([sp["position_offset_m"]["forward_m"], sp["position_offset_m"]["left_m"]])
        assert abs(float(vec @ lat)) <= 1.5 + 1e-6
        assert abs(float(vec @ fwd)) <= 15.0 + 1e-6

"""Tests for WorldEngine-aligned normal-scene fail_mask and expert trajectory loss.imi."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from tools.tool08_policy_trainer.schemas import Input

try:
    import numpy as np
    import mmcv as _mmcv  # noqa: F401
    _HAS_ALGENGINE_DEPS = True
except ImportError:
    np = None
    _HAS_ALGENGINE_DEPS = False

ADAPTER_DIR = Path(__file__).resolve().parents[1] / "mcp_servers/worldengine/adapter"
if str(ADAPTER_DIR) not in sys.path:
    sys.path.insert(0, str(ADAPTER_DIR))


class TestRlftNormImiSchema(unittest.TestCase):
    def test_normal_token_file_allowed_in_rlft_rejected_in_ilft(self):
        rl = Input.model_validate(
            dict(
                training_mode="rlft",
                base_checkpoint="/weights/base.pth",
                training_data=dict(
                    rollout_dir="/rollout",
                    token_file="/tokens.yaml",
                    vocab_path="/vocab.npy",
                    normal_token_file="/normal_tokens.txt",
                ),
            )
        )
        self.assertEqual(rl.training_data.normal_token_file, "/normal_tokens.txt")

        with self.assertRaises(ValidationError):
            Input.model_validate(
                dict(
                    training_mode="ilft",
                    base_checkpoint="/weights/base.pth",
                    training_data=dict(
                        ann_file="/ann.pkl",
                        token_file="/tokens.yaml",
                        normal_token_file="/normal_tokens.txt",
                    ),
                )
            )


@unittest.skipUnless(_HAS_ALGENGINE_DEPS, "requires AlgEngine numpy+mmcv environment")
class TestPrepareTrainingNormImi(unittest.TestCase):
    def test_load_normal_scene_keys_yaml_and_plain_text(self):
        import prepare_training as pt

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            y = t / "norm.yaml"
            y.write_text("tokens:\n  - abcdef0123456789\n  - 2021.05.12_veh-35-fedcba9876543210\n", encoding="utf-8")
            self.assertEqual(
                pt.load_normal_scene_keys(y),
                {"abcdef0123456789", "2021.05.12_veh-35-fedcba9876543210"},
            )

            txt = t / "norm.txt"
            txt.write_text("# comment\n2021.05.12_veh-35-1111222233334444\n\n5555666677778888\n", encoding="utf-8")
            self.assertEqual(
                pt.load_normal_scene_keys(txt),
                {"2021.05.12_veh-35-1111222233334444", "5555666677778888"},
            )

            empty = t / "empty.txt"
            empty.write_text("# only comment\n\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pt.load_normal_scene_keys(empty)

    def test_populate_expert_future_rotates_target_traj_into_lidar_frame(self):
        import prepare_training as pt

        yaw = math.pi / 2.0
        l2g = np.eye(4, dtype=np.float64)
        l2g[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        l2g[:2, 3] = [100.0, 200.0]

        tt_world = np.column_stack([np.zeros(8), np.arange(1, 9, dtype=np.float64) * 2.0])
        info = {
            "lidar2global": l2g,
            "ego2global": l2g.copy(),
            "gt_fut_bbox_sdc_mask": np.zeros((1, 8, 1), dtype=bool),
        }
        ok = pt.populate_expert_future_from_target_traj(info, {"target_traj_rear": tt_world, "target_traj": tt_world + 99.0})
        self.assertTrue(ok)
        self.assertEqual(info["gt_fut_bbox_sdc_lidar"].shape, (1, 8, 9))
        self.assertEqual(info["gt_fut_bbox_sdc_lidar"].dtype, np.float32)
        self.assertEqual(info["gt_fut_bbox_sdc_mask"].shape, (1, 8, 1))
        self.assertTrue(bool(info["gt_fut_bbox_sdc_mask"].all()))
        expected_lidar_xy = np.column_stack([np.arange(1, 9, dtype=np.float32) * 2.0, np.zeros(8, dtype=np.float32)])
        np.testing.assert_allclose(info["gt_fut_bbox_sdc_lidar"][0, :, :2], expected_lidar_xy, atol=1e-5)
        np.testing.assert_allclose(info["gt_fut_bbox_sdc_global"][0, :, :2], tt_world + np.array([[100.0, 200.0]]), atol=1e-5)

        bad_info = {
            "lidar2global": l2g,
            "ego2global": l2g.copy(),
            "gt_fut_bbox_sdc_mask": np.zeros((1, 8, 1), dtype=bool),
        }
        self.assertFalse(pt.populate_expert_future_from_target_traj(bad_info, {"target_traj_rear": tt_world[:4]}))
        self.assertFalse(bool(bad_info["gt_fut_bbox_sdc_mask"].any()))
        # Legacy center-only target_traj without target_traj_rear must not silently fall back
        self.assertFalse(pt.populate_expert_future_from_target_traj(bad_info, {"target_traj": tt_world}))
        self.assertFalse(bool(bad_info["gt_fut_bbox_sdc_mask"].any()))


if __name__ == "__main__":
    unittest.main()

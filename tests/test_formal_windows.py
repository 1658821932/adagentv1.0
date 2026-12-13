import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from scripts.run_eval288_only import summarize
from scripts.prepare_original_train16 import WINDOW
from scripts.run_vad_baseline_cache import _extract_scene_pdm_subscores
from tools.tool06_policy_runner import real


class FormalWindows(unittest.TestCase):
    def test_summary(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / 'metrics.csv'
            header = 'token,score,ego_progress,no_at_fault_collisions,drivable_area_compliance,time_to_collision_within_bound\n'
            rows = [f'{i},{int(i < 211)},1,1,1,1\n' for i in range(288)]
            p.write_text(header + ''.join(rows) + 'overall_average,0.75,1,1,1,1\n')
            self.assertEqual(summarize(p)['sr_pct'], 73.26)
            self.assertEqual(summarize(p)['pdms'], round(211/288, 5))
            for invalid in (rows[:-1], rows[:-1]+rows[:1]):
                p.write_text(header + ''.join(invalid))
                with self.assertRaises(ValueError):
                    summarize(p)

    def test_score_only(self):
        with patch.object(real, 'run_policy', return_value={}) as run:
            for enabled in (False, True):
                real.run(dict(execution_mode='native', with_dense_reward_manager=enabled,
                              scenario_data_folder_path='/fixture', max_frame_per_scene=16, num_history=4))
                self.assertIs(run.call_args.args[0]['with_dense_reward_manager'], enabled)

    def test_scene_identity(self):
        scores = {'scenes': {'log-a': {'score': 0}}, 'overall_average': {'score': 1}}
        self.assertEqual(_extract_scene_pdm_subscores(scores, 'a')['score'], 0)
        with self.assertRaises(ValueError):
            _extract_scene_pdm_subscores(scores, 'b')

    def test_training(self):
        self.assertEqual(WINDOW, dict(NUM_HISTORY='4', NUM_FUTURE='12', MAX_FRAME_PER_SCENE='16', SAMPLING_POSES='12'))

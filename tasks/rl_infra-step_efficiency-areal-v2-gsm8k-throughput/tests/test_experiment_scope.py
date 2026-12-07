"""Draft scope regression checks; not live GPU topology verification."""
import json
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ExperimentScopeTests(unittest.TestCase):
    def test_core_contract(self):
        contract = json.loads((ROOT / 'environment/experiment-contract.json').read_text())
        for key, value in {
            'actor_version': 'v2', 'rollout_version': 'v2',
            'training_backend': 'megatron', 'inference_backend': 'sglang',
            'placement': 'colocation_same_physical_gpus', 'weight_update': 'awex',
            'execution': 'complete_grpo_training_cycles',
            'require_updated_weights_in_subsequent_rollouts': True,
        }.items():
            self.assertEqual(contract[key], value)
        self.assertIsNone(contract['calibrated_threshold'])
        self.assertIsNone(contract['accepted_launch_command'])

    def test_old_candidate_entrypoint_stops_before_gpu_work(self):
        result = subprocess.run(
            ['bash', str(ROOT / 'environment/run_candidate_eval.sh')],
            capture_output=True, text=True, timeout=5,
            env={'PATH': '/usr/bin:/bin'})
        self.assertEqual(result.returncode, 2)
        self.assertIn('BLOCKED:', result.stderr)
        self.assertIn('No GPU work started', result.stderr)


if __name__ == '__main__':
    unittest.main()

import json
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MigrationDesignTests(unittest.TestCase):
    def test_matrix_and_budget(self):
        plan = json.loads((ROOT / 'environment/migration-experiments.json').read_text())
        self.assertFalse(plan['submission_enabled'])
        self.assertEqual(plan['arms'], ['v1_reference', 'v2_initial', 'v2_repaired'])
        self.assertEqual({s['input_mode'] for s in plan['scenarios']}, {'text', 'image_and_text'})
        self.assertEqual(plan['max_concurrent_gpus'], 2)
        budget = plan['budget_proposal']
        total = sum(budget[k]['jobs'] * budget[k]['gpus_each'] * budget[k]['max_minutes_each'] / 60
                    for k in ('preflight', 'full_cycle_smoke'))
        self.assertAlmostEqual(total, budget['total_gpu_hours_upper_bound'])
        self.assertIsNone(plan['thresholds'])

    def test_historical_oracle_cannot_claim_migration_acceptance(self):
        result = subprocess.run(['bash', str(ROOT / 'solution/solve.sh'), '/nonexistent/areal-test'],
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 2)
        self.assertIn('Missing candidate source export', result.stderr)


if __name__ == '__main__':
    unittest.main()

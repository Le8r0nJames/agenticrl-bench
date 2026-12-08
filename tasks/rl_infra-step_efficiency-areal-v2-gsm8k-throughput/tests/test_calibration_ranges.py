import unittest
from calibration_ranges import summarize


class CalibrationTests(unittest.TestCase):
    def test_overlap_in_one_scenario_not_masked(self):
        rows = [dict(run_id=f'{s}-{a}-{n}', scenario=s, arm=a,
                     rollout_seconds=(3 if s == 'gsm8k' and a == 'initial' else 1),
                     step_seconds=5)
                for s in ('gsm8k','geometry3k') for a in ('v1','initial','repaired')
                for n in range(2)]
        report = summarize(rows)
        self.assertTrue(report['gsm8k']['rollout_seconds']['strictly_separated_in_observed_runs'])
        self.assertFalse(report['geometry3k']['rollout_seconds']['strictly_separated_in_observed_runs'])
        self.assertFalse(report['gsm8k']['step_seconds']['strictly_separated_in_observed_runs'])
        for invalid in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                summarize(invalid)

import unittest
from profile_exports import profile


class ProfileTests(unittest.TestCase):
    def test_incomplete_arm_remains_ineligible(self):
        summary = dict(task_ids=[0], samples_expected=2, groups_rejected=0,
                       phase='measured', seconds=1)
        rows = [dict(task_id=0, sample_idx=0, reward=1., version_rle=[[0, 10]])]
        result = profile(summary, rows)
        self.assertFalse(result['performance_eligible'])
        self.assertEqual(result['groups_with_wrong_row_count'],
                         [dict(task_id=0, expected=2, actual=1)])
        self.assertEqual(result['exported_reward_mean'], 1.)
        self.assertEqual(result['token_length_p95'], 10)

    def test_duplicate_does_not_pass_via_correct_count(self):
        summary = dict(task_ids=[0], samples_expected=2, groups_rejected=0,
                       phase='measured', seconds=1)
        row = dict(task_id=0, sample_idx=0, reward=1., version_rle=[[0, 10]])
        result = profile(summary, [row, row])
        self.assertFalse(result['performance_eligible'])
        self.assertEqual(result['coverage']['duplicates'], 1)


if __name__ == '__main__':
    unittest.main()

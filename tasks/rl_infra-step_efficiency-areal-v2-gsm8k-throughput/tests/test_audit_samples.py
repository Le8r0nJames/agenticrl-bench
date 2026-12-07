import unittest
from audit_samples import audit, validate_phase_partition


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.summary = dict(task_ids=[100, 101], samples_expected=4, groups_rejected=0)
        self.rows = [dict(task_id=t, sample_idx=i, reward=1.0, version_rle=[[0, 10]])
                     for t in [100, 101] for i in range(2)]

    def test_complete(self):
        r = audit(self.summary, self.rows)
        self.assertTrue(r['coverage_pass'])
        self.assertEqual(r['output_tokens'], 40)

    def test_partial_groups_rejected(self):
        self.assertFalse(audit(self.summary, self.rows[:-1])['coverage_pass'])

    def test_duplicate_cannot_replace_missing(self):
        r = audit(self.summary, self.rows[:-1] + self.rows[:1])
        self.assertFalse(r['coverage_pass'])
        self.assertEqual((r['missing'], r['duplicates']), (1, 1))

    def test_missing_reward(self):
        self.rows[0]['reward'] = None
        self.assertFalse(audit(self.summary, self.rows)['coverage_pass'])

    def test_empty_output(self):
        for row in self.rows:
            row['version_rle'] = [[0, 0]]
        self.assertFalse(audit(self.summary, self.rows)['coverage_pass'])

    def test_one_empty_output_cannot_hide_in_positive_total(self):
        self.rows[0]['version_rle'] = []
        result = audit(self.summary, self.rows)
        self.assertEqual(result['output_tokens'], 30)
        self.assertEqual(result['empty_outputs'], 1)
        self.assertFalse(result['coverage_pass'])

    def test_boolean_reward_is_not_a_score(self):
        self.rows[0]['reward'] = True
        self.assertFalse(audit(self.summary, self.rows)['coverage_pass'])

    def test_boolean_token_count_is_invalid(self):
        self.rows[0]['version_rle'] = [[0, True]]
        self.assertFalse(audit(self.summary, self.rows)['coverage_pass'])

    def test_zero_expected_work_is_invalid(self):
        self.summary['samples_expected'] = 0
        with self.assertRaises(ValueError):
            audit(self.summary, [])

    def test_boolean_sample_index_rejected(self):
        self.rows[0]['sample_idx'] = False
        with self.assertRaises(ValueError):
            audit(self.summary, self.rows)

    def test_partition_rejects_unknown_export(self):
        phases = [dict(phase='warmup', task_ids=[100]),
                  dict(phase='measured', task_ids=[101])]
        validate_phase_partition(phases, self.rows)
        with self.assertRaises(ValueError):
            validate_phase_partition(phases, self.rows + [dict(task_id=999)])

    def test_partition_rejects_reused_phase_ids(self):
        with self.assertRaises(ValueError):
            validate_phase_partition([dict(phase='warmup', task_ids=[100]),
                                      dict(phase='measured', task_ids=[100])], [])


if __name__ == '__main__':
    unittest.main()

import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('work_receipt', Path(__file__).with_name('verify_work_receipt.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class WorkReceiptTests(unittest.TestCase):
    def setUp(self):
        self.expected = [dict(sample_id='m:0:0', phase='measured', prompt_token_ids=[1, 2],
                              sampling={'max_completion_tokens': 4, 'temperature': 0.6}, answer=42)]
        self.backend = [dict(sample_id='m:0:0', phase='measured', prompt_token_ids=[1, 2],
                             sampling={'max_completion_tokens': 4, 'temperature': 0.6},
                             output_token_ids=[3, 4], submitted_at=11., completed_at=12.)]
        self.exports = [dict(sample_id='m:0:0', token_ids=[1, 2, 3, 4],
                             loss_mask=[0, 0, 1, 1], reward=1.)]

    def verify(self):
        return module.verify_work(self.expected, self.backend, self.exports,
                                  phase='measured', start=10., end=13., score=lambda *_: 1.)

    def test_valid_work_is_not_a_performance_or_provenance_pass(self):
        result = self.verify()
        self.assertEqual(result['samples'], 1)
        self.assertEqual(result['output_tokens'], 2)
        self.assertTrue(result['work_preserved'])
        self.assertFalse(result['provenance_verified'])
        self.assertFalse(result['training_updates_verified'])
        self.assertIsNone(result['performance_pass'])

    def test_less_work_and_duplicates_rejected(self):
        for field in ('backend', 'exports'):
            original = copy.deepcopy(getattr(self, field))
            for rows in ([], original * 2, [dict(original[0], sample_id='other')]):
                with self.subTest(field=field, rows=len(rows)):
                    setattr(self, field, rows)
                    with self.assertRaises(module.InvalidReceipt):
                        self.verify()
            setattr(self, field, original)

    def test_modified_requests_or_phase_replay_rejected(self):
        for changes in ({'prompt_token_ids': [9]}, {'phase': 'warmup'},
                        {'sampling': {'max_completion_tokens': 2, 'temperature': 0.6}},
                        {'submitted_at': 9.}, {'completed_at': 14.},
                        {'completed_at': float('nan')}, {'output_token_ids': []}):
            original = self.backend[0]
            with self.subTest(changes=changes):
                self.backend[0] = dict(original, **changes)
                with self.assertRaises(module.InvalidReceipt):
                    self.verify()
            self.backend[0] = original

    def test_fabricated_results_masks_rewards_rejected(self):
        for changes in ({'token_ids': [1, 2, 3]}, {'loss_mask': [0, 0, 1, 0]},
                        {'loss_mask': [False, False, True, True]}, {'reward': 0.},
                        {'reward': float('nan')}):
            original = self.exports[0]
            with self.subTest(changes=changes):
                self.exports[0] = dict(original, **changes)
                with self.assertRaises(module.InvalidReceipt):
                    self.verify()
            self.exports[0] = original

    def test_zero_work_cannot_pass(self):
        self.expected = self.backend = self.exports = []
        with self.assertRaises(module.InvalidReceipt):
            self.verify()


if __name__ == '__main__':
    unittest.main()

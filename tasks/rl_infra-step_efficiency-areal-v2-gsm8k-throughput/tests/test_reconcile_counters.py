import unittest

from reconcile_counters import reconcile


class ReconcileTests(unittest.TestCase):
    def result(self, requests, tokens=100):
        return reconcile(dict(expected=8, actual=7, output_tokens=100, coverage_pass=False),
                         {'deltas': {'sglang:num_requests_total': requests,
                                     'sglang:generation_tokens_total': tokens}})

    def test_missing_work_not_only_missing_export(self):
        result = self.result(7)
        self.assertEqual(result['expected_minus_backend_requests'], 1)
        self.assertEqual(result['backend_minus_exported_samples'], 0)
        self.assertFalse(result['request_identity_verified'])
        self.assertFalse(result['export_coverage_pass'])

    def test_backend_has_more_work_than_exports(self):
        result = self.result(8, 110)
        self.assertEqual(result['backend_minus_exported_samples'], 1)
        self.assertEqual(result['backend_minus_exported_tokens'], 10)
        self.assertFalse(result['causal_localization_verified'])

    def test_retries_not_clamped_to_expected(self):
        self.assertEqual(self.result(9)['expected_minus_backend_requests'], -1)


if __name__ == '__main__':
    unittest.main()

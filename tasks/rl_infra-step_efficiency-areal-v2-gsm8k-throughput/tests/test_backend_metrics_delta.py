import unittest
from backend_metrics_delta import delta, parse


def snapshot(requests, tokens, model='pinned-model'):
    return (f'sglang:num_requests_total{{model_name="{model}"}} {requests}\n'
            f'sglang:generation_tokens_total{{model_name="{model}"}} {tokens}\n')


class CounterTests(unittest.TestCase):
    def test_excludes_startup_traffic(self):
        result = delta(parse(snapshot(1, 8)), parse(snapshot(1025, 1876154)))
        self.assertEqual(result['deltas']['sglang:num_requests_total'], 1024)
        self.assertEqual(result['deltas']['sglang:generation_tokens_total'], 1876146)
        self.assertFalse(result['request_identity_verified'])

    def test_reset_rejected(self):
        with self.assertRaises(ValueError):
            delta(parse(snapshot(10, 100)), parse(snapshot(1, 10)))

    def test_changed_series_rejected(self):
        with self.assertRaises(ValueError):
            delta(parse(snapshot(1, 10)), parse(snapshot(2, 20, 'other')))

    def test_missing_duplicate_and_nonfinite_rejected(self):
        for text in ['', snapshot(1, 10) * 2, snapshot(1, 'NaN')]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse(text)

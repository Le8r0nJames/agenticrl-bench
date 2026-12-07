"""CPU checks for the measurement driver; not performance acceptance tests."""
import importlib.util
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

spec = importlib.util.spec_from_file_location('eval_arm', Path(__file__).parents[1] / 'environment/eval_arm.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Controller:
    def __init__(self):
        self.pending = {}
        self.next_id = 100
        self.peak = 0

    def submit(self, item, workflow, kwargs, **options):
        key = self.next_id
        self.next_id += 1
        self.pending[key] = item
        self.peak = max(self.peak, len(self.pending))
        return key

    def wait_for_task(self, task, timeout):
        return self.pending.pop(task)


class Actor:
    def __init__(self):
        self.cleared = []

    def clear_batches(self, results):
        self.cleared.extend(results)


class MeasurementTests(unittest.TestCase):
    def test_raw_backend_metrics_retained(self):
        raw = b'sglang:generation_tokens_total{model_name="test"} 123\n'
        opener = MagicMock()
        opener.open.return_value.__enter__.return_value.read.return_value = raw
        with TemporaryDirectory() as tmp, patch.object(module, 'build_opener', return_value=opener):
            names = module.snapshot_backend_metrics(
                [SimpleNamespace(host='::1', port=1234)], Path(tmp), 'warmup-before')
            self.assertEqual(names, ['warmup-before-backend-0.prom'])
            self.assertEqual((Path(tmp) / names[0]).read_bytes(), raw)
            opener.open.assert_called_once_with('http://[::1]:1234/metrics', timeout=10)

    def test_missing_metrics_endpoint_fails(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                module.snapshot_backend_metrics([], Path(tmp), 'measured-before')

    def test_tail_and_exact_identity(self):
        c, a = Controller(), Actor()
        items = [{'id': i} for i in range(37)]
        r = module.drain_window(c, a, items, 'workflow', {}, 8, 16, 5)
        self.assertEqual(r['groups_completed'], 37)
        self.assertEqual(r['samples_expected'], 296)
        self.assertEqual(a.cleared, items)
        self.assertEqual(c.peak, 16)
        self.assertFalse(c.pending)

    def test_partial_group_is_not_certified(self):
        r = module.drain_window(Controller(), Actor(), [{'only_one_sample': True}], '', {}, 8, 1, 1)
        self.assertEqual(r['groups_completed'], 1)
        self.assertNotIn('samples_actual', r)

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            module.drain_window(Controller(), Actor(), [{}], '', {}, 8, 0, 1)


if __name__ == '__main__':
    unittest.main()

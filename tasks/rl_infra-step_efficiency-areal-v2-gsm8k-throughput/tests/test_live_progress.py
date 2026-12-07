import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    'read_progress', Path(__file__).parents[1] / 'environment/read_progress.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LiveProgressTests(unittest.TestCase):
    def test_unfinished_row_and_phase_are_not_counted_as_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dumps = root / 'results/logs/root/gsm8k-throughput-2b300/fresh/eval-rollout/0'
            dumps.mkdir(parents=True)
            (dumps / '0.jsonl').write_bytes(b'{}\n{}\n{"unfinished":')
            (root / 'eval-probe.jsonl').write_bytes(b'{"phase":"warmup"}\n{"phase":')
            result = module.snapshot(root)
            self.assertEqual(result['newline_terminated_rows'], 2)
            self.assertEqual(result['files_by_row_count'], {2: 1})
            self.assertEqual(result['completed_phase_ledgers'], [{'phase': 'warmup'}])
            self.assertFalse(result['coverage_verified'])
            self.assertFalse(result['performance_eligible'])

    def test_marker_occurrences_are_not_unique_failure_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'controller.log').write_text('Agent task failed: APIConnectionError\n')
            result = module.snapshot(root)
            self.assertEqual(result['log_marker_occurrences'],
                             {'Agent task failed': 1, 'APIConnectionError': 1})
            self.assertEqual(result['trajectory_files'], 0)


if __name__ == '__main__':
    unittest.main()

"""CPU-only cleanup-contract tests; these do not establish GPU isolation."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    'run_abba', Path(__file__).parents[1] / 'environment/run_abba.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CleanupTests(unittest.TestCase):
    def test_idle_is_recorded(self):
        with TemporaryDirectory() as tmp, patch.object(
            module.subprocess, 'run', return_value=SimpleNamespace(stdout='')
        ) as command:
            output = Path(tmp) / 'cleanup.jsonl'
            module.require_idle_gpus(output)
            self.assertIn('"processes": []', output.read_text())
            self.assertEqual(command.call_count, 1)

    def test_residual_process_fails_without_killing(self):
        with TemporaryDirectory() as tmp, patch.object(
            module.subprocess, 'run',
            return_value=SimpleNamespace(stdout='GPU-example, 1234, 1024\n')
        ) as command:
            with self.assertRaises(RuntimeError):
                module.require_idle_gpus(Path(tmp) / 'cleanup.jsonl', timeout=0)
            self.assertEqual(command.call_count, 1)
            self.assertEqual(command.call_args.args[0][0], 'nvidia-smi')


if __name__ == '__main__':
    unittest.main()

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'environment/prepare_candidate_venv.py'
spec = importlib.util.spec_from_file_location('candidate_venv', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CandidateVenvTests(unittest.TestCase):
    def test_existing_prefix_cannot_be_modified(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / 'preserve'
            marker.write_text('original')
            result = subprocess.run([sys.executable, str(SCRIPT), '--prefix', tmp,
                                     '--cache', str(Path(tmp) / 'cache')], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(marker.read_text(), 'original')
            self.assertFalse((Path(tmp) / 'preparation.json').exists())

    def test_install_failure_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'new'
            argv = ['prepare', '--prefix', str(root), '--cache', str(Path(tmp) / 'cache')]
            results = [subprocess.CompletedProcess([], 0), subprocess.CompletedProcess([], 7)]
            def install(*args, **kwargs):
                executable = root / 'python/bin/python3.12'
                executable.parent.mkdir(parents=True, exist_ok=True)
                executable.touch()
                link = root / 'venv/bin/python'
                if not link.exists():
                    link.parent.mkdir(parents=True)
                    link.symlink_to(executable)
                self.assertEqual(kwargs['env']['UV_PYTHON_INSTALL_DIR'], str(root / 'python'))
                return results.pop(0)
            with patch.object(sys, 'argv', argv), patch.object(module.subprocess, 'run', side_effect=install) as run:
                self.assertEqual(module.main(), 7)
            self.assertEqual(run.call_count, 2)
            report = json.loads((root / 'preparation.json').read_text())
            self.assertEqual(report['status'], 'failed')
            self.assertFalse(report['gpu_started'])
            self.assertFalse(report['runtime_accepted'])

    def test_missing_shared_interpreter_rejected_before_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'new'
            argv = ['prepare', '--prefix', str(root), '--cache', str(Path(tmp) / 'cache')]
            with patch.object(sys, 'argv', argv), patch.object(module.subprocess, 'run',
                    return_value=subprocess.CompletedProcess([], 0)) as run:
                self.assertEqual(module.main(), 1)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(json.loads((root / 'preparation.json').read_text())['status'],
                             'failed_interpreter_outside_shared_prefix')


if __name__ == '__main__':
    unittest.main()

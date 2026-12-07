import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class FixedRecipeTests(unittest.TestCase):
    def test_recipe_identity(self):
        root = Path(__file__).resolve().parents[1] / 'environment'
        self.assertEqual(hashlib.sha256((root / 'base-gsm8k-grpo.yaml').read_bytes()).hexdigest(),
                         'b4f13b0307f4dea393fd5400a810e7fa4c6941507b54539eea0c75a27b6cc66a')

    def test_no_candidate_git_required(self):
        root = Path(__file__).resolve().parents[1] / 'environment'
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'config.yaml'
            result = subprocess.run([sys.executable, str(root / 'historical_prepare_config.py'),
                '--repo', '/nonexistent/candidate', '--model-dir', '/assets/model',
                '--data-dir', '/assets/gsm8k', '--output-root', '/tmp/fixed-results',
                '--output', str(out), '--mode', 'eval'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('max_concurrent_rollouts: 1024', out.read_text())

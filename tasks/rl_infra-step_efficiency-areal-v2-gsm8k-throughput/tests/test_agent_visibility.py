"""Static packaging checks; built image inspection remains mandatory."""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / 'environment'


class AgentVisibilityTests(unittest.TestCase):
    def test_instruction_does_not_disclose_reference(self):
        text = (ROOT / 'instruction.md').read_text().lower()
        head = json.loads((ENV / 'provenance.json').read_text())['head']
        for forbidden in ('2055', head, 'connection pool', 'http pool', 'solution/',
                          'provenance.json', 'public-status.md', 'github.com/'):
            self.assertNotIn(forbidden, text)

    def test_asset_identity_contains_only_assets(self):
        pins = json.loads((ENV / 'asset-pins.json').read_text())
        self.assertEqual(set(pins), {'model', 'model_revision', 'dataset', 'dataset_revision'})
        full = json.loads((ENV / 'provenance.json').read_text())
        for key, value in pins.items():
            self.assertEqual(value, full[key])
        self.assertNotIn('provenance.json', (ENV / 'fetch_assets.py').read_text())

    def test_final_stage_only_copies_allowlisted_files_and_source_exports(self):
        docker = (ENV / 'Dockerfile').read_text()
        stages = re.split(r'^FROM .* AS candidate\n', docker, flags=re.M)
        self.assertEqual(len(stages), 2)
        final = stages[1]
        self.assertNotIn('git clone', final)
        self.assertNotIn('git checkout', final)
        allowed = {line[1:] for line in (ENV / '.dockerignore').read_text().splitlines()
                   if line.startswith('!')}
        expected = {'requirements.lock', 'wheel-constraints.txt', 'toolchain.lock',
                    'kernel-cu130.lock', 'awex-imports.lock', 'asset-pins.json',
                    'prepare_config.py', 'validate_training_config.py', 'fetch_assets.py',
                    'verify_environment.py', 'check_ptxas.py', 'import_smoke.py',
                    'calibration-distributions.json'}
        expected.update('colocated-distributions.json colocated-gsm8k-pins.json colocated-geometry3k-pins.json fla.lock te214-core.lock te-build-deps.lock prepare_cuda_toolchain.py build_te_wheel.py run_colocated_smoke.sh train_colocated.py gsm8k-colocated-smoke.yaml'.split())
        seen = set()
        for line in final.splitlines():
            if not line.startswith('COPY '):
                continue
            parts = line.split()[1:]
            if parts[0].startswith('--from='):
                self.assertEqual(parts[0], '--from=source-export')
                self.assertIn(parts[1], ('/export/areal', '/export/mbridge'))
            else:
                seen.update(parts[:-1])
        self.assertEqual(seen, expected)
        self.assertEqual(allowed, expected | {'Dockerfile'})
        head = json.loads((ENV / 'provenance.json').read_text())['head']
        for name in expected:
            data = (ENV / name).read_text()
            self.assertNotIn(head, data, name)
            self.assertNotIn('#2055', data, name)
        self.assertIn('test ! -e /app/areal/.git', final)


if __name__ == '__main__':
    unittest.main()

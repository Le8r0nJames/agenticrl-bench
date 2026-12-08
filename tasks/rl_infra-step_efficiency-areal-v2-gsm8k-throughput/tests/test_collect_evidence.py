import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

from collect_evidence import collect, RECORDS
from evidence_seal import verify
from freeze_source import freeze
from test_cycle_receipt import fixture
from verify_bundle import verify_training_cycles


@unittest.skipUnless(os.geteuid() == 0, 'root collection boundary test')
class CollectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / 'candidate'
        self.source.mkdir()
        (self.source / 'code.py').write_text('x=1\n')
        self.identity = freeze(self.source, self.root / 'measured')['tree_sha256']
        self.records = self.root / 'protected'
        self.records.mkdir(mode=0o700)
        for name in RECORDS:
            (self.records / name).write_text('{}')
        (self.records / 'source_identity.json').write_text(json.dumps({'tree_sha256': self.identity}))
        self.key = self.root / 'secret'
        self.key.write_bytes(b'k'*32)
        self.key.chmod(0o600)
        self.output = self.root / 'out'

    def collect(self):
        return collect(self.records, self.source, self.output,
                       key_file=self.key, trial_nonce='n'*32)

    def test_actual_filesystem_roundtrip(self):
        result = self.collect()
        self.assertTrue(result['collected'])
        self.assertFalse(result['measurement_validated'])
        envelope = json.loads((self.output / 'envelope.json').read_text())
        files = {row['path']: (self.output / row['path']).read_bytes()
                 for row in envelope['payload']['files']}
        self.assertTrue(verify(envelope, files, key=b'k'*32, trial_nonce='n'*32,
                               source_tree_sha256=self.identity)['bundle_authentic'])
        self.assertFalse((self.output / 'secret').exists())

    def test_source_changed(self):
        (self.source / 'code.py').write_text('x=2\n')
        with self.assertRaises(ValueError):
            self.collect()
        self.assertFalse((self.output / 'envelope.json').exists())

    def test_missing_cycles_cannot_produce_bundle(self):
        (self.records / 'cycles.json').unlink()
        with self.assertRaises(FileNotFoundError):
            self.collect()
        self.assertFalse(self.output.exists())

    def test_collect_and_verify_assigned_v1_control(self):
        record = fixture()
        record.update(actor_version='v1', rollout_version='v1')
        (self.records / 'cycles.json').write_text(json.dumps(record))
        updates = [dict(step=i, batch_id=str(i), parameters_before=str(i)*64,
                        parameters_after=str(i+1)*64, optimizer_before=str(i+3)*64,
                        optimizer_after=str(i+4)*64, optimizer_step_before=i,
                        optimizer_step_after=i+1, loss=.3, grad_norm=.2,
                        started_at=10*i+4, finished_at=10*i+5) for i in range(2)]
        (self.records / 'training.json').write_text(json.dumps(updates))
        self.collect()
        envelope = json.loads((self.output / 'envelope.json').read_text())
        files = {row['path']: (self.output / row['path']).read_bytes()
                 for row in envelope['payload']['files']}
        args = dict(key=self.key.read_bytes(), trial_nonce='n'*32, source_tree_sha256=self.identity,
                    expected_gpu_uuids=['GPU-a', 'GPU-b'], expected_batches=['0', '1'],
                    initial_version=0)
        self.assertTrue(verify_training_cycles(envelope, files, expected_controller='v1',
                                               **args)['bundle_authentic'])
        with self.assertRaisesRegex(ValueError, 'version substitution'):
            verify_training_cycles(envelope, files, **args)

    def test_candidate_writable_receipt_rejected(self):
        (self.records / 'backend.jsonl').chmod(0o666)
        with self.assertRaises(ValueError):
            self.collect()

    def test_public_key_material_rejected(self):
        self.key.chmod(0o644)
        with self.assertRaises(ValueError):
            self.collect()

    def test_symlinked_evidence_rejected(self):
        path = self.records / 'backend.jsonl'
        path.unlink()
        path.symlink_to(self.key)
        with self.assertRaises(OSError):
            self.collect()

    def test_unprivileged_process_cannot_read_key_or_mutate_snapshot(self):
        self.root.chmod(0o755)
        code = '''import pathlib,sys
key,snapshot=map(pathlib.Path,sys.argv[1:])
for action in (lambda: key.read_bytes(), lambda: snapshot.write_text("changed")):
    try:
        action()
    except PermissionError:
        continue
    raise SystemExit("privilege boundary failed")
'''
        completed = subprocess.run([sys.executable, '-I', '-c', code, str(self.key),
            str(self.root / 'measured/code.py')], user=65534, group=65534,
            extra_groups=[], capture_output=True, text=True, timeout=10)
        self.assertEqual(completed.returncode, 0, completed.stderr)

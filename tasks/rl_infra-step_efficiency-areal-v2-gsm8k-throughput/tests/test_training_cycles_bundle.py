import json
import unittest

from evidence_seal import seal
from test_cycle_receipt import fixture
from verify_bundle import verify_training_cycles


class TrainingCyclesBundleTests(unittest.TestCase):
    def test_signed_updates_must_fall_inside_training(self):
        cycles = fixture()
        updates = [dict(step=i, batch_id=str(i), parameters_before=str(i)*64,
                        parameters_after=str(i+1)*64, optimizer_before=str(i+3)*64,
                        optimizer_after=str(i+4)*64, optimizer_step_before=i,
                        optimizer_step_after=i+1, loss=.3, grad_norm=.2,
                        started_at=10*i+4, finished_at=10*i+5) for i in range(2)]
        ctx = dict(key=b'k'*32, trial_nonce='z'*32, source_tree_sha256='1'*64)
        def check():
            files = {'training.json': json.dumps(updates).encode(),
                     'cycles.json': json.dumps(cycles).encode()}
            return verify_training_cycles(seal(files, **ctx), files, **ctx,
                expected_gpu_uuids=['GPU-a','GPU-b'], expected_batches=['0','1'], initial_version=0)
        self.assertEqual(check()['training']['updates'], 2)
        updates[1].update(started_at=12, finished_at=13)
        with self.assertRaisesRegex(ValueError, 'outside assigned train phase'):
            check()

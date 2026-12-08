import copy
import json
import unittest

from evidence_seal import seal
from verify_bundle import verify_bundle


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.context = dict(key=b'k'*32, trial_nonce='n'*32, source_tree_sha256='a'*64)
        self.work = [dict(sample_id=p, phase=p, prompt_token_ids=[1],
                          sampling={'max_completion_tokens': 4}, answer=42)
                     for p in ('warmup', 'measured')]
        backend = [dict(row, output_token_ids=[2], submitted_at=1+i*3,
                        completed_at=2+i*3) for i,row in enumerate(self.work)]
        exports = [dict(sample_id=p, token_ids=[1,2], loss_mask=[0,1], reward=1.)
                   for p in ('warmup','measured')]
        training = [dict(step=0,batch_id='b0',parameters_before='0'*64,
                         parameters_after='1'*64,optimizer_before='2'*64,
                         optimizer_after='3'*64,optimizer_step_before=0,
                         optimizer_step_after=1,loss=.2,grad_norm=.1,
                         started_at=7.,finished_at=8.)]
        encode = lambda x: json.dumps(x).encode()
        self.files = {'runtime.json': encode({'model': 'fixed'}),
            'expected.json': encode(self.work),
            'source_identity.json': encode({'tree_sha256': 'a'*64}),
            'source-manifest.json': encode({'tree_sha256': 'a'*64}),
            'backend.jsonl': b''.join(encode(x)+b'\n' for x in backend),
            'exports.jsonl': b''.join(encode(x)+b'\n' for x in exports),
            'training.json': encode(training),
            'phases.json': encode([dict(phase='warmup',start=0.,end=3.),
                                   dict(phase='measured',start=3.,end=6.)])}

    def verify(self, cap=4.):
        envelope = seal(self.files, **self.context)
        return verify_bundle(envelope, self.files, **self.context,
            expected_runtime={'model': 'fixed'}, expected_workload=self.work,
            expected_batches=['b0'], max_measured_seconds=cap, score=lambda *_: 1.)

    def test_authenticated_checks_composed(self):
        self.assertTrue(self.verify()['performance_pass'])
        self.assertFalse(self.verify(cap=2.)['performance_pass'])

    def test_missing_threshold_fails(self):
        with self.assertRaises(ValueError):
            self.verify(cap=None)

    def test_runtime_boolean_is_not_a_numeric_identity(self):
        self.files['runtime.json'] = b'{"model": true}'
        envelope = seal(self.files, **self.context)
        with self.assertRaises(ValueError):
            verify_bundle(envelope, self.files, **self.context,
                expected_runtime={'model': 1}, expected_workload=self.work,
                expected_batches=['b0'], max_measured_seconds=4., score=lambda *_: 1.)

    def test_authenticated_but_invalid_training_rejected(self):
        self.files['training.json'] = b'[]'
        with self.assertRaises(ValueError):
            self.verify()

    def test_extra_record_and_phase_replay_rejected(self):
        original = self.files['backend.jsonl']
        for value in (original+original.splitlines()[0]+b'\n',
                      original.replace(b'"phase": "measured"', b'"phase": "warmup"')):
            self.files['backend.jsonl'] = value
            with self.assertRaises(ValueError):
                self.verify()

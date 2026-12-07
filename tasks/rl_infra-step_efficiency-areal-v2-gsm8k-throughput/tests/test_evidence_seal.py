import copy
import unittest

from evidence_seal import seal, verify


class EvidenceSealTests(unittest.TestCase):
    def setUp(self):
        self.files = {'backend.jsonl': b'{"sample_id":"m:0:0"}\n', 'phase.json': b'{}'}
        self.context = dict(key=b'x'*32, trial_nonce='n'*32, source_tree_sha256='a'*64)
        self.envelope = seal(self.files, **self.context)

    def test_valid_does_not_prove_measurement(self):
        result = verify(self.envelope, self.files, **self.context)
        self.assertTrue(result['bundle_authentic'])
        self.assertFalse(result['measurement_validated'])

    def test_mutation_missing_extra(self):
        for files in ({'phase.json': b'{}'}, self.files | {'extra': b''},
                      self.files | {'phase.json': b'{"time":0}'}):
            with self.subTest(files=files), self.assertRaises(ValueError):
                verify(self.envelope, files, **self.context)

    def test_wrong_key_trial_source(self):
        for change in ({'key': b'y'*32}, {'trial_nonce': 'm'*32},
                       {'source_tree_sha256': 'b'*64}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(self.envelope, self.files, **(self.context | change))

    def test_forged_manifest_or_signature(self):
        for field in ('signature', 'payload'):
            envelope = copy.deepcopy(self.envelope)
            if field == 'signature':
                envelope[field] = '0'*64
            else:
                envelope[field]['files'][0]['size'] = 0
            with self.assertRaises(ValueError):
                verify(envelope, self.files, **self.context)

    def test_path_escape(self):
        for path in ('../private', '/private', 'a/../b', 'a//b', 'a\\b', ''):
            with self.subTest(path=path), self.assertRaises(ValueError):
                seal({path: b'x'}, **self.context)

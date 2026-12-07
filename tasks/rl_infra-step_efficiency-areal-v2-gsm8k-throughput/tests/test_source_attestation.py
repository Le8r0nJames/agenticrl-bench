import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'source_attestation', Path(__file__).parents[1] / 'environment/attest_worker_source.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SourceAttestationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path('/tmp/intended-checkout')
        self.identity = dict(cwd=str(self.root), source=str(self.root),
                             uvicorn={'timeout_keep_alive': 60},
                             sha256={'areal/__init__.py': 'a' * 64,
                                     'areal/infra/utils/http.py': 'b' * 64})

    def test_identical_intended_source_passes(self):
        self.assertTrue(module.identities_match(self.identity, self.identity, self.root))

    def test_same_wrong_source_is_not_enough(self):
        self.assertFalse(module.identities_match(self.identity, self.identity, Path('/tmp/other')))

    def test_worker_source_cwd_hash_and_defaults_must_match(self):
        for field, value in [('source', '/tmp/base'), ('cwd', '/tmp/base'),
                             ('sha256', {'areal/infra/utils/http.py': 'c' * 64}),
                             ('uvicorn', {})]:
            with self.subTest(field=field):
                worker = copy.deepcopy(self.identity)
                worker[field] = value
                self.assertFalse(module.identities_match(self.identity, worker, self.root))

    def test_incomplete_and_malformed_records_rejected(self):
        for field in self.identity:
            with self.subTest(field=field):
                record = copy.deepcopy(self.identity)
                del record[field]
                self.assertFalse(module.identities_match(record, record, self.root))
        record = copy.deepcopy(self.identity)
        record['sha256']['areal/infra/utils/http.py'] = 'not-a-digest'
        self.assertFalse(module.identities_match(record, record, self.root))


if __name__ == '__main__':
    unittest.main()

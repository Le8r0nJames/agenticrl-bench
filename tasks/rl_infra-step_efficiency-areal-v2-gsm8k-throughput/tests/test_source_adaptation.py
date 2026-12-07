import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    'run_abba_source', Path(__file__).parents[1] / 'environment/run_abba.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SourceAdaptationTests(unittest.TestCase):
    original = b'    return {\n        "limit_concurrency": UVICORN_LIMIT_CONCURRENCY,\n    }\n'
    adapted = original.replace(b'    }', b'        "timeout_keep_alive": 60,\n    }')

    def check(self, content, status=' M areal/infra/utils/http.py\n', enabled=True,
              actual='fixed'):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            file = repo / 'areal/infra/utils/http.py'
            file.parent.mkdir(parents=True)
            file.write_bytes(content)
            with patch.object(module.subprocess, 'check_output',
                              side_effect=[actual + '\n', status, self.original]):
                return module.check_source(repo, 'fixed', enabled)

    def test_exact_patch(self):
        self.assertEqual(self.check(self.adapted), hashlib.sha256(self.adapted).hexdigest())

    def test_extra_edit_in_same_file_rejected(self):
        with self.assertRaises(ValueError):
            self.check(self.adapted + b'# extra edit\n')

    def test_untracked_or_staged_changes_rejected(self):
        for status in [' M areal/infra/utils/http.py\n?? other.py\n',
                       'M  areal/infra/utils/http.py\n', '']:
            with self.subTest(status=status), self.assertRaises(ValueError):
                self.check(self.adapted, status=status)

    def test_adaptation_cannot_silently_enter_pristine_run(self):
        with self.assertRaises(ValueError):
            self.check(self.adapted, enabled=False)

    def test_wrong_commit_rejected(self):
        with self.assertRaises(ValueError):
            self.check(self.adapted, actual='wrong')

    def test_clean_pristine_source(self):
        self.assertIsNone(self.check(self.original, status='', enabled=False))


if __name__ == '__main__':
    unittest.main()

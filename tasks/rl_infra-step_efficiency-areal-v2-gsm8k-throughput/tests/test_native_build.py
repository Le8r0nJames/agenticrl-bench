import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / 'environment/check_native_build.py'
spec = importlib.util.spec_from_file_location('build_check', path)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


class NativeBuildTests(unittest.TestCase):
    def test_matching_builder_is_not_gpu_acceptance(self):
        result = check.assess('2.9.1+cu129', 'release 12.9, V12.9.86', 30 * 1024**3, 20)
        self.assertTrue(result['ready'])
        self.assertFalse(result['gpu_validated'])

    def test_old_or_major_mismatch_compiler_rejected(self):
        for value in ('release 12.4', 'release 13.0', 'unknown'):
            self.assertFalse(check.assess('2.9.1+cu129', value, 30 * 1024**3, 20)['ready'])

    def test_wrong_torch_and_low_space_rejected(self):
        self.assertFalse(check.assess('2.10.0+cu129', 'release 12.9', 30 * 1024**3, 20)['ready'])
        self.assertFalse(check.assess('2.9.1+cu129', 'release 12.9', 4 * 1024**3, 20)['ready'])


if __name__ == '__main__':
    unittest.main()

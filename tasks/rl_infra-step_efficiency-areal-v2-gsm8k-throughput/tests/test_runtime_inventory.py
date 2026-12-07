import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'runtime_inventory', Path(__file__).parents[1] / 'environment/verify_environment.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RuntimeInventoryTests(unittest.TestCase):
    def test_normalizes_distribution_spelling(self):
        self.assertEqual(module.normalized_versions([('Torch_Memory.Saver', '0.0.9')]),
                         {'torch-memory-saver': '0.0.9'})

    def test_duplicate_installation_is_not_silently_collapsed(self):
        with self.assertRaises(RuntimeError):
            module.normalized_versions([('foo-bar', '1'), ('Foo_Bar', '1')])


if __name__ == '__main__':
    unittest.main()

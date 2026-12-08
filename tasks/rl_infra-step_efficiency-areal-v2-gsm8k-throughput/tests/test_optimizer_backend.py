import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

path = Path(__file__).resolve().parents[1] / 'environment/import_smoke.py'
spec = importlib.util.spec_from_file_location('optimizer_smoke', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class OptimizerBackendTests(unittest.TestCase):
    def setUp(self):
        self.te = SimpleNamespace(**{name: lambda: None for name in (
            'multi_tensor_applier', 'multi_tensor_l2norm',
            'multi_tensor_scale', 'multi_tensor_scale_tensor')})
        self.mcore = SimpleNamespace(l2_norm_impl=self.te.multi_tensor_l2norm,
            multi_tensor_scale_tensor_impl=self.te.multi_tensor_scale_tensor)

    def test_matching_backend(self):
        module.check_optimizer_backend(self.te, self.mcore)

    def test_missing_api(self):
        del self.te.multi_tensor_scale_tensor
        with self.assertRaisesRegex(RuntimeError, 'lacks required'):
            module.check_optimizer_backend(self.te, self.mcore)

    def test_norm_fallback(self):
        self.mcore.l2_norm_impl = lambda: None
        with self.assertRaisesRegex(RuntimeError, 'norm fallback'):
            module.check_optimizer_backend(self.te, self.mcore)

    def test_scale_fallback(self):
        self.mcore.multi_tensor_scale_tensor_impl = None
        with self.assertRaisesRegex(RuntimeError, 'scale fallback'):
            module.check_optimizer_backend(self.te, self.mcore)

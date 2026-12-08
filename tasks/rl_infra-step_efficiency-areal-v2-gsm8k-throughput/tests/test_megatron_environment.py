import importlib.util
from pathlib import Path
import unittest

source = Path(__file__).resolve().parents[1] / 'environment/audit_megatron_environment.py'
spec = importlib.util.spec_from_file_location('environment_audit', source)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class EnvironmentAuditTests(unittest.TestCase):
    def test_absent_model_dependencies_fail_metadata_gate(self):
        result = audit.summarize([('torch', 'fixed')])
        self.assertFalse(result['metadata_complete'])
        self.assertIn('flash-linear-attention', result['missing_distributions'])
        self.assertIn('transformer-engine-torch', result['missing_distributions'])

    def test_complete_metadata_never_implies_kernel_acceptance(self):
        result = audit.summarize([(name, 'fixed') for name in audit.REQUIRED])
        self.assertTrue(result['metadata_complete'])
        self.assertFalse(result['gpu_validated'])
        self.assertFalse(result['abi_validated'])

    def test_duplicates_after_normalization_fail(self):
        with self.assertRaises(ValueError):
            audit.summarize([('transformer_engine', 'a'), ('transformer-engine', 'b')])


if __name__ == '__main__':
    unittest.main()

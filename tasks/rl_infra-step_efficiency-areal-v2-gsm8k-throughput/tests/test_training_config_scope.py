"""Synthetic CPU fixtures, NOT an approved training recipe."""
import copy
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import yaml

ENV = Path(__file__).resolve().parents[1] / 'environment'
spec = importlib.util.spec_from_file_location('scope_config', ENV / 'validate_training_config.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    return dict(actor=dict(_version='v2', backend='megatron:d2', path='/assets/model',
                           weight_update_mode='awex'),
                rollout=dict(_version='v2', backend='sglang:d1t2', dump_to_file=True,
                             scheduling_strategy=dict(type='colocation', target='actor')),
                cluster=dict(n_nodes=1, n_gpus_per_node=2), scheduler=dict(type='ray'),
                sglang=dict(enable_memory_saver=True), seed=1, total_train_steps=2,
                train_dataset=dict(path='/assets/gsm8k', batch_size=2),
                gconfig=dict(n_samples=2, max_new_tokens=256), recover=dict(mode='disabled'))


class TrainingConfigScopeTests(unittest.TestCase):
    def test_valid_declarations_are_not_runtime_acceptance(self):
        result = module.validate_config(fixture())
        self.assertFalse(result['gpu_validated'])
        self.assertFalse(result['workload_approved'])

    def test_reject_wrong_core_or_resource_declarations(self):
        mutations = [lambda c: c['actor'].update(backend='fsdp:d2'),
                     lambda c: c['actor'].update(backend='megatron:d2t2'),
                     lambda c: c['rollout']['scheduling_strategy'].update(type='separation'),
                     lambda c: c['actor'].update(weight_update_mode='disk'),
                     lambda c: c.update(total_train_steps=0),
                     lambda c: c.update(total_train_steps=True),
                     lambda c: c['sglang'].update(enable_memory_saver=False),
                     lambda c: c['cluster'].update(n_gpus_per_node=8),
                     lambda c: c['recover'].update(mode='auto'),
                     lambda c: c.update(allocation_mode='fsdp[actor]:d1|sglang[rollout]:d1'),
                     lambda c: c['actor'].update(path='${MODEL}')]
        for mutation in mutations:
            c = copy.deepcopy(fixture())
            mutation(c)
            with self.assertRaises(ValueError):
                module.validate_config(c)

    def test_generator_requires_pinned_recipe_and_preserves_every_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'source.yaml', Path(tmp) / 'output.yaml'
            raw = yaml.safe_dump(fixture()).encode()
            source.write_bytes(raw)
            args = [sys.executable, str(ENV / 'prepare_config.py'),
                    '--approved-recipe', str(source), '--output', str(output),
                    '--recipe-sha256']
            bad = subprocess.run(args + ['0'*64], capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse(output.exists())
            good = subprocess.run(args + [hashlib.sha256(raw).hexdigest()], capture_output=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(output.read_bytes(), raw)
            overwrite = subprocess.run(args + [hashlib.sha256(raw).hexdigest()], capture_output=True)
            self.assertNotEqual(overwrite.returncode, 0)


if __name__ == '__main__':
    unittest.main()

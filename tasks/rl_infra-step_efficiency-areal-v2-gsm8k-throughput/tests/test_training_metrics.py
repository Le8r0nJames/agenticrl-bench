import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('training_metrics', Path(__file__).with_name('extract_training_metrics.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TrainingMetricsTests(unittest.TestCase):
    def test_tables_and_completion_identity(self):
        text = ('StatsLogger INFO: Epoch 1/10 Step 1/58 Train step 1/580 done.\n'
                '│ timeperf/train_step │ 6.4416e+01 │ ppo_actor/n_seqs │ 1.024e+03 │\n')
        rows = module.extract(text)
        self.assertEqual(rows[0]['completed_step_1based'], 1)
        self.assertEqual(rows[0]['metrics']['ppo_actor/n_seqs'], 1024)
        self.assertEqual(rows[0]['metrics']['timeperf/train_step'], 64.416)

    def test_mixed_attempts_rejected(self):
        line = 'StatsLogger INFO: Epoch 1/10 Step 1/58 Train step 1/580 done.\n'
        with self.assertRaises(ValueError):
            module.extract(line + line)


if __name__ == '__main__':
    unittest.main()

import copy
import unittest
from verify_cycle_receipt import verify_cycles


def fixture():
    names = ['rollout', 'handoff_to_train', 'train', 'weight_update', 'handoff_to_rollout']
    return dict(actor_backend='megatron', rollout_backend='sglang',
                actor_version='v2', rollout_version='v2', weight_update_mode='awex',
                actor_gpu_uuids=['GPU-a', 'GPU-b'], rollout_gpu_uuids=['GPU-b', 'GPU-a'],
                steps=[dict(step=i, rollout_weight_version=i,
                            optimizer_step_before=i, optimizer_step_after=i+1,
                            synced_weight_version=i+1, sync_completed=True,
                            inference_memory_released_before_train=True,
                            training_memory_released_before_rollout=True,
                            phases=[dict(name=name, start=10*i+2*j, end=10*i+2*j+1)
                                    for j, name in enumerate(names)]) for i in range(2)])


class CycleReceiptTests(unittest.TestCase):
    def check(self, record):
        return verify_cycles(record, expected_gpu_uuids=['GPU-a', 'GPU-b'],
                             expected_steps=2, initial_version=0)

    def test_complete_cycles(self):
        result = self.check(fixture())
        self.assertEqual(result['seconds']['rollout'], 2)
        self.assertEqual(result['seconds']['step'], 18)
        self.assertFalse(result['provenance_verified'])

    def test_reject_substitutions(self):
        for key, value in [('actor_backend', 'fsdp'), ('actor_version', 'v1'),
                           ('weight_update_mode', 'disk'),
                           ('rollout_gpu_uuids', ['GPU-c', 'GPU-d']),
                           ('actor_gpu_uuids', ['GPU-a', 'GPU-a'])]:
            with self.subTest(key=key):
                record = fixture()
                record[key] = value
                with self.assertRaises(ValueError):
                    self.check(record)

    def test_reject_skipped_lifecycle_and_stale_weights(self):
        for key, value in [('sync_completed', False), ('synced_weight_version', 1),
                           ('rollout_weight_version', 0), ('optimizer_step_after', 1),
                           ('inference_memory_released_before_train', False),
                           ('training_memory_released_before_rollout', False)]:
            with self.subTest(key=key):
                record = fixture()
                record['steps'][1][key] = value
                with self.assertRaises(ValueError):
                    self.check(record)

    def test_reject_eval_only_or_invalid_timing(self):
        original = fixture()
        mutations = [lambda r: r['steps'].clear(),
                     lambda r: r['steps'][0]['phases'].pop(),
                     lambda r: r['steps'][1]['phases'][0].update(start=0),
                     lambda r: r['steps'][0]['phases'][0].update(end=float('nan')),
                     lambda r: r['steps'][0].update(optimizer_step_after=True)]
        for mutate in mutations:
            record = copy.deepcopy(original)
            mutate(record)
            with self.assertRaises(ValueError):
                self.check(record)


if __name__ == '__main__':
    unittest.main()

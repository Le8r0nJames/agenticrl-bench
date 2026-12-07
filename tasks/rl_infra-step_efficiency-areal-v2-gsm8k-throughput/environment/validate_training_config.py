"""CPU-only guard for a resolved colocated recipe, not a topology attestation.

The final verifier must obtain physical GPU UUIDs and lifecycle records from a
protected observer. Passing YAML checks is never evidence of real execution.
"""
import argparse
import math
import re
from pathlib import Path
import yaml


def validate_config(c):
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def positive_int(value):
        return type(value) is int and value > 0

    def resolved(value):
        if isinstance(value, str):
            require('${' not in value and value != '???', 'recipe must be fully resolved')
        elif isinstance(value, dict):
            for child in value.values():
                resolved(child)
        elif isinstance(value, list):
            for child in value:
                resolved(child)
        elif isinstance(value, float):
            require(math.isfinite(value), 'nonfinite configuration value')

    require(isinstance(c, dict), 'configuration must be a mapping')
    resolved(c)
    actor, rollout = c['actor'], c['rollout']
    require(actor['_version'] == rollout['_version'] == 'v2', 'requires V2 on both roles')
    require(actor['backend'].startswith('megatron:'), 'requires Megatron')
    require(rollout['backend'].startswith('sglang:'), 'requires SGLang')
    for backend in (actor['backend'], rollout['backend']):
        layout = backend.split(':', 1)[1]
        require(re.fullmatch(r'(?:[dptce][1-9][0-9]*)+', layout) is not None,
                'complex parallel layouts need explicit review')
        dims = re.findall(r'([dptce])([1-9][0-9]*)', layout)
        require(len(dict(dims)) == len(dims), 'duplicate parallel dimension')
        counts = {key: int(value) for key, value in dims}
        require(math.prod(counts.get(key, 1) for key in 'dptc') == 2,
                'each colocated role must fit the same two GPUs')
        require(counts.get('e', 1) == 1, 'expert parallel layout needs explicit review')
    require(actor['weight_update_mode'] == 'awex', 'requires AWEX')
    strategy = rollout['scheduling_strategy']
    require(strategy['type'] == 'colocation' and strategy['target'] == 'actor',
            'rollout must colocate with actor')
    # Do not accept a competing legacy allocation string that overrides roles.
    require(c.get('allocation_mode') in (None, ''), 'use explicit role backends, not allocation override')
    cluster = c['cluster']
    require(cluster['n_nodes'] == 1 and type(cluster['n_nodes']) is int,
            'target is one two-GPU node')
    require(type(cluster['n_gpus_per_node']) is int and cluster['n_gpus_per_node'] == 2,
            'target is two GPUs')
    require(c['scheduler']['type'] == 'ray', 'requires Ray')
    require(c['sglang']['enable_memory_saver'] is True, 'requires inference memory saver')
    require(positive_int(c['total_train_steps']) and c['total_train_steps'] >= 2,
            'requires training plus subsequent rollout')
    require(positive_int(c['train_dataset']['batch_size']), 'explicit batch size required')
    require(positive_int(c['gconfig']['n_samples']), 'explicit samples per prompt required')
    require(positive_int(c['gconfig']['max_new_tokens']), 'explicit completion cap required')
    require(type(c['seed']) is int, 'explicit integer seed required')
    require(bool(actor['path']) and bool(c['train_dataset']['path']), 'explicit assets required')
    require(rollout['dump_to_file'] is True, 'retain trajectories')
    require(c.get('recover', {}).get('mode') == 'disabled', 'fresh comparison, not recover')
    return {'scope_checked': True, 'gpu_validated': False, 'workload_approved': False}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    args = p.parse_args()
    print(validate_config(yaml.safe_load(args.config.read_text())))


if __name__ == '__main__':
    main()

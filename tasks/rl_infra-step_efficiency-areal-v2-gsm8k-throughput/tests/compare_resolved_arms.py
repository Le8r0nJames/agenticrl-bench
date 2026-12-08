"""Maintainer-only preflight: compare actual AReaL-resolved YAMLs, not templates."""
import argparse
import json
from pathlib import Path

import yaml


def flatten(value, path=()):
    if isinstance(value, (list, dict)) and value:
        children = value.items() if isinstance(value, dict) else enumerate(value)
        for key, child in children:
            yield from flatten(child, path + (str(key),))
    else:
        yield '.'.join(path), json.dumps(value, sort_keys=True, allow_nan=False)


def compare(v1, initial, repaired):
    for cfg, version, owner in ((v1, 'v1', 'actor'), (initial, 'v2', 'rollout'),
                                (repaired, 'v2', 'rollout')):
        for role in ('actor', 'rollout'):
            spec = cfg[role]
            expected = ('separation', None) if role == owner else ('colocation', owner)
            strategy = spec['scheduling_strategy']
            if spec['_version'] != version or (strategy['type'], strategy['target']) != expected:
                raise ValueError(f'{version} {role}: incorrect controller or placement')
    fields = [dict(flatten(cfg)) for cfg in (v1, initial, repaired)]
    roles = ('actor', 'rollout', 'stats_logger', 'evaluator', 'saver', 'recover', 'perf_tracer')
    location = {'cluster.fileroot', 'cluster.name_resolve.nfs_record_root',
                *(r + '.fileroot' for r in roles)}
    name = {'experiment_name', *(r + '.experiment_name' for r in roles)}
    placement = {r + '.' + k for r in ('actor', 'rollout')
                 for k in ('_version', 'scheduling_strategy.type', 'scheduling_strategy.target')}
    source = {r + '.scheduling_spec.0.env_vars.PYTHONPATH' for r in ('actor', 'rollout')}
    pool = 'rollout.agent.generation_http_pool_count'
    if (pool in fields[1] or fields[2].get(pool) != '8'):
        raise ValueError('reference transport option differs from the frozen default')
    report = {}
    for index, title, allowed in ((0, 'initial_vs_v1', location | name | placement),
                                  (2, 'initial_vs_repaired', location | source | {pool})):
        changes = sorted(k for k in fields[1].keys() | fields[index].keys()
                         if fields[1].get(k) != fields[index].get(k))
        unexpected = set(changes) - allowed
        if unexpected:
            raise ValueError(f'{title}: unexpected resolved changes: {sorted(unexpected)}')
        report[title] = changes
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arm in ('v1', 'initial', 'repaired'):
        p.add_argument(arm, type=Path)
    args = p.parse_args()
    print(json.dumps(compare(*(yaml.safe_load(f.read_text()) for f in
                               (args.v1, args.initial, args.repaired))), indent=2))

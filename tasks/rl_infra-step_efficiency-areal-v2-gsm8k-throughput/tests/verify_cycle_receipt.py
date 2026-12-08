"""Check protected-observer full-cycle records; no live collector is implied.

UUIDs, versions and timestamps must come from an independent observer. Candidate
JSON is not trusted. This component does not replace sample/optimizer checks.
"""
import math


def verify_cycles(record, *, expected_gpu_uuids, expected_steps, initial_version,
                  expected_controller='v2'):
    def require(condition, reason):
        if not condition:
            raise ValueError(reason)

    def integer(value):
        return type(value) is int

    def number(value):
        return type(value) in (float, int) and math.isfinite(value)

    require(integer(expected_steps) and expected_steps >= 2, 'need multiple full cycles')
    require(integer(initial_version) and initial_version >= 0, 'invalid initial version')
    expected = set(expected_gpu_uuids)
    require(len(expected) == 2 and len(expected_gpu_uuids) == 2, 'need two distinct GPUs')
    require(record['actor_backend'] == 'megatron' and record['rollout_backend'] == 'sglang',
            'backend substitution')
    require(expected_controller in ('v1', 'v2'), 'invalid verifier controller assignment')
    require(record['actor_version'] == record['rollout_version'] == expected_controller,
            'version substitution')
    require(record['weight_update_mode'] == 'awex', 'weight sync substitution')
    for role in ('actor_gpu_uuids', 'rollout_gpu_uuids'):
        values = record[role]
        require(isinstance(values, list) and len(values) == 2 and set(values) == expected,
                'roles must share the two assigned physical GPUs')
    steps = record['steps']
    require(len(steps) == expected_steps, 'wrong update count')
    previous_end = None
    version = initial_version
    totals = {'rollout': 0.0, 'handoff_to_train': 0.0, 'train': 0.0,
              'weight_update': 0.0, 'handoff_to_rollout': 0.0, 'step': 0.0}
    names = list(totals)[:-1]
    # Non-overlapping enclosing phase intervals. Fine-grained internal transfer
    # offload/onload can be nested within weight_update, not double-counted here.
    for index, row in enumerate(steps):
        require(integer(row['step']) and row['step'] == index, 'step sequence differs')
        require(integer(row['rollout_weight_version']) and row['rollout_weight_version'] == version,
                'rollout used stale or unexpected weights')
        require(integer(row['optimizer_step_before']) and row['optimizer_step_before'] == index,
                'optimizer counter differs')
        require(integer(row['optimizer_step_after']) and row['optimizer_step_after'] == index + 1,
                'optimizer update skipped')
        require(integer(row['synced_weight_version']) and row['synced_weight_version'] == version + 1,
                'weight version did not advance')
        require(row['sync_completed'] is True, 'weight sync incomplete')
        require(row['inference_memory_released_before_train'] is True and
                row['training_memory_released_before_rollout'] is True,
                'memory lifecycle missing')
        phases = row['phases']
        require([phase['name'] for phase in phases] == names, 'missing or reordered phases')
        for phase in phases:
            # Top-level placement is only the allocation. Verify observed
            # participants for each execution phase, including both sides
            # of each AWEX transfer. Idle processes are not participants.
            roles = {'rollout': ('rollout',), 'train': ('actor',),
                     'weight_update': ('actor', 'rollout')}.get(phase['name'])
            if roles:
                observed = phase.get('participant_gpu_uuids')
                require(isinstance(observed, dict) and set(observed) == set(roles),
                        'missing or unexpected phase participants')
                for role in roles:
                    devices = observed[role]
                    require(isinstance(devices, list) and len(devices) == 2 and
                            all(isinstance(device, str) for device in devices) and
                            set(devices) == expected, 'phase used wrong physical GPUs')
            start, end = phase['start'], phase['end']
            require(number(start) and number(end) and 0 <= start < end, 'invalid interval')
            require(previous_end is None or previous_end <= start, 'overlapping cycle phases')
            totals[phase['name']] += end - start
            previous_end = end
        elapsed = phases[-1]['end'] - phases[0]['start']
        totals['step'] += elapsed
        version = row['synced_weight_version']
    return {'cycle_checks_pass': True, 'steps': expected_steps, 'seconds': totals,
            'provenance_verified': False,
            'scope': 'CPU record checks only; requires trusted observation and work/optimizer receipts'}

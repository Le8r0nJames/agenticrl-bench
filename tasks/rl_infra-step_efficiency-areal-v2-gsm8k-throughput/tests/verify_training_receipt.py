"""Check independently observed optimizer transitions, never StatsLogger counts.

The observer must own hashing and inspect the actual actor's parameters and
optimizer state at synchronized step boundaries. Candidate-produced hashes do
not prove training. Wiring such an observer into the GPU sandbox is pending.
"""
import re

from verify_work_receipt import finite, require


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def verify_training(rows, *, expected_updates, expected_batch_ids):
    require(type(expected_updates) is int and expected_updates > 0, 'invalid update target')
    require(isinstance(rows, list) and len(rows) == expected_updates, 'wrong update count')
    require(len(expected_batch_ids) == expected_updates and all(
        isinstance(x, str) and x for x in expected_batch_ids), 'invalid expected batches')
    previous = None
    for index, row in enumerate(rows):
        require(isinstance(row, dict), 'invalid update record')
        require(type(row.get('step')) is int and row['step'] == index, 'step order differs')
        require(row.get('batch_id') == expected_batch_ids[index], 'training batch differs')
        for key in ('parameters_before', 'parameters_after', 'optimizer_before', 'optimizer_after'):
            require(digest(row.get(key)), 'missing actual state digest')
        require(row['parameters_before'] != row['parameters_after'], 'no parameter change')
        require(row['optimizer_before'] != row['optimizer_after'], 'no optimizer state change')
        require(type(row.get('optimizer_step_before')) is int and
                type(row.get('optimizer_step_after')) is int and
                row['optimizer_step_before'] == index and
                row['optimizer_step_after'] == index + 1, 'optimizer step did not advance')
        require(finite(row.get('loss')) and finite(row.get('grad_norm')) and
                row['grad_norm'] > 0, 'nonfinite or zero-gradient training')
        require(finite(row.get('started_at')) and finite(row.get('finished_at')) and
                row['started_at'] < row['finished_at'], 'invalid update timing')
        if previous is not None:
            require(previous['parameters_after'] == row['parameters_before'] and
                    previous['optimizer_after'] == row['optimizer_before'], 'state chain broken')
            require(previous['finished_at'] <= row['started_at'], 'update times overlap')
        previous = row
    return dict(updates=expected_updates, state_transitions_valid=True,
                provenance_verified=False, scope='fresh short-run transition contract')

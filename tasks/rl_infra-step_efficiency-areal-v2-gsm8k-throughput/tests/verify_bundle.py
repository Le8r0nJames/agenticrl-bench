"""Compose authenticated evidence checks. Not enabled as the Harbor grader.

Arguments are supplied by the trusted verifier, never candidate configuration.
score must decode backend token IDs using the fixed tokenizer and recompute
GSM8K reward. Production scorer/collector wiring and threshold remain pending.
"""
import json

from evidence_seal import verify
from verify_cycle_receipt import verify_cycles
from verify_training_receipt import verify_training
from verify_work_receipt import finite, require, verify_work


def load_json(content):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, 'duplicate JSON field')
            result[key] = value
        return result
    def reject_constant(value):
        raise ValueError('nonfinite JSON constant')
    return json.loads(content, object_pairs_hook=unique, parse_constant=reject_constant)


def lines(content):
    require(isinstance(content, bytes) and content.endswith(b'\n'), 'truncated JSONL')
    return [load_json(line) for line in content.splitlines()]


def verify_training_cycles(envelope, files, *, key, trial_nonce, source_tree_sha256,
                           expected_gpu_uuids, expected_batches, initial_version,
                           expected_controller='v2'):
    """Validate a signed migration-run component; never award a benchmark score here."""
    verify(envelope, files, key=key, trial_nonce=trial_nonce,
           source_tree_sha256=source_tree_sha256)
    require({'cycles.json', 'training.json'} <= files.keys(), 'missing migration receipts')
    cycles = load_json(files['cycles.json'])
    updates = load_json(files['training.json'])
    lifecycle = verify_cycles(cycles, expected_gpu_uuids=expected_gpu_uuids,
                              expected_steps=len(expected_batches), initial_version=initial_version,
                              expected_controller=expected_controller)
    training = verify_training(updates, expected_updates=len(expected_batches),
                               expected_batch_ids=expected_batches)
    # Both clocks belong to the same trusted observer. A valid optimizer
    # trajectory from some other part of the run cannot substitute for this one.
    for cycle, update in zip(cycles['steps'], updates, strict=True):
        interval = next(p for p in cycle['phases'] if p['name'] == 'train')
        require(interval['start'] <= update['started_at'] < update['finished_at'] <= interval['end'],
                'optimizer update outside assigned train phase')
    return dict(bundle_authentic=True, lifecycle=lifecycle, training=training)


def verify_bundle(envelope, files, *, key, trial_nonce, source_tree_sha256,
                  expected_runtime, expected_workload, expected_batches,
                  max_measured_seconds, score):
    verify(envelope, files, key=key, trial_nonce=trial_nonce,
           source_tree_sha256=source_tree_sha256)
    required = {'source_identity.json', 'source-manifest.json', 'expected.json',
                'backend.jsonl', 'exports.jsonl', 'phases.json', 'training.json', 'runtime.json'}
    require(set(files) == required, 'incorrect evidence file set')
    require(json.dumps(load_json(files['runtime.json']), sort_keys=True) ==
            json.dumps(expected_runtime, sort_keys=True), 'runtime identity differs')
    require(load_json(files['source_identity.json']).get('tree_sha256') == source_tree_sha256,
            'measured source identity differs')
    require(load_json(files['source-manifest.json']).get('tree_sha256') == source_tree_sha256,
            'collected source identity differs')
    workload = load_json(files['expected.json'])
    # Use canonical serialization to distinguish booleans from numeric values.
    require(json.dumps(workload, sort_keys=True) == json.dumps(expected_workload, sort_keys=True),
            'workload differs from verifier assignment')
    backend = lines(files['backend.jsonl'])
    exports = lines(files['exports.jsonl'])
    phases = load_json(files['phases.json'])
    require(isinstance(phases, list) and len(phases) == 2 and
            [row.get('phase') for row in phases] == ['warmup', 'measured'], 'invalid phases')
    all_ids = [row['sample_id'] for row in workload]
    require(len(all_ids) == len(set(all_ids)), 'sample identity reused across phases')
    for rows in (backend, exports):
        ids = [row['sample_id'] for row in rows]
        require(len(ids) == len(set(ids)) and set(ids) == set(all_ids), 'global coverage differs')
    checked = []
    for interval in phases:
        phase = interval['phase']
        expected = [row for row in workload if row['phase'] == phase]
        ids = {row['sample_id'] for row in expected}
        checked.append(verify_work(expected,
            [row for row in backend if row['sample_id'] in ids],
            [row for row in exports if row['sample_id'] in ids],
            phase=phase, start=interval['start'], end=interval['end'], score=score))
    require(phases[0]['end'] <= phases[1]['start'], 'warmup overlaps measurement')
    training = verify_training(load_json(files['training.json']),
        expected_updates=len(expected_batches), expected_batch_ids=expected_batches)
    require(finite(max_measured_seconds) and max_measured_seconds > 0,
            'no calibrated timing threshold')
    return dict(work_checks_pass=True, bundle_authentic=True, phases=checked,
                training=training,
                performance_pass=checked[1]['elapsed_seconds'] <= max_measured_seconds,
                scope='Valid only with independently collected records and trusted calibrated policy')

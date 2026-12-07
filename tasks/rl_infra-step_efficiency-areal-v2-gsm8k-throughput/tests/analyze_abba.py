"""Offline calibration report, NOT an independent or calibrated grader.

Reject incomplete experiments. Report token totals beside timing: matched prompts
do not imply identical stochastic outputs. Never infer quality parity from speed.
"""
import argparse
import json
import math
from pathlib import Path
import statistics

SHAS = {
    'base': 'e52cf9d1d0f1a5ef3ea5882808ebedbca4be1962',
    'head': 'bc64d1bdfe1c6e3aed00da7e7b2a9c85d7857743',
}
SAMPLES_PER_GROUP = 8  # Fixed public calibration contract, not report-controlled.
SERVER60_HTTP_SHA256 = '77a0d07df7760b6cbb213737323e82e9ce9d1fd72b0c7b9f90204f3f597e0d7e'


def summarize(records, *, adapted_pair=False):
    if adapted_pair and len(records) != 2:
        raise ValueError('exactly one base then one head required for diagnostic pair')
    if not adapted_pair and (not records or len(records) % 4):
        raise ValueError('complete ABBA blocks required')
    identity = None
    rows = []
    for index, (ledger, phases, audit, warmup_audit) in enumerate(records):
        arm = ['base', 'head', 'head', 'base'][index % 4]
        if (ledger['index'] != (0 if adapted_pair else index) or ledger['arm'] != arm
                or ledger['commit'] != SHAS[arm] or ledger['returncode'] != 0
                or ledger['fresh_controller'] is not True):
            raise ValueError('invalid arm ledger')
        if ledger.get('connection_instrumentation', False):
            raise ValueError('instrumented diagnostic is not a calibrated arm')
        if adapted_pair:
            if (ledger.get('common_server_keepalive_seconds') != 60
                    or ledger.get('adapted_http_file_sha256') != SERVER60_HTTP_SHA256):
                raise ValueError('both diagnostic arms require the exact common server60 adaptation')
            if (ledger['explicit_warmup_groups'], ledger['measured_groups'],
                    ledger['window'], ledger['drain']) != (128, 1319, 128, 16):
                raise ValueError('diagnostic pair must retain the full fixed workload')
        elif ledger.get('common_server_keepalive_seconds') is not None:
            raise ValueError('adapted transport requires separate calibration; not pristine #2055')
        if [p['phase'] for p in phases] != ['warmup', 'measured']:
            raise ValueError('exactly one warmup then one measurement required')
        warmup, measured = phases
        if (any(type(ledger[k]) is not int or ledger[k] < 1
                for k in ('window', 'drain', 'explicit_warmup_groups', 'measured_groups'))
                or ledger['explicit_warmup_groups'] != warmup['groups_expected']
                or ledger['measured_groups'] != measured['groups_expected']):
            raise ValueError('workload differs from launch ledger')
        for phase in phases:
            if (any(type(phase[k]) is not int for k in (
                    'groups_expected', 'groups_submitted', 'groups_completed',
                    'groups_rejected', 'samples_expected'))
                    or phase['groups_expected'] <= 0
                    or phase['samples_expected'] != phase['groups_expected'] * SAMPLES_PER_GROUP
                    or phase['groups_submitted'] != phase['groups_expected']
                    or phase['groups_completed'] != phase['groups_expected']
                    or phase['groups_rejected'] != 0
                    or not math.isfinite(phase['seconds']) or phase['seconds'] <= 0):
                raise ValueError('incomplete work or invalid timing')
        key = (warmup['input_sha256'], warmup['groups_expected'],
               warmup['samples_expected'], measured['input_sha256'],
               measured['groups_expected'], measured['samples_expected'],
               ledger['window'], ledger['drain'])
        if identity is not None and key != identity:
            raise ValueError('input/workload mismatch between arms')
        identity = key
        for phase, phase_audit in [(warmup, warmup_audit), (measured, audit)]:
            expected = phase['samples_expected']
            if (phase_audit['coverage_pass'] is not True
                    or any(phase_audit[k] != 0 for k in ('missing', 'unexpected', 'duplicates',
                                                       'invalid_token_records', 'empty_outputs'))
                    or any(phase_audit[k] != expected for k in ('expected', 'actual', 'reward_covered'))
                    or phase_audit['output_tokens'] <= 0):
                raise ValueError(f"{phase['phase']} sample audit failed")
        rows.append(dict(index=index, arm=arm, seconds=measured['seconds'],
                         warmup_seconds=warmup['seconds'], samples=expected,
                         output_tokens=audit['output_tokens']))
    if adapted_pair:
        return dict(arms=rows, experiment_kind='common-server60-sequential-diagnostic-pair',
                    abba=False, pristine_pr2055=False, calibrated=False,
                    trusted_verifier=False, performance_threshold=None,
                    base_over_head=rows[0]['seconds'] / rows[1]['seconds'],
                    output_token_scope='exported_loss_mask_one_tokens',
                    backend_generated_tokens_verified=False,
                    common_server_keepalive_seconds=60,
                    adapted_http_file_sha256=SERVER60_HTTP_SHA256,
                    warning='Single sequential pair, common adaptation, no repeated/order-balanced calibration; ratio is descriptive only.')
    blocks = []
    for start in range(0, len(rows), 4):
        block = rows[start:start+4]
        base = statistics.mean(r['seconds'] for r in block if r['arm'] == 'base')
        head = statistics.mean(r['seconds'] for r in block if r['arm'] == 'head')
        blocks.append(dict(block=start//4, base_mean_seconds=base,
                           head_mean_seconds=head, base_over_head=base/head))
    return dict(arms=rows, blocks=blocks, performance_threshold=None,
                output_token_scope='exported_loss_mask_one_tokens',
                backend_generated_tokens_verified=False,
                calibrated=False, trusted_verifier=False,
                warning='Equal inputs do not prove equal output tokens or quality.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--adapted-pair', action='store_true',
                        help='Read base/ and head/ single-arm runs; diagnostic only, never ABBA')
    args = parser.parse_args()
    records = []
    roots = [args.run / arm for arm in ('base', 'head')] if args.adapted_pair else [args.run]
    for run_root in roots:
        ledger = [json.loads(line) for line in (run_root / 'arms.jsonl').read_text().splitlines()]
        if args.adapted_pair and len(ledger) != 1:
            raise ValueError('one recorded arm per diagnostic directory required')
        for row in ledger:
            root = run_root / f"{row['index']:02d}-{row['arm']}"
            phases = [json.loads(line) for line in (root / 'eval-probe.jsonl').read_text().splitlines()]
            records.append((row, phases, json.loads((root / 'sample-audit.json').read_text()),
                            json.loads((root / 'warmup-audit.json').read_text())))
    print(json.dumps(summarize(records, adapted_pair=args.adapted_pair), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

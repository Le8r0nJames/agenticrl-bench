"""Descriptive export profile, including invalid arms; never performance scoring."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from audit_samples import audit, validate_phase_partition


def profile(summary, rows):
    tasks = set(summary['task_ids'])
    selected = [row for row in rows if row['task_id'] in tasks]
    coverage = audit(summary, selected)
    lengths, rewards = [], []
    for row in selected:
        rle = row.get('version_rle')
        if isinstance(rle, list) and all(isinstance(p, list) and len(p) == 2
                                       and type(p[1]) is int and p[1] >= 0 for p in rle):
            lengths.append(sum(p[1] for p in rle))
        reward = row.get('reward')
        if type(reward) in (int, float) and math.isfinite(reward):
            rewards.append(reward)
    lengths.sort()
    per_group = Counter(row['task_id'] for row in selected)
    n = summary['samples_expected'] // len(summary['task_ids'])
    return dict(
        phase=summary['phase'], seconds=summary['seconds'], coverage=coverage,
        performance_eligible=coverage['coverage_pass'],
        token_count=coverage['output_tokens'],
        token_length_mean=statistics.mean(lengths) if lengths else None,
        token_length_p50=statistics.median(lengths) if lengths else None,
        token_length_p95=lengths[math.ceil(len(lengths) * .95) - 1] if lengths else None,
        token_length_max=max(lengths) if lengths else None,
        p95_method='nearest rank',
        exported_reward_mean=statistics.mean(rewards) if rewards else None,
        groups_with_wrong_row_count=[dict(task_id=task, expected=n, actual=per_group[task])
                                     for task in summary['task_ids'] if per_group[task] != n],
        backend_identity_verified=False,
        caveat=('Descriptive only: reward is conditional on exported finite scores, '
                'not all initiated requests. Full coverage alone does not establish '
                'a calibrated speed threshold or trusted backend identity.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--dump-root', type=Path, required=True)
    parser.add_argument('--phase', choices=['warmup', 'measured'], default='measured')
    args = parser.parse_args()
    if not args.dump_root.is_dir():
        raise ValueError('dump directory does not exist; do not interpret a wrong path as zero work')
    summaries = [json.loads(line) for line in args.summary.read_text().splitlines()]
    rows = []
    for path in sorted(args.dump_root.rglob('*.jsonl')):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line)
    validate_phase_partition(summaries, rows)
    summary, = [p for p in summaries if p['phase'] == args.phase]
    print(json.dumps(profile(summary, rows), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

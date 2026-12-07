"""Read-only live feedback; never interprets in-flight rows as coverage proof."""
import argparse
from collections import Counter
import json
from pathlib import Path


def complete_lines(path):
    """Count newline-terminated records without loading trajectory text into RAM."""
    count = 0
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            count += chunk.count(b'\n')
    return count


def snapshot(root):
    ledger = root / 'eval-probe.jsonl'
    phases = []
    if ledger.exists():
        # Only complete lines; a concurrent writer may not have flushed its tail.
        for line in ledger.read_bytes().splitlines(keepends=True):
            if not line.endswith(b'\n'):
                continue
            row = json.loads(line)
            phases.append({k: row[k] for k in ('phase', 'seconds', 'groups_expected',
                           'groups_completed', 'groups_rejected', 'samples_expected')
                           if k in row})
    roots = list((root / 'results/logs').glob('*/gsm8k-throughput-2b300/fresh/eval-rollout'))
    counts = Counter()
    for directory in roots:
        for path in directory.rglob('*.jsonl'):
            counts[complete_lines(path)] += 1
    errors = Counter()
    log = root / 'controller.log'
    if log.exists():
        with log.open(errors='replace') as stream:
            for line in stream:
                for marker in ('Agent task failed', 'APIConnectionError', 'Traceback', ' ERROR:'):
                    if marker in line:
                        errors[marker] += 1
    return dict(completed_phase_ledgers=phases,
                trajectory_roots=len(roots), trajectory_files=sum(counts.values()),
                newline_terminated_rows=sum(n * files for n, files in counts.items()),
                files_by_row_count=dict(sorted(counts.items())),
                log_marker_occurrences=dict(errors),
                coverage_verified=False, performance_eligible=False,
                caveat='Non-atomic live snapshot. Row counts are not identity audits; '
                       'in-flight groups are not missing samples. Log markers may overlap '
                       'or be duplicated and are not unique failure counts.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm-root', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(snapshot(args.arm_root), indent=2))


if __name__ == '__main__':
    main()

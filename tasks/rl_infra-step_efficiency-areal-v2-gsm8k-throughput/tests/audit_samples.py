"""Audit exported rows against a controller submission ledger, never group count.

Dump sample_idx is compacted after partial failures; exact coverage is mandatory
before calling those indices complete. Not a substitute for trusted request logs.
version_rle counts exported loss-mask-one tokens, not every token the backend
generated (for example, discarded/retried outputs are absent).
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def audit(summary, rows):
    tasks = summary['task_ids']
    expected_count = summary['samples_expected']
    if (not tasks or any(type(t) is not int or t < 0 for t in tasks)
            or len(set(tasks)) != len(tasks)
            or type(expected_count) is not int or expected_count <= 0
            or expected_count % len(tasks)):
        raise ValueError('invalid submission ledger')
    n = expected_count // len(tasks)
    expected = {(t, i) for t in tasks for i in range(n)}
    task_set = set(tasks)
    selected = [r for r in rows if r['task_id'] in task_set]
    if any(type(r['task_id']) is not int or type(r['sample_idx']) is not int
           or r['sample_idx'] < 0 for r in selected):
        raise ValueError('noninteger or negative sample identity')
    keys = Counter((r['task_id'], r['sample_idx']) for r in selected)
    actual = set(keys)
    tokens = reward_count = invalid_tokens = empty_outputs = 0
    for row in selected:
        reward = row.get('reward')
        reward_count += type(reward) in (int, float) and math.isfinite(reward)
        rle = row.get('version_rle')
        if not isinstance(rle, list) or not all(
            isinstance(pair, list) and len(pair) == 2 and
            type(pair[1]) is int and pair[1] >= 0 for pair in rle
        ):
            invalid_tokens += 1
        else:
            row_tokens = sum(pair[1] for pair in rle)
            tokens += row_tokens
            empty_outputs += row_tokens == 0
    result = dict(expected=expected_count, actual=len(selected),
                  missing=len(expected-actual), unexpected=len(actual-expected),
                  duplicates=sum(count-1 for count in keys.values()),
                  reward_covered=reward_count, output_tokens=tokens,
                  output_token_scope='exported_loss_mask_one_tokens',
                  invalid_token_records=invalid_tokens, empty_outputs=empty_outputs)
    result['coverage_pass'] = (
        result['missing'] == result['unexpected'] == result['duplicates'] == 0
        and len(selected) == expected_count == reward_count
        and invalid_tokens == empty_outputs == 0 and tokens > 0
        and summary['groups_rejected'] == 0
    )
    return result


def validate_phase_partition(summaries, rows):
    """Do not silently discard rows outside both recorded measurement phases."""
    if [s['phase'] for s in summaries] != ['warmup', 'measured']:
        raise ValueError('exactly warmup and measured ledgers required')
    ids = [t for summary in summaries for t in summary['task_ids']]
    if any(type(t) is not int or t < 0 for t in ids) or len(ids) != len(set(ids)):
        raise ValueError('task identity is invalid or reused across phases')
    known = set(ids)
    if any(type(row.get('task_id')) is not int or row['task_id'] not in known
           for row in rows):
        raise ValueError('exported row outside recorded phase task IDs')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--summary', required=True)
    p.add_argument('--dump-root', required=True)
    p.add_argument('--phase', choices=['warmup', 'measured'], default='measured')
    args = p.parse_args()
    summaries = [json.loads(x) for x in Path(args.summary).read_text().splitlines()]
    summary, = [s for s in summaries if s['phase'] == args.phase]
    rows = []
    for path in sorted(Path(args.dump_root).rglob('*.jsonl')):
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line)
    validate_phase_partition(summaries, rows)
    result = audit(summary, rows)
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result['coverage_pass'] else 1)


if __name__ == '__main__':
    main()

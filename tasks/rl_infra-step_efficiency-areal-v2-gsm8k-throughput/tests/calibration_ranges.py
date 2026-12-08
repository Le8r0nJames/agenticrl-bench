"""Describe independently accepted, fresh-process full-run timings (not a grader).

Input JSON: one object per independent run in a list; do not pass individual
steps as independent repeats. Validate workload/receipts before using this
utility. No thresholds, GPU authorization or benchmark score are produced.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def summarize(rows):
    grouped, seen = {}, set()
    for row in rows:
        run, scenario, arm = (row[k] for k in ('run_id', 'scenario', 'arm'))
        if not isinstance(run, str) or not run or run in seen:
            raise ValueError('missing or reused run identity')
        seen.add(run)
        if scenario not in ('gsm8k', 'geometry3k') or arm not in ('v1', 'initial', 'repaired'):
            raise ValueError('unknown scenario or arm')
        a, b = row['rollout_seconds'], row['step_seconds']
        if not all(type(x) in (float, int) and math.isfinite(x) for x in (a, b)) or not 0 < a <= b:
            raise ValueError('invalid full-run timing')
        grouped.setdefault((scenario, arm), []).append((a, b))
    result = {}
    for scenario in ('gsm8k', 'geometry3k'):
        result[scenario] = {}
        for i, metric in enumerate(('rollout_seconds', 'step_seconds')):
            arms = {}
            for arm in ('v1', 'initial', 'repaired'):
                values = [r[i] for r in grouped.get((scenario, arm), [])]
                if len(values) < 2:
                    raise ValueError(f'need independent repeats: {scenario}/{arm}')
                arms[arm] = dict(n=len(values), low=min(values), median=median(values), high=max(values))
            gap = arms['initial']['low'] - max(arms['v1']['high'], arms['repaired']['high'])
            result[scenario][metric] = dict(arms=arms, observed_gap_seconds=gap,
                strictly_separated_in_observed_runs=gap > 0)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    print(json.dumps(summarize(json.loads(parser.parse_args().runs.read_text())), indent=2))

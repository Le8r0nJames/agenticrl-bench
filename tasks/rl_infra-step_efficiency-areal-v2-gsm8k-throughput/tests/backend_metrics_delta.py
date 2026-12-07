"""Compare retained SGLang counter snapshots; not a trusted request audit.

Exporter lag, resets and unmatched series preclude treating absolute counters as
workload totals. Even matching deltas do not establish request/result identity.
"""
import argparse
import json
import math
from pathlib import Path
import re

COUNTERS = ('sglang:num_requests_total', 'sglang:generation_tokens_total')


def parse(text):
    counters = {name: {} for name in COUNTERS}
    for line in text.splitlines():
        for name in COUNTERS:
            if not (line.startswith(name + '{') or line.startswith(name + ' ')):
                continue
            match = re.fullmatch(re.escape(name) + r'(\{.*\})?\s+(\S+)', line)
            if not match:
                raise ValueError('unsupported counter exposition')
            labels, value = match.group(1) or '', float(match.group(2))
            if labels in counters[name] or not math.isfinite(value) or value < 0:
                raise ValueError('duplicate, negative or nonfinite counter')
            counters[name][labels] = value
    if any(not values for values in counters.values()):
        raise ValueError('required counter missing')
    return counters


def delta(before, after):
    result = {}
    for name in COUNTERS:
        if before[name].keys() != after[name].keys():
            raise ValueError('counter series changed across phase')
        differences = [after[name][key] - value for key, value in before[name].items()]
        if any(value < 0 for value in differences):
            raise ValueError('counter reset across phase')
        result[name] = sum(differences)
    return dict(deltas=result, scope='Backend counter snapshots, outside phase timer',
                request_identity_verified=False, exporter_lag_possible=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--before', type=Path, required=True)
    p.add_argument('--after', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(delta(parse(args.before.read_text()), parse(args.after.read_text())),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

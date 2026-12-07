"""Extract StatsLogger tables; retain original logs as authoritative evidence.

Step completion and finite gradients are smoke evidence, not proof that candidate
weights or optimizer state were independently verified by a trusted grader.
"""
import argparse
import json
import math
from pathlib import Path
import re

ANSI = re.compile(r'\x1b\[[0-9;]*m')
STEP = re.compile(r'StatsLogger INFO: Epoch .*?Train step (\d+)/\d+ done\.')
KEYS = {
    'timeperf/rollout', 'timeperf/recompute_logp', 'timeperf/compute_advantage',
    'timeperf/train_step', 'timeperf/update_weights', 'timeperf/eval',
    'ppo_actor/n_groups', 'ppo_actor/n_seqs', 'ppo_actor/n_tokens',
    'ppo_actor/n_valid_tokens', 'ppo_actor/update/grad_norm',
    'ppo_actor/update/actor_loss/avg', 'rollout/reward', 'rollout/accepted',
}


def extract(text):
    steps = []
    current = None
    for line in ANSI.sub('', text).splitlines():
        match = STEP.search(line)
        if match:
            step = int(match.group(1))
            if steps and step <= steps[-1]['completed_step_1based']:
                raise ValueError('Repeated or nonmonotonic step; split attempts before analysis')
            current = dict(completed_step_1based=step, completion_log_line=line, metrics={})
            steps.append(current)
        elif current is not None and '│' in line:
            fields = [part.strip() for part in line.split('│')[1:-1]]
            for key, raw in zip(fields[::2], fields[1::2]):
                if key in KEYS:
                    value = float(raw)
                    if not math.isfinite(value):
                        raise ValueError('Nonfinite training metric')
                    if key in current['metrics']:
                        raise ValueError('Duplicate metric in a step')
                    current['metrics'][key] = value
    return steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument('log', type=Path)
    args = p.parse_args()
    steps = extract(args.log.read_text())
    print(json.dumps(dict(source=str(args.log), steps=steps,
        source_precision='rounded StatsLogger console table',
        timing='timeperf phases; rollout may overlap prefetch and is not standalone throughput',
        trusted_optimizer_state_verification=False), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

"""CPU-only config generation and actual public base/head schema checks.

Uses the active interpreter for both versions; never starts Ray or allocates GPU.
Retains generated YAML and parser output in a new output directory.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

CHECK = '''
import json, sys
from areal.api.cli_args import GRPOConfig, load_expr_config
c, _ = load_expr_config(['--config', sys.argv[1]], GRPOConfig)
assert c.actor._version == c.rollout._version == 'v2'
assert c.actor.backend == 'fsdp:d1p1t1'
assert c.rollout.backend == 'sglang:d1p1t1'
assert c.cluster.n_nodes == 1 and c.cluster.n_gpus_per_node == 2
assert c.actor.attn_impl == 'sdpa'
assert c.sglang.attention_backend == 'flashinfer'
assert c.train_dataset.batch_size == 128 and c.gconfig.n_samples == 8
assert c.total_train_steps == 3
assert c.actor.workers_ready_timeout == c.rollout.workers_ready_timeout == 300.0
assert c.evaluator.eval_before_train == (sys.argv[2] == 'eval')
print(json.dumps(dict(mode=sys.argv[2], parsed=True, gpu_started=False)))
'''


def main():
    raise SystemExit('BLOCKED: historical FSDP checks are not colocated configuration acceptance')
    p = argparse.ArgumentParser()
    for flag in ['base', 'head', 'model-dir', 'data-dir', 'output']:
        p.add_argument('--' + flag, type=Path, required=True)
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    provenance = json.loads((here / 'provenance.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    normalized = {}
    results = []
    for arm in ['base', 'head']:
        repo = getattr(args, arm).resolve()
        sha = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        if sha != provenance[arm]:
            raise ValueError(f'{arm} source mismatch: {sha}')
        if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True):
            raise ValueError(f'{arm} checkout is not clean')
        for mode in ['train', 'eval']:
            config = (args.output / f'{arm}-{mode}.yaml').resolve()
            # The fixed recipe always comes from base, even when head is a
            # standalone shallow clone without the base commit object.
            subprocess.run([sys.executable, str(here / 'prepare_config.py'),
                            '--repo', str(args.base.resolve()), '--model-dir', str(args.model_dir.resolve()),
                            '--data-dir', str(args.data_dir.resolve()),
                            '--output-root', str((args.output / f'{arm}-{mode}-results').resolve()),
                            '--output', str(config), '--mode', mode], check=True)
            parsed = yaml.safe_load(config.read_text())
            parsed['cluster']['fileroot'] = '<OUTPUT>'
            parsed['cluster']['name_resolve']['nfs_record_root'] = '<OUTPUT>/names'
            if mode in normalized and normalized[mode] != parsed:
                raise ValueError(f'{mode} configs differ beyond output paths')
            normalized[mode] = parsed
            env = dict(os.environ, PYTHONPATH=str(repo), PYTHONNOUSERSITE='1',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
            run = subprocess.run([sys.executable, '-c', CHECK, str(config), mode],
                                 env=env, text=True, capture_output=True, timeout=180)
            (args.output / f'{arm}-{mode}.log').write_text(run.stdout + run.stderr)
            results.append(dict(arm=arm, mode=mode, commit=sha, returncode=run.returncode))
            run.check_returncode()
    (args.output / 'result.json').write_text(json.dumps(dict(
        checks=results, equal_except_output_paths=True, gpu_validation=False), indent=2) + '\n')
    print(json.dumps(results))


if __name__ == '__main__':
    main()

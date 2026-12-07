"""Sequential fresh-process ABBA on an already allocated two-GPU host.

This launcher never acquires GPUs. Both checkouts use the same Python environment.
Only calibrated, audited measured intervals should feed the future verifier.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = 'e52cf9d1d0f1a5ef3ea5882808ebedbca4be1962'
HEAD = 'bc64d1bdfe1c6e3aed00da7e7b2a9c85d7857743'


def check_source(repo, sha, keepalive_adaptation=False):
    actual = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True)
    if actual != sha:
        raise ValueError(f'wrong source commit: {repo}')
    if not keepalive_adaptation:
        if dirty:
            raise ValueError(f'checkout must be clean: {repo}')
        return None
    path = 'areal/infra/utils/http.py'
    if dirty != f' M {path}\n':
        raise ValueError('common adaptation must be the only worktree modification')
    original = subprocess.check_output(['git', '-C', str(repo), 'show', f'HEAD:{path}'])
    needle = b'        "limit_concurrency": UVICORN_LIMIT_CONCURRENCY,\n'
    if original.count(needle) != 1:
        raise ValueError('unexpected shared server configuration')
    expected = original.replace(needle, needle + b'        "timeout_keep_alive": 60,\n')
    content = (repo / path).read_bytes()
    if content != expected:
        raise ValueError('common adaptation content differs')
    return hashlib.sha256(content).hexdigest()


def require_idle_gpus(evidence, timeout=30):
    """Observe cleanup, never kill arbitrary CUDA processes; outside timing."""
    deadline = time.monotonic() + timeout
    with evidence.open('x', buffering=1) as log:
        while True:
            result = subprocess.run(
                ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                 '--format=csv,noheader,nounits'],
                text=True, capture_output=True, timeout=10, check=True,
            )
            rows = [line for line in result.stdout.splitlines() if line.strip()]
            log.write(json.dumps(dict(time_unix=time.time(), processes=rows)) + '\n')
            if not rows:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError('GPU processes remain; refusing to contaminate the next arm')
            time.sleep(1)


def main():
    raise SystemExit('BLOCKED: this auxiliary eval ABBA is not colocated full-GRPO acceptance')
    # Historical implementation retained below; frozen experiment copies are unchanged.
    p = argparse.ArgumentParser()
    p.add_argument('--base', required=True, type=Path)
    p.add_argument('--head', required=True, type=Path)
    p.add_argument('--model-dir', required=True, type=Path)
    p.add_argument('--data-dir', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--blocks', type=int, default=2)
    p.add_argument('--single-arm', choices=['base', 'head'],
                   help='Diagnostic single-arm retry, not an ABBA block; requires --blocks 1')
    p.add_argument('--diagnose-connections', action='store_true',
                   help='Unscored exception-chain observation; requires --single-arm')
    p.add_argument('--server-keepalive60-adaptation', action='store_true',
                   help='Require the exact common server timeout patch in both checkouts; not pristine #2055')
    p.add_argument('--arm-timeout', type=int, default=900)
    p.add_argument('--groups', type=int, default=1319)
    p.add_argument('--warmup-groups', type=int, default=128)
    p.add_argument('--window', type=int, default=128)
    p.add_argument('--drain', type=int, default=16)
    p.add_argument('--diagnose-incomplete-arms', action='store_true',
                   help='Retain invalid coverage and finish the comparison, then fail; never certify incomplete arms')
    args = p.parse_args()
    if args.single_arm and args.blocks != 1:
        p.error('single-arm diagnostic requires --blocks 1')
    if args.diagnose_connections and not args.single_arm:
        p.error('connection instrumentation requires a single diagnostic arm')
    if any(value < 1 for value in (args.blocks, args.arm_timeout, args.groups,
                                  args.warmup_groups, args.window, args.drain)):
        p.error('positive blocks, timeout and workload parameters required')
    if max(args.groups, args.warmup_groups) > 1319:
        p.error('workload exceeds the pinned GSM8K test split')
    adaptation_hashes = {}
    for name, repo, sha in [('base', args.base, BASE), ('head', args.head, HEAD)]:
        adaptation_hashes[name] = check_source(repo, sha, args.server_keepalive60_adaptation)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'workload.json').write_text(json.dumps(dict(
        groups=args.groups, warmup_groups=args.warmup_groups, window=args.window,
        drain=args.drain, blocks=args.blocks, arm_timeout=args.arm_timeout,
        split='test', selection='first N in unshuffled pinned dataset order',
        full_test_split=args.groups == 1319,
        role='calibration only; changing this does not change a grading threshold',
        diagnose_incomplete_arms=args.diagnose_incomplete_arms,
        design='single-arm-diagnostic' if args.single_arm else 'ABBA',
        single_arm=args.single_arm,
        connection_instrumentation=args.diagnose_connections,
        common_server_keepalive_seconds=60 if args.server_keepalive60_adaptation else None,
        adapted_http_file_sha256=adaptation_hashes,
    ), indent=2) + '\n')
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / 'verify_environment.py'), '--require-gpu'], check=True)
    ledger = args.output / 'arms.jsonl'
    invalid_coverage = []
    sequence = [args.single_arm] if args.single_arm else ['base', 'head', 'head', 'base'] * args.blocks
    for index, arm in enumerate(sequence):
        repo, sha = (args.base, BASE) if arm == 'base' else (args.head, HEAD)
        root = args.output / f'{index:02d}-{arm}'
        root.mkdir()
        require_idle_gpus(root / 'gpu-before.jsonl')
        config = root / 'train.yaml'
        subprocess.run([sys.executable, str(here / 'prepare_config.py'), '--repo', str(args.base),
                        '--model-dir', str(args.model_dir.resolve()), '--data-dir', str(args.data_dir.resolve()),
                        '--output-root', str((root / 'results').resolve()), '--output', str(config),
                        '--mode', 'eval'], check=True)
        env = dict(os.environ, PYTHONPATH=str(repo.resolve()),
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   AREAL_ALLOW_DEFAULT_ADMIN_KEY='1')
        # Isolated pod only: never attach this launcher to somebody else's Ray.
        # Worker subprocesses inherit the Ray head's cwd. Python -m/-c searches
        # that directory before PYTHONPATH: starting from another checkout can
        # silently run base services with a head controller.
        subprocess.run(['ray', 'start', '--head', '--num-gpus=2', '--disable-usage-stats'],
                       cwd=repo.resolve(), env=env, check=True)
        started = time.time()
        rc = None
        driver = [str(here / 'eval_arm.py')]
        if args.diagnose_connections:
            driver = [str(here / 'diagnose_connections.py'),
                      '--output', str((root / 'connection-errors.jsonl').resolve()),
                      '--driver', str(here / 'eval_arm.py'), '--']
        try:
            subprocess.run([sys.executable, str(here / 'attest_worker_source.py'),
                            '--repo', str(repo.resolve()),
                            '--output', str((root / 'worker-source.json').resolve())],
                           cwd=repo.resolve(), env=env, check=True, timeout=180)
            with (root / 'controller.log').open('x') as log:
                result = subprocess.run(['timeout', '--signal=TERM', '--kill-after=30', str(args.arm_timeout),
                                         sys.executable, *driver, '--config', str(config.resolve()),
                                         '--output', str((root / 'eval-probe.jsonl').resolve()),
                                         '--groups', str(args.groups),
                                         '--warmup-groups', str(args.warmup_groups),
                                         '--window', str(args.window), '--drain', str(args.drain)],
                                        cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
                rc = result.returncode
        finally:
            subprocess.run(['ray', 'stop', '--force'], env=env, check=True)
            with ledger.open('a') as f:
                f.write(json.dumps(dict(index=index, arm=arm, commit=sha, returncode=rc,
                                        start_unix=started, end_unix=time.time(),
                                        fresh_controller=True,
                                        connection_instrumentation=args.diagnose_connections,
                                        common_server_keepalive_seconds=60 if args.server_keepalive60_adaptation else None,
                                        adapted_http_file_sha256=adaptation_hashes[arm],
                                        explicit_warmup_groups=args.warmup_groups,
                                        measured_groups=args.groups,
                                        window=args.window, drain=args.drain)) + '\n')
        if rc != 0:
            raise SystemExit(f'arm {index} failed ({rc}); stopped without retry')
        require_idle_gpus(root / 'gpu-after.jsonl')
        dump_dirs = list((root / 'results' / 'logs').glob('*/gsm8k-throughput-2b300/fresh/eval-rollout'))
        if len(dump_dirs) != 1:
            raise RuntimeError(f'expected exactly one eval trajectory root, found {dump_dirs}')
        for phase, filename in [('warmup', 'warmup-audit.json'), ('measured', 'sample-audit.json')]:
            with (root / filename).open('x') as audit_log:
                audit_result = subprocess.run([sys.executable, str(here.parent / 'tests/audit_samples.py'),
                                '--summary', str(root / 'eval-probe.jsonl'), '--phase', phase,
                                '--dump-root', str(dump_dirs[0])], stdout=audit_log)
            with (args.output / 'coverage-ledger.jsonl').open('a') as coverage_log:
                coverage_log.write(json.dumps(dict(index=index, arm=arm, phase=phase,
                                                   audit_returncode=audit_result.returncode)) + '\n')
            if audit_result.returncode:
                invalid_coverage.append(dict(index=index, arm=arm, phase=phase))
                if not args.diagnose_incomplete_arms:
                    raise SystemExit(f'arm {index} {phase} coverage failed; stopped without retry')
            # Diagnostic counters, not a replacement for per-sample auditing.
            for before in sorted(root.glob(f'{phase}-before-backend-*.prom')):
                after = before.with_name(before.name.replace('-before-', '-after-', 1))
                report = before.with_name(before.name.replace('-before-', '-delta-', 1)).with_suffix('.json')
                with report.open('x') as metrics_log:
                    subprocess.run([sys.executable, str(here.parent / 'tests/backend_metrics_delta.py'),
                                    '--before', str(before), '--after', str(after)],
                                   stdout=metrics_log, check=True)
    if invalid_coverage:
        raise SystemExit('Diagnostic sequence finished with invalid coverage: ' + json.dumps(invalid_coverage))


if __name__ == '__main__':
    main()

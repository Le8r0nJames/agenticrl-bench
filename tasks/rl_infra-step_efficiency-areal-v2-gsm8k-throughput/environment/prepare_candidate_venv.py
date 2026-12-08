"""Prepare a NEW shared-path venv without inheriting an image's Python packages.

CPU/package preparation only. TE and model/runtime acceptance remain separate.
Never modifies a frozen experiment venv or starts Ray/CUDA/training.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prefix', required=True, type=Path)
    p.add_argument('--cache', required=True, type=Path)
    p.add_argument('--uv', default='uv')
    args = p.parse_args()
    if not args.prefix.is_absolute() or not args.cache.is_absolute():
        p.error('absolute prefix and cache paths required')
    # Creating exclusively prevents a second run from mutating a previous snapshot.
    args.prefix.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    locks = ['requirements.lock', 'wheel-constraints.txt', 'kernel-cu130.lock',
             'awex-imports.lock', 'fla.lock']
    identity = {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in locks}
    venv = args.prefix / 'venv'
    python = venv / 'bin/python'
    common = [args.uv, '--system-certs', '--cache-dir', str(args.cache)]
    # Pod mounts include the shared prefix, not the submitting user's home.
    # uv's default managed interpreter directory would leave a dangling symlink.
    interpreter_root = args.prefix / 'python'
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(interpreter_root))
    stages = [('create', common + ['venv', '--python', '3.12.12', '--managed-python', str(venv)])]
    for name in ['requirements.lock', 'kernel-cu130.lock', 'awex-imports.lock', 'fla.lock']:
        command = common + ['pip', 'install', '--python', str(python), '--require-hashes',
                            '--no-deps', '--link-mode', 'copy', '--index-url',
                            'https://pypi.org/simple', '-r', str(here / name)]
        if name == 'requirements.lock':
            command += ['-c', str(here / 'wheel-constraints.txt')]
        stages.append((name, command))
    report = dict(status='preparing', lock_sha256=identity, stages=[],
                  gpu_started=False, runtime_accepted=False,
                  outstanding=['mbridge source build', 'TE dependency closure and native extension',
                               'model/ABI/GPU/full-cycle acceptance'])
    target = args.prefix / 'preparation.json'
    target.write_text(json.dumps(report, indent=2) + '\n')
    for name, command in stages:
        started = time.monotonic()
        with (args.prefix / (name + '.log')).open('x') as output:
            result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, env=env)
        report['stages'].append(dict(stage=name, returncode=result.returncode,
                                     seconds=time.monotonic() - started))
        report['status'] = 'failed' if result.returncode else 'preparing'
        target.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report['stages'][-1]), flush=True)
        if result.returncode:
            return result.returncode
        if name == 'create':
            resolved = python.resolve()
            if not resolved.is_file() or not resolved.is_relative_to(interpreter_root.resolve()):
                report['status'] = 'failed_interpreter_outside_shared_prefix'
                target.write_text(json.dumps(report, indent=2) + '\n')
                return 1
            report['interpreter'] = str(resolved)
    report['status'] = 'python_packages_prepared_native_training_incomplete'
    target.write_text(json.dumps(report, indent=2) + '\n')
    print(report['status'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

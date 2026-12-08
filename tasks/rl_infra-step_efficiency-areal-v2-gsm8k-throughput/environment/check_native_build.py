"""Check a proposed native-extension builder before installing or compiling.

No CUDA context or model is created. Passing is not TE ABI/kernel acceptance.
The workspace's host compiler must not silently replace the target toolchain.
"""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import shutil
import subprocess


def assess(torch_version, nvcc_output, free_bytes, minimum_gib):
    torch_cuda = re.search(r'\+cu(\d{2})(\d+)$', torch_version)
    compiler = re.search(r'release (\d+)\.(\d+)', nvcc_output)
    problems = []
    if torch_version != '2.9.1+cu129':
        problems.append('Torch differs from the frozen target')
    expected = tuple(map(int, torch_cuda.groups())) if torch_cuda else None
    actual = tuple(map(int, compiler.groups())) if compiler else None
    if expected is None or actual != expected:
        problems.append('nvcc major/minor must match the target Torch CUDA build')
    if free_bytes < minimum_gib * 1024**3:
        problems.append('insufficient free build space for the selected reserve')
    return dict(ready=not problems, problems=problems, torch_version=torch_version,
                compiler_cuda=actual, free_gib=free_bytes / 1024**3,
                minimum_free_gib=minimum_gib, gpu_validated=False,
                scope='Toolchain and space precheck only; extension deps/build/kernel checks remain')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--site-packages', type=Path, required=True)
    p.add_argument('--nvcc', type=Path, required=True)
    p.add_argument('--build-directory', type=Path, required=True)
    p.add_argument('--minimum-free-gib', type=int, default=20)
    args = p.parse_args()
    if args.minimum_free_gib < 1:
        p.error('positive space reserve required')
    distributions = list(metadata.distributions(path=[str(args.site_packages)]))
    matches = [d.version for d in distributions if d.metadata['Name'].lower() == 'torch']
    if len(matches) != 1:
        p.error('expected exactly one Torch distribution')
    run = subprocess.run([str(args.nvcc), '--version'], capture_output=True, text=True,
                         timeout=15, check=True)
    report = assess(matches[0], run.stdout, shutil.disk_usage(args.build_directory).free,
                    args.minimum_free_gib)
    print(json.dumps(report))
    return 0 if report['ready'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

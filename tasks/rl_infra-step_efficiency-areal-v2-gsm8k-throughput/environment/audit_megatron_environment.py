"""Read installed distribution metadata without importing or initializing CUDA.

Presence is not ABI/kernel acceptance. No package is installed or upgraded.
Run against a selected site-packages directory, including on a CPU build host.
"""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import re

REQUIRED = ('torch', 'sglang', 'sglang-kernel', 'awex', 'megatron-core',
            'mbridge', 'transformers', 'torch-memory-saver',
            'transformer-engine', 'transformer-engine-torch', 'flash-linear-attention')


def summarize(distributions):
    installed = {}
    for name, version in distributions:
        normalized = re.sub(r'[-_.]+', '-', name).lower()
        if normalized in installed:
            raise ValueError('duplicate distribution identity: ' + normalized)
        installed[normalized] = version
    missing = [name for name in REQUIRED if name not in installed]
    return dict(required_versions={name: installed.get(name) for name in REQUIRED},
                missing_distributions=missing, metadata_complete=not missing,
                gpu_validated=False, abi_validated=False,
                note='mbridge route, nondeterministic Qwen3.5 GDN; no candidate acceptance from metadata')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--site-packages', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if not args.site_packages.is_dir():
        p.error('site-packages directory does not exist')
    report = summarize((d.metadata['Name'], d.version)
                       for d in metadata.distributions(path=[str(args.site_packages)]))
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report))
    return 0 if report['metadata_complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

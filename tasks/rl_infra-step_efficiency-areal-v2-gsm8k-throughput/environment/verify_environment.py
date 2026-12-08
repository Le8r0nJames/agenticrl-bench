"""Fail closed on runtime drift before a timed arm; no GPU allocation performed."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import sys

EXPECTED = {'torch': '2.9.1+cu129', 'sglang': '0.5.10.post1',
            'sglang-kernel': '0.4.1+cu130', 'megatron-core': '0.19.0',
            'mbridge': '0.15.1',
            'transformers': '5.3.0', 'httpx': '0.28.1', 'httpcore': '1.0.9',
            'ray': '2.55.1', 'torch-memory-saver': '0.0.9'}


def normalized_versions(items):
    versions = {}
    for name, version in items:
        name = re.sub(r'[-_.]+', '-', name).lower()
        if name in versions:
            raise RuntimeError(f'duplicate installed distribution: {name}')
        versions[name] = version
    return versions


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--require-gpu', action='store_true')
    p.add_argument('--profile', choices=('auxiliary', 'colocated'), default='auxiliary')
    args = p.parse_args()
    filename = ('colocated-distributions.json' if args.profile == 'colocated'
                else 'calibration-distributions.json')
    snapshot = json.loads(Path(__file__).with_name(filename).read_text())
    if sys.version.split()[0] != snapshot['python']:
        raise RuntimeError('Python version differs from calibration')
    expected_all = normalized_versions(snapshot['distributions'].items())
    actual_all = normalized_versions((d.metadata['Name'], d.version)
                                     for d in metadata.distributions())
    drift = {name: {'expected': expected_all.get(name), 'actual': actual_all.get(name)}
             for name in expected_all.keys() | actual_all.keys()
             if expected_all.get(name) != actual_all.get(name)}
    if drift:
        raise RuntimeError(f'full distribution inventory differs: {drift}')
    versions = {name: metadata.version(name) for name in EXPECTED}
    if versions != EXPECTED:
        raise RuntimeError(f'runtime differs from calibration pins: {versions}')
    prefix = Path(sys.prefix).resolve()
    unexpected = [path for path in sys.path if 'site-packages' in path
                  and not Path(path).resolve().is_relative_to(prefix)]
    if unexpected:
        raise RuntimeError(f'external site-packages leaked into runtime: {unexpected}')
    report = dict(python=sys.version, versions=versions, gpu_verified=False,
                  distribution_count=len(actual_all), full_version_inventory_verified=True,
                  package_file_integrity_verified=False)
    if args.require_gpu:
        import torch
        from triton import knobs
        ptxas = Path(knobs.nvidia.ptxas.path).resolve()
        ptxas_hash = hashlib.sha256(ptxas.read_bytes()).hexdigest()
        if ptxas_hash != '983b0e9283855979f42cebfd80d43f9b6e786eb84f03f7570bf941c4d3a3c461':
            raise RuntimeError('Triton did not select the pinned SM103-capable ptxas')
        report.update(ptxas=str(ptxas), ptxas_sha256=ptxas_hash)
        if torch.cuda.device_count() != 2:
            raise RuntimeError('expected exactly two visible GPUs')
        devices = []
        for i in range(2):
            prop = torch.cuda.get_device_properties(i)
            if (prop.major, prop.minor) != (10, 3) or prop.total_memory < 250 * 1024**3:
                raise RuntimeError(f'not the calibrated Blackwell memory/capability: {prop}')
            devices.append(dict(index=i, name=prop.name, memory_bytes=prop.total_memory,
                                capability=[prop.major, prop.minor]))
        report.update(gpu_verified=True, devices=devices)
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()

"""Fail closed on a mismatched Ray child import before allocating model workers.

This checks an actual Ray task and its Python child, not every future service;
it is diagnostic provenance, not an independent grading trust boundary.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def child_identity():
    code = '''
import hashlib,json,os
from pathlib import Path
import areal
from areal.infra.utils.http import get_default_uvicorn_kwargs
root = Path(areal.__file__).resolve().parent.parent
files = ["areal/__init__.py", "areal/infra/utils/http.py",
         "areal/infra/utils/concurrent.py"]
print(json.dumps(dict(cwd=os.getcwd(), source=str(root),
    uvicorn=get_default_uvicorn_kwargs(),
    sha256={p: hashlib.sha256((root / p).read_bytes()).hexdigest()
            for p in files if (root / p).is_file()})))
'''
    run = subprocess.run([sys.executable, '-c', code], text=True,
                         capture_output=True, check=True, timeout=120)
    return json.loads(run.stdout)


def identities_match(local, worker, expected):
    """Reject incomplete attestations as well as inconsistent imports."""
    required = {'areal/__init__.py', 'areal/infra/utils/http.py'}
    try:
        hashes = worker['sha256']
        return (local == worker
                and Path(worker['source']).resolve() == expected.resolve()
                and Path(worker['cwd']).resolve() == expected.resolve()
                and required <= hashes.keys()
                and all(isinstance(value, str) and len(value) == 64
                        and all(char in '0123456789abcdef' for char in value)
                        for value in hashes.values())
                and isinstance(worker['uvicorn'], dict))
    except (KeyError, TypeError, AttributeError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    expected = args.repo.resolve()
    if args.output.exists():
        p.error('refuse to overwrite evidence')
    import ray
    ray.init(address='auto', log_to_driver=False)
    try:
        local = child_identity()
        worker = ray.get(ray.remote(num_cpus=1)(child_identity).remote(), timeout=150)
        valid = identities_match(local, worker, expected)
        result = dict(expected_source=str(expected), controller_child=local,
                      ray_worker_child=worker, matches=valid,
                      scope='Ray task child; not all service processes')
        with args.output.open('x') as f:
            json.dump(result, f, indent=2)
            f.write('\n')
        if not valid:
            raise RuntimeError('Ray worker source differs; refusing GPU measurement')
    finally:
        ray.shutdown()


if __name__ == '__main__':
    main()

"""CPU-only isolated Ray check of worker subprocess import identity.

Start a private zero-GPU Ray instance from a different checkout, then change
the driver's cwd to the intended checkout. No existing Ray is stopped or reused.
This diagnoses import precedence; it does not attest an ended GPU run.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def child_identity():
    code = """
import json,os
import areal
from areal.infra.utils.http import get_default_uvicorn_kwargs
print(json.dumps(dict(cwd=os.getcwd(), source=areal.__file__,
                     uvicorn=get_default_uvicorn_kwargs())))
"""
    run = subprocess.run([sys.executable, '-c', code], capture_output=True,
                         text=True, check=True, timeout=120)
    return json.loads(run.stdout)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--head-cwd', type=Path, required=True)
    p.add_argument('--driver-cwd', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    head = args.head_cwd.resolve()
    driver = args.driver_cwd.resolve()
    output = args.output.resolve()
    if output.exists():
        p.error('refuse to overwrite evidence')
    for root in (head, driver):
        if not (root / 'areal/__init__.py').is_file():
            p.error('both directories must be AReaL checkouts')
    import ray
    if ray.is_initialized():
        raise RuntimeError('refuse to reuse an initialized Ray client')
    os.environ['PYTHONPATH'] = str(driver)
    os.chdir(head)
    temp = tempfile.mkdtemp(prefix='pr2055-ray-source-', dir='/tmp')
    try:
        ray.init(address='local', num_cpus=1, num_gpus=0,
                 include_dashboard=False, log_to_driver=False, _temp_dir=temp)
        os.chdir(driver)
        local = child_identity()
        remote = ray.remote(num_cpus=1)(child_identity)
        worker = ray.get(remote.remote(), timeout=150)
        result = dict(cpu_only=True, gpu_started=False, ray_version=ray.__version__,
                      head_start_cwd=str(head), intended_source=str(driver),
                      driver_subprocess=local, ray_worker_subprocess=worker,
                      source_matches=Path(worker['source']).resolve().is_relative_to(driver),
                      prior_gpu_run_attested=False)
        with output.open('x') as f:
            json.dump(result, f, indent=2)
            f.write('\n')
        print(json.dumps(result))
    finally:
        ray.shutdown()


if __name__ == '__main__':
    main()

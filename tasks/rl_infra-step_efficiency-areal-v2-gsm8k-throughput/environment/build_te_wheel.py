"""Build the candidate TE binding on CPU using a private CUDA compiler.

Requires prepared build dependencies and te-core.lock in the selected venv.
Preserves a build log and wheel hash. A successful build is NOT GPU acceptance.
"""
import argparse
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import urllib.request

URL = 'https://files.pythonhosted.org/packages/b0/aa/5872f0944e88b9a7a0074f207178e18d183916bc05887bf1d76947769d94/transformer_engine_torch-2.12.0.tar.gz'
DIGEST = 'ca12cb27fa8b68818f2f11c5c4147c62ffec3d30f9db61642ea3f1b3baf3d428'
SOURCES = {
    '2.12.0': (URL, DIGEST),
    '2.14.0': ('https://files.pythonhosted.org/packages/39/c4/7ca9c7c9723bedfe4fa32ef1016d194dda2e6247b9e3257f786145d018ba/transformer_engine_torch-2.14.0.tar.gz',
               'e29d4ddb951c3a54357826fe6acbd2ab2192764a194fa07e1e5241cad9a65910'),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--venv', type=Path, required=True)
    p.add_argument('--cuda', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--version', choices=sorted(SOURCES), default='2.14.0')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    url, digest = SOURCES[args.version]
    source = args.output / f'transformer_engine_torch-{args.version}.tar.gz'
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError('TE source hash mismatch')
    source.write_bytes(payload)
    tmp = args.output / 'tmp'
    tmp.mkdir()
    env = dict(os.environ, CUDA_HOME=str(args.cuda), CUDA_PATH=str(args.cuda),
               TMPDIR=str(tmp), MAX_JOBS='4', NVTE_BUILD_THREADS_PER_JOB='1',
               NVTE_CUDA_ARCHS='100;103', TORCH_CUDA_ARCH_LIST='10.0;10.3',
               NVTE_FRAMEWORK='pytorch',
               NVTE_PYTORCH_FORCE_BUILD='TRUE',
               PATH=str(args.venv / 'bin') + ':' + str(args.cuda / 'bin') + ':' + os.environ['PATH'])
    # NVIDIA pip wheels carry CUDA library headers separately from nvcc.
    nvidia = args.venv / 'lib/python3.12/site-packages/nvidia'
    headers = sorted(str(path) for path in nvidia.glob('*/include') if path.is_dir())
    libraries = sorted(str(path) for path in nvidia.glob('*/lib') if path.is_dir())
    env['CPATH'] = ':'.join([str(args.cuda / 'include'), *headers])
    env['LIBRARY_PATH'] = ':'.join([str(args.cuda / 'lib'), *libraries])
    command = ['uv', 'build', '--wheel', '--no-build-isolation', '--python',
               str(args.venv / 'bin/python'), '--out-dir', str(args.output / 'wheels'), str(source)]
    with (args.output / 'build.log').open('x') as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        timed_out = False
        try:
            code = process.wait(timeout=1800)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code = 124
    wheels = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
              for f in (args.output / 'wheels').glob('*.whl')}
    report = dict(source_url=url, source_sha256=digest, version=args.version, command=command,
                  returncode=code, timed_out=timed_out, wheels=wheels, gpu_validated=False,
                  cuda_home=str(args.cuda), max_jobs=4, cuda_archs=env['NVTE_CUDA_ARCHS'])
    report['include_paths'] = headers
    report['library_paths'] = libraries
    (args.output / 'build-result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())

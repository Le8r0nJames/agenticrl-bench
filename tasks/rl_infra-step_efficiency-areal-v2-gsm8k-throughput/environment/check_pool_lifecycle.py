"""Run the fixed PR's original CPU pool tests without changing runtime packages.

Pytest tools are loaded after the runtime's site-packages. This is supporting
correctness evidence, not the trusted performance grader or a network test.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--head', type=Path, required=True)
    p.add_argument('--pytest-tools', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    repo = args.head.resolve()
    expected = json.loads(Path(__file__).with_name('provenance.json').read_text())['head']
    sha = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if sha != expected or subprocess.check_output(
            ['git', '-C', str(repo), 'status', '--porcelain'], text=True):
        raise ValueError('requires clean fixed PR head')
    args.output.mkdir(parents=True, exist_ok=False)
    test = 'tests/v2/inference_service/test_generation_client_pools.py'
    code = """
import sys
sys.path.append(sys.argv[1])
import pytest
assert pytest.__version__ == '8.3.4'
raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider', sys.argv[2]]))
"""
    env = dict(os.environ, PYTHONPATH=str(repo), PYTHONNOUSERSITE='1',
               PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTHONDONTWRITEBYTECODE='1')
    run = subprocess.run([sys.executable, '-c', code,
                          str(args.pytest_tools.resolve()), test],
                         cwd=repo, env=env, text=True, capture_output=True, timeout=180)
    (args.output / 'pytest.log').write_text(run.stdout + run.stderr)
    result = dict(commit=sha, test=test, returncode=run.returncode,
                  pytest='8.3.4', gpu_execution=False,
                  scope='Upstream rotation, loop cleanup, aggregate connection budgets and config bounds; no transport throughput measured')
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    run.check_returncode()


if __name__ == '__main__':
    main()

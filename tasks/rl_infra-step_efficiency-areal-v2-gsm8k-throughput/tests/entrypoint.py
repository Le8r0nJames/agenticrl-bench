"""Fail-closed Harbor entrypoint while GPU collection/calibration are pending.

Only trusted test files execute here; do not import the candidate checkout.
Passing the CPU battery never produces reward=1. The release blockers below
cannot be overridden with environment variables or candidate-written reports.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

BLOCKERS = [
    'text_and_visual_v1_v2_migration_matrix_and_reference_solution',
    'colocated_megatron_full_grpo_launcher_and_agreed_workload',
    'public_image_gpu_acceptance',
    'protected_backend_collector_and_training_observer',
    'repeated_target_hardware_calibration_and_threshold',
    'harbor_reference_base_and_gpu_negative_controls',
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('/logs/verifier'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # In the separate verifier this directory and interpreter are root-owned.
    # Explicit trusted cwd avoids /app candidate module shadowing.
    tests = Path(__file__).resolve().parent
    # Only self-contained verifier tests belong in the CPU image. Other task
    # tests exercise launch tooling absent from that deliberately minimal image.
    runs = [subprocess.run(
        [sys.executable, '-I', '-m', 'unittest', 'discover', '-s', str(tests),
         '-p', pattern], cwd=tests, capture_output=True, text=True,
        timeout=180, env={'PATH': '/usr/local/bin:/usr/bin:/bin',
                         'PYTHONDONTWRITEBYTECODE': '1'})
        for pattern in ('test_*receipt.py', 'test_freeze_source.py', 'test_evidence_seal.py',
                        'test_collect_evidence.py', 'test_verify_bundle.py',
                        'test_training_cycles_bundle.py')]
    (args.output / 'cpu-tests.log').write_text(''.join(r.stdout + r.stderr for r in runs))
    report = dict(status='infrastructure_not_ready', reward=0,
                  cpu_components_pass=all(r.returncode == 0 for r in runs),
                  release_blockers=BLOCKERS, candidate_scored=False,
                  note='CPU checks are not GPU acceptance or evidence provenance.')
    (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    (args.output / 'reward.txt').write_text('0\n')
    print(json.dumps(report))
    return 1


if __name__ == '__main__':
    raise SystemExit(main())

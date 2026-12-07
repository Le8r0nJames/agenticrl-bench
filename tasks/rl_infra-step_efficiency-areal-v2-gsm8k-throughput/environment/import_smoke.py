"""Check all eager adapter imports before allocating/initializing training services.

This does not instantiate engines or prove weight-transfer correctness. On a CPU
workstation omit --include-inference: the SGLang extension needs CUDA 13 libraries.
Run the full check in the GPU image before Ray startup, for both PR arms.
"""
import argparse
import importlib
import json
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--include-inference', action='store_true')
    args = parser.parse_args()
    names = [
        'areal.engine.awex.adapters.fsdp_adapter',
        'areal.engine.awex.adapters.megatron_adapter',
        'areal.engine.fsdp_engine',
        'areal.engine.megatron_engine',
    ]
    if args.include_inference:
        names.append('areal.engine.awex.adapters.sglang_adapter')
    for name in names:
        print(json.dumps({'import': name, 'status': 'starting'}), flush=True)
        started = time.perf_counter()
        module = importlib.import_module(name)
        print(json.dumps({'import': name, 'path': module.__file__, 'passed': True,
                          'seconds': time.perf_counter() - started}), flush=True)


if __name__ == '__main__':
    main()

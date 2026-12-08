"""Check all eager adapter imports before allocating/initializing training services.

This does not instantiate engines or prove weight-transfer correctness. On a CPU
workstation omit --include-inference: the SGLang extension needs CUDA 13 libraries.
Run the full check in the GPU image before Ray startup, for both PR arms.
"""
import argparse
import importlib
import json
import time


def check_optimizer_backend(optimizers, clip_grads):
    for name in ('multi_tensor_applier', 'multi_tensor_l2norm',
                 'multi_tensor_scale', 'multi_tensor_scale_tensor'):
        if not callable(getattr(optimizers, name, None)):
            raise RuntimeError(f'TE lacks required MCore optimizer API: {name}')
    if clip_grads.l2_norm_impl is not optimizers.multi_tensor_l2norm:
        raise RuntimeError('Megatron silently selected gradient norm fallback')
    if clip_grads.multi_tensor_scale_tensor_impl is not optimizers.multi_tensor_scale_tensor:
        raise RuntimeError('Megatron silently selected gradient scale fallback')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--include-inference', action='store_true')
    parser.add_argument('--include-megatron-kernels', action='store_true',
                        help='Require Qwen3.5 training extensions, not only lazy engine imports')
    args = parser.parse_args()
    names = [
        'areal.engine.awex.adapters.fsdp_adapter',
        'areal.engine.awex.adapters.megatron_adapter',
        'areal.engine.fsdp_engine',
        'areal.engine.megatron_engine',
    ]
    if args.include_inference:
        names.append('areal.engine.awex.adapters.sglang_adapter')
    if args.include_megatron_kernels:
        names.extend(['transformer_engine.pytorch', 'transformer_engine_torch',
                      'fla.ops.gated_delta_rule', 'fla.modules.convolution',
                      'megatron.core.ssm.gated_delta_net.common',
                      'mbridge.models.qwen3_5.base_bridge'])
    for name in names:
        print(json.dumps({'import': name, 'status': 'starting'}), flush=True)
        started = time.perf_counter()
        module = importlib.import_module(name)
        print(json.dumps({'import': name, 'path': module.__file__, 'passed': True,
                          'seconds': time.perf_counter() - started}), flush=True)
    if args.include_megatron_kernels:
        optimizers = importlib.import_module('transformer_engine.pytorch.optimizers')
        clip_grads = importlib.import_module('megatron.core.optimizer.clip_grads')
        check_optimizer_backend(optimizers, clip_grads)
        common = importlib.import_module('megatron.core.ssm.gated_delta_net.common')
        if not common.HAVE_FLA or not callable(common.chunk_gated_delta_rule):
            raise RuntimeError('Megatron GDN has no active FLA implementation')
        if not callable(common.causal_conv1d):
            raise RuntimeError('Megatron GDN has no active convolution implementation')
        print(json.dumps({'megatron_kernel_imports': True, 'gpu_execution_verified': False}))


if __name__ == '__main__':
    main()

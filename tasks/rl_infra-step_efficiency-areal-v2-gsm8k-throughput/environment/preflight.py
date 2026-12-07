"""Read-only runtime identity plus small CUDA computation, inside allocated pod."""
import importlib.metadata
import json
import platform
import subprocess

import torch
from sgl_kernel import silu_and_mul

print(json.dumps({'python': platform.python_version(), 'torch': torch.__version__,
                  'cuda': torch.version.cuda, 'gpu_count': torch.cuda.device_count(),
                  'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}}), flush=True)
assert torch.cuda.device_count() == 2, 'must allocate exactly two GPUs'
for i in range(2):
    with torch.cuda.device(i):
        x = torch.ones((256, 256), device=f'cuda:{i}', dtype=torch.bfloat16)
        y = x @ x
        torch.cuda.synchronize()
        assert y[0, 0].item() == 256
        # A matmul alone missed an SM103-incompatible activation wheel. Exercise
        # a real Qwen3 fused activation and compare values, not just launch status.
        activation = torch.randn((32, 6144), device=f'cuda:{i}', dtype=torch.bfloat16)
        actual = silu_and_mul(activation)
        torch.cuda.synchronize()
        expected = (torch.nn.functional.silu(activation[:, :3072].float())
                    * activation[:, 3072:].float()).bfloat16()
        torch.testing.assert_close(actual, expected, atol=0.03, rtol=0.01)
        print(json.dumps({'gpu': i, 'name': torch.cuda.get_device_name(i),
                          'capability': torch.cuda.get_device_capability(i),
                          'matmul': 'pass', 'silu_and_mul': 'pass'}), flush=True)
subprocess.run(['nvidia-smi'], check=True)

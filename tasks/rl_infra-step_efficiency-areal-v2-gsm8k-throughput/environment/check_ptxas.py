"""CPU-only assembly test for B300; does not prove GPU kernel correctness."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    binary = Path(os.environ['TRITON_PTXAS_PATH']).resolve(strict=True)
    version = subprocess.check_output([str(binary), '--version'], text=True)
    if 'V12.9.86' not in version:
        raise RuntimeError('Expected pinned CUDA 12.9.86 assembler')
    with tempfile.TemporaryDirectory(prefix='benchmark-ptx-') as temp:
        source, output = Path(temp)/'probe.ptx', Path(temp)/'probe.cubin'
        source.write_text('.version 8.8\n.target sm_103a\n.address_size 64\n'
                          '.visible .entry probe() { ret; }\n')
        subprocess.run([str(binary), '--gpu-name=sm_103a', str(source), '-o', str(output)], check=True)
        if output.stat().st_size == 0:
            raise RuntimeError('Empty assembler output')
    print(json.dumps(dict(ptxas=str(binary), version=version.strip(),
                          sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                          sm103a_assembly=True, gpu_execution=False)))


if __name__ == '__main__':
    main()

"""Install a private CUDA 12.9 compiler; does not modify system CUDA or use GPUs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request

PACKAGES = {
    'cuda_nvcc': ('12.9.86', '7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35'),
    'cuda_cudart': ('12.9.79', '1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99'),
    'cuda_cccl': ('12.9.27', '8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa'),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prefix', required=True, type=Path)
    args = parser.parse_args()
    root = args.prefix.resolve()
    root.mkdir(parents=True, exist_ok=False)
    manifest = []
    for name, (version, digest) in PACKAGES.items():
        filename = f'{name}-linux-x86_64-{version}-archive.tar.xz'
        url = f'https://developer.download.nvidia.com/compute/cuda/redist/{name}/linux-x86_64/{filename}'
        archive = root / filename
        with urllib.request.urlopen(url, timeout=60) as response, archive.open('xb') as output:
            shutil.copyfileobj(response, output)
        actual = hashlib.sha256(archive.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f'Checksum mismatch: {name}')
        with tarfile.open(archive) as package:
            package.extractall(root / 'sources', filter='data')
        source = root / 'sources' / filename.removesuffix('.tar.xz')
        shutil.copytree(source, root / 'cuda', dirs_exist_ok=True, symlinks=True)
        manifest.append(dict(package=name, version=version, url=url, sha256=actual))
        print(f'Installed {name} {version}', flush=True)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    subprocess.run([str(root / 'cuda/bin/nvcc'), '--version'], check=True)


if __name__ == '__main__':
    main()

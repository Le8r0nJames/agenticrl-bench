"""Build-time public assets, pinned by Git revision and an emitted file manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    from huggingface_hub import HfApi, snapshot_download
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True, type=Path)
    args = p.parse_args()
    identity = json.loads(Path(__file__).with_name('asset-pins.json').read_text())
    manifest = []
    for kind, key, directory in [('model', 'model', 'model'), ('dataset', 'dataset', 'gsm8k')]:
        dest = args.root / directory
        snapshot_download(repo_id=identity[key], revision=identity[key + '_revision'],
                          repo_type=kind, local_dir=dest, max_workers=4)
        info = HfApi().repo_info(identity[key], repo_type=kind,
                                 revision=identity[key + '_revision'], files_metadata=True)
        if info.sha != identity[key + '_revision']:
            raise RuntimeError('server returned a different asset revision')
        expected = {entry.rfilename: entry for entry in info.siblings}
        observed = set()
        for f in sorted(dest.rglob('*')):
            if not f.is_file() or '.cache' in f.relative_to(dest).parts:
                continue
            h = hashlib.sha256()
            blob = hashlib.sha1(f'blob {f.stat().st_size}\0'.encode())
            with f.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    h.update(chunk)
                    blob.update(chunk)
            rel = str(f.relative_to(dest))
            entry = expected.get(rel)
            if entry is None:
                raise RuntimeError(f'unexpected asset file: {rel}')
            if entry.lfs is not None:
                if h.hexdigest() != entry.lfs.sha256:
                    raise RuntimeError(f'LFS content mismatch: {rel}')
            elif blob.hexdigest() != entry.blob_id:
                raise RuntimeError(f'Git blob content mismatch: {rel}')
            observed.add(rel)
            manifest.append(dict(path=str(f.relative_to(args.root)), size=f.stat().st_size,
                                 sha256=h.hexdigest(), repo=identity[key],
                                 revision=identity[key + '_revision']))
        if observed != set(expected):
            raise RuntimeError(f'missing asset files: {set(expected) - observed}')
    target = args.root / 'assets.manifest.json'
    if target.exists():
        if json.loads(target.read_text()) != manifest:
            raise RuntimeError('existing manifest differs; preserve it and investigate')
    else:
        with target.open('x') as f:
            json.dump(manifest, f, indent=2)
    print(f'Verified {len(manifest)} files against pinned public Git/LFS identities')


if __name__ == '__main__':
    main()

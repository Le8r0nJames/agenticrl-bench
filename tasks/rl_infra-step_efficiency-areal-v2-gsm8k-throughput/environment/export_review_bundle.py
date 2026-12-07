"""Stage public-review files without moving/deleting original experiment evidence.

This is not a release operation and does not push Git or create a PR. Internal
run records stay in the original worktree. Only the explicit task components
below are copied; every staged byte is inventoried. Refuses symlinks.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = args.output.absolute()
    if target.resolve().is_relative_to(root.resolve()):
        raise ValueError('review staging must be outside task tree')
    target.mkdir(parents=True, exist_ok=False)
    selected = [root / name for name in ('instruction.md', 'task.toml', 'PUBLIC-STATUS.md')]
    for name in ('environment', 'tests', 'solution'):
        for path in sorted((root / name).rglob('*')):
            if '__pycache__' in path.parts or path.name == 'COVERAGE-FAILURE-TRACE.md':
                continue
            if path.is_symlink():
                raise ValueError('symlink in public-review source')
            if path.is_file():
                selected.append(path)
    manifest = []
    for path in selected:
        if path.is_symlink():
            raise ValueError('symlink in public-review source')
        rel = path.relative_to(root)
        destination = target / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        destination.chmod(path.stat().st_mode & 0o777)
        content = destination.read_bytes()
        manifest.append(dict(path=rel.as_posix(), bytes=len(content),
                             sha256=hashlib.sha256(content).hexdigest()))
    (target / 'review-manifest.json').write_text(json.dumps(dict(
        release_ready=False, gpu_acceptance=False, files=manifest,
        excluded='Internal root run records, diagnostics, historical failure trace and caches',
        originals_preserved=True), indent=2) + '\n')
    print(json.dumps(dict(path=str(target), files=len(manifest), release_ready=False)))


if __name__ == '__main__':
    main()

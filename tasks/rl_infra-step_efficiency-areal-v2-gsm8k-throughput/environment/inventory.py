"""Generate/check a local artifact inventory; not a credential scanner or grader.

Never print matched sensitive text. Original files are read-only; publish review
must additionally inspect content and licensing. JSON inventory excludes itself.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

INTERNAL = re.compile(rb'/storage/|/ossfs/|alipay\.com|antgroup|acr-mg-ant-registry')
SECRET = re.compile(rb'gh[pousr]_[A-Za-z0-9]{20,}|local-[a-f0-9]{32,}')
PURPOSES = {
    'environment': 'Public environment, pinned assets and calibration launch tooling',
    'tests': 'Coverage checks, offline analysis and unfinished independent verifier',
    'solution': 'Reference implementation; never include in agent-visible image',
    'diagnostics': 'Maintainer-only raw diagnostic evidence, not scored performance or agent input',
}


def inventory(root):
    entries = []
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        if '__pycache__' in rel.parts or rel.name == 'manifest.json':
            continue
        if path.is_symlink():
            raise ValueError(f'symlink requires manual review: {rel}')
        if not path.is_file():
            continue
        content = path.read_bytes()
        internal_record = rel.parent == Path('.') and rel.suffix == '.json'
        flags = []
        if INTERNAL.search(content):
            flags.append('internal_locator_or_service_reference')
        if SECRET.search(content):
            flags.append('possible_credential_do_not_publish')
        if internal_record:
            flags.append('internal_run_record_review_or_exclude')
        entries.append(dict(path=rel.as_posix(), bytes=len(content),
                            sha256=hashlib.sha256(content).hexdigest(),
                            purpose=PURPOSES.get(rel.parts[0], 'Task metadata or local calibration evidence'),
                            source='Current task worktree; fixed identities in environment/provenance.json',
                            publish_review=flags,
                            agent_visible=rel.parts[0] not in ('solution', 'tests', 'diagnostics')))
    return dict(schema_version=1, scope='Task preparation files, not historical raw experiments',
                completeness='Draft: GPU calibration and trusted verifier incomplete',
                credential_scan='Heuristic only; no matches is not proof of absence', files=entries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = inventory(args.root)
    target = args.root / 'manifest.json'
    if args.check:
        if json.loads(target.read_text()) != result:
            raise SystemExit('Inventory mismatch: files changed, added or removed')
        print(f"Verified {len(result['files'])} files")
    else:
        target.write_text(json.dumps(result, indent=2) + '\n')
        print(f"Wrote {len(result['files'])} file records; original artifacts unchanged")


if __name__ == '__main__':
    main()

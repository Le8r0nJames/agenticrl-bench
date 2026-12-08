"""Privileged collection boundary; never executes or imports candidate code.

Consumes a protected supervisor directory, NOT the current development run logs.
The supervisor must stop candidate writers/processes before calling this module.
This module does not itself prove process quiescence or observe GPU operations.
"""
import argparse
import json
import os
from pathlib import Path
import stat

from evidence_seal import seal
from freeze_source import freeze

RECORDS = ('source_identity.json', 'expected.json', 'backend.jsonl', 'exports.jsonl',
           'phases.json', 'training.json', 'runtime.json', 'cycles.json')
LIMIT = 256 * 1024**2


def protected_directory(path):
    """Reject symlink components and non-root/writable ancestors.

    A root-owned sticky directory (e.g. /tmp) may contain the private root.
    The final directory must not be group/other writable, even if sticky.
    """
    path = Path(path).absolute()
    fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
    try:
        for index, part in enumerate(path.parts[1:]):
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
            info = os.fstat(fd)
            sticky_parent = bool(info.st_mode & stat.S_ISVTX) and index < len(path.parts)-2
            if info.st_uid != 0 or (info.st_mode & 0o022 and not sticky_parent):
                raise ValueError('unprotected directory component')
        return fd
    except BaseException:
        os.close(fd)
        raise


def read_protected(fd, name, *, private=False, limit=LIMIT):
    child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    try:
        before = os.fstat(child)
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or
                before.st_uid != 0 or before.st_mode & (0o077 if private else 0o022)):
            raise ValueError('unprotected evidence/key file')
        if before.st_size > limit:
            raise ValueError('oversized evidence file')
        chunks = []
        size = 0
        while chunk := os.read(child, min(1024**2, limit + 1 - size)):
            size += len(chunk)
            if size > limit:
                raise ValueError('evidence grew beyond limit')
            chunks.append(chunk)
        after = os.fstat(child)
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('evidence changed during collection')
        return b''.join(chunks)
    finally:
        os.close(child)


def collect(records, candidate, output, *, key_file, trial_nonce, profile='migration'):
    if profile not in ('migration', 'historical-diagnostic'):
        raise ValueError('unknown collection profile')
    if os.geteuid() != 0:
        raise PermissionError('collection requires the trusted root context')
    output, key_file = Path(output).absolute(), Path(key_file).absolute()
    parent = protected_directory(output.parent)
    os.close(parent)
    record_fd = protected_directory(records)
    key_fd = protected_directory(key_file.parent)
    try:
        key = read_protected(key_fd, key_file.name, private=True, limit=4096)
        contents = {name: read_protected(record_fd, name) for name in RECORDS
                    if profile == 'migration' or name != 'cycles.json'}
    finally:
        os.close(record_fd)
        os.close(key_fd)
    # A failed/partial output has no envelope and must never be accepted.
    output.mkdir(mode=0o700, exist_ok=False)
    snapshot = freeze(candidate, output / 'source')
    identity = json.loads(contents['source_identity.json'])
    if identity.get('tree_sha256') != snapshot['tree_sha256']:
        raise ValueError('final candidate source differs from measured snapshot')
    contents['source-manifest.json'] = json.dumps(snapshot, sort_keys=True).encode()
    envelope = seal(contents, key=key, trial_nonce=trial_nonce,
                    source_tree_sha256=snapshot['tree_sha256'])
    for name, content in contents.items():
        with (output / name).open('xb') as stream:
            stream.write(content)
        (output / name).chmod(0o400)
    with (output / 'envelope.json').open('x') as stream:
        json.dump(envelope, stream, sort_keys=True)
    (output / 'envelope.json').chmod(0o400)
    return dict(collected=True, measurement_validated=False,
                source_tree_sha256=snapshot['tree_sha256'], files=len(contents))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protected-records', required=True, type=Path)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--key-file', required=True, type=Path)
    parser.add_argument('--trial-nonce', required=True)
    parser.add_argument('--profile', choices=['migration', 'historical-diagnostic'],
                        default='migration', help='Historical bundles cannot pass the cycle gate.')
    args = parser.parse_args()
    print(json.dumps(collect(args.protected_records, args.candidate, args.output,
                             key_file=args.key_file, trial_nonce=args.trial_nonce,
                             profile=args.profile)))


if __name__ == '__main__':
    main()

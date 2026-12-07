"""Linux source capture component, not a complete privileged collector.

Caller must own/protect the destination parent and stop candidate writers first.
Never imports candidate code. A partial destination on failure is invalid and is
retained for diagnosis; only a returned receipt denotes successful capture.
The caller must run candidate code unprivileged even from this frozen tree.
"""
import hashlib
import json
import os
from pathlib import Path
import stat


def freeze(source, destination, *, max_files=20000, max_bytes=256 * 1024**2):
    destination = Path(destination)
    source = Path(source).absolute()
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError('destination must be outside source')
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    root = os.open(source, flags | os.O_DIRECTORY)
    entries = []
    total = 0
    visited = 0
    try:
        destination.mkdir(mode=0o700, exist_ok=False)

        def visit(fd, target, prefix=''):
            nonlocal total, visited
            if prefix.count('/') > 64:
                raise ValueError('source nesting exceeds capture limit')
            for name in sorted(os.listdir(fd)):
                # These are excluded by contract, never traversed or executed.
                if name in ('.git', '__pycache__', '.pytest_cache'):
                    continue
                visited += 1
                if visited > max_files:
                    raise ValueError('source entry count exceeds capture limit')
                child = os.open(name, flags, dir_fd=fd)
                try:
                    before = os.fstat(child)
                    rel = prefix + name
                    out = target / name
                    if stat.S_ISDIR(before.st_mode):
                        out.mkdir(mode=0o700)
                        visit(child, out, rel + '/')
                        out.chmod(0o555)
                    elif stat.S_ISREG(before.st_mode) and before.st_nlink == 1:
                        if len(entries) >= max_files or total + before.st_size > max_bytes:
                            raise ValueError('source exceeds capture limits')
                        digest = hashlib.sha256()
                        size = 0
                        with out.open('xb') as stream:
                            while chunk := os.read(child, 1024 * 1024):
                                size += len(chunk)
                                total += len(chunk)
                                if total > max_bytes:
                                    raise ValueError('source grew past capture limit')
                                digest.update(chunk)
                                stream.write(chunk)
                        after = os.fstat(child)
                        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                            raise ValueError('source changed during capture')
                        executable = bool(before.st_mode & 0o111)
                        out.chmod(0o555 if executable else 0o444)
                        entries.append(dict(path=rel, bytes=size, executable=executable,
                                            sha256=digest.hexdigest()))
                    else:
                        raise ValueError('only directories and non-hardlinked regular files allowed')
                finally:
                    os.close(child)

        visit(root, destination)
        if not entries:
            raise ValueError('empty candidate source')
        destination.chmod(0o555)
        encoded = json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()
        return dict(files=entries, bytes=total, tree_sha256=hashlib.sha256(encoded).hexdigest(),
                    provenance_verified=False, scope='source snapshot only; caller isolation required')
    finally:
        os.close(root)

"""Authenticate a supervisor-owned evidence manifest across collection.

This does not turn candidate-authored logs into trusted measurements. Only the
protected supervisor may call seal, after obtaining its own observations. The
per-trial key must be injected outside the candidate sandbox into supervisor
and verifier; never bake it into the image or put it in the collected bundle.
Key provisioning and the protected measurement service are not implemented yet.
"""
import hashlib
import hmac
import json
from pathlib import PurePosixPath


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def check_key(key):
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError('a private key of at least 32 bytes is required')


def manifest(files):
    if not isinstance(files, dict) or not files or len(files) > 20000:
        raise ValueError('invalid evidence file set')
    rows = []
    total = 0
    for name, content in sorted(files.items()):
        if not isinstance(name, str):
            raise ValueError('non-string evidence path')
        path = PurePosixPath(name)
        if (not name or path.is_absolute() or '..' in path.parts or
                str(path) != name or '\\' in name or '\x00' in name):
            raise ValueError('unsafe evidence path')
        if not isinstance(content, bytes):
            raise ValueError('evidence must be immutable bytes')
        total += len(content)
        if total > 256 * 1024**2:
            raise ValueError('evidence exceeds bundle limit')
        rows.append(dict(path=name, size=len(content), sha256=hashlib.sha256(content).hexdigest()))
    return rows


def seal(files, *, key, trial_nonce, source_tree_sha256):
    check_key(key)
    if not isinstance(trial_nonce, str) or len(trial_nonce) < 32:
        raise ValueError('fresh supervisor-generated trial nonce required')
    if (not isinstance(source_tree_sha256, str) or len(source_tree_sha256) != 64 or
            any(c not in '0123456789abcdef' for c in source_tree_sha256)):
        raise ValueError('invalid source tree digest')
    payload = dict(schema=1, domain='areal-throughput-evidence-v1',
                   trial_nonce=trial_nonce, source_tree_sha256=source_tree_sha256,
                   files=manifest(files))
    signature = hmac.new(key, canonical(payload), hashlib.sha256).hexdigest()
    return dict(payload=payload, signature=signature)


def verify(envelope, files, *, key, trial_nonce, source_tree_sha256):
    check_key(key)
    if not isinstance(envelope, dict) or set(envelope) != {'payload', 'signature'}:
        raise ValueError('invalid evidence envelope')
    signature = envelope['signature']
    if not isinstance(signature, str) or len(signature) != 64:
        raise ValueError('invalid signature')
    expected = seal(files, key=key, trial_nonce=trial_nonce,
                    source_tree_sha256=source_tree_sha256)
    if not hmac.compare_digest(canonical(envelope['payload']), canonical(expected['payload'])):
        raise ValueError('evidence content, trial or source differs')
    if not hmac.compare_digest(signature, expected['signature']):
        raise ValueError('evidence authentication failed')
    return dict(bundle_authentic=True, measurement_validated=False,
                note='Authentication binds bytes to signer, not measurement correctness.')

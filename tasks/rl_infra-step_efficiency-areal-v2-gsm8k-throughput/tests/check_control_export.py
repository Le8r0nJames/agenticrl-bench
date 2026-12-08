"""Freeze and check a *known calibration control*, never an arbitrary submission.

Does not execute the source. Use a private new destination outside the export.
A returning digest checks source identity, not the running interpreter or GPU.
"""
import argparse
import json
from pathlib import Path

from freeze_source import freeze


def check(arm, source, destination):
    pins = json.loads(Path(__file__).with_name('colocation-arm-trees.json').read_text())
    want = pins['frozen_exports'][arm]
    manifest = freeze(source, destination)
    actual = dict(tree_sha256=manifest['tree_sha256'], bytes=manifest['bytes'],
                  files=len(manifest['files']))
    if actual != want:
        raise ValueError(f'wrong contents for {arm}: {actual} != {want}')
    return actual


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('slow', 'reference'))
    parser.add_argument('source', type=Path)
    parser.add_argument('new_destination', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.arm, args.source, args.new_destination)))

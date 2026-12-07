import os
from pathlib import Path
import tempfile
import unittest

from freeze_source import freeze


class FreezeTests(unittest.TestCase):
    def test_capture_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            (src / 'code.py').write_text('print(1)\n')
            first = freeze(src, root / 'one')
            second = freeze(src, root / 'two')
            self.assertEqual(first['tree_sha256'], second['tree_sha256'])
            self.assertFalse(first['provenance_verified'])
            self.assertEqual((root / 'one/code.py').stat().st_mode & 0o777, 0o444)
            with self.assertRaises(FileExistsError):
                freeze(src, root / 'one')

    def test_unsafe_entries(self):
        for kind in ('symlink', 'hardlink', 'fifo'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src = root / 'src'
                src.mkdir()
                outside = root / 'outside'
                outside.write_text('private')
                if kind == 'symlink':
                    (src / 'bad').symlink_to(outside)
                elif kind == 'hardlink':
                    os.link(outside, src / 'bad')
                else:
                    os.mkfifo(src / 'bad')
                with self.assertRaises((ValueError, OSError)):
                    freeze(src, root / 'out')

    def test_limits_and_nested_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            (src / 'code').write_bytes(b'abc')
            with self.assertRaises(ValueError):
                freeze(src, root / 'out', max_bytes=2)
            with self.assertRaises(ValueError):
                freeze(src, src / 'nested')

import os
import tempfile
import unittest
from pathlib import Path

from src.upload_cache import prune_cache


class PruneCacheTest(unittest.TestCase):
    def test_hapus_lama_simpan_baru(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = Path(d, "old.mp4"), Path(d, "new.mp4")
            old.write_bytes(b"a")
            new.write_bytes(b"b")
            os.utime(old, (0, 0))
            prune_cache(Path(d))
            self.assertFalse(old.exists())
            self.assertTrue(new.exists())

    def test_file_hilang_tidak_crash(self):
        with tempfile.TemporaryDirectory() as d:
            os.symlink(Path(d, "tidak-ada"), Path(d, "x.mp4"))
            prune_cache(Path(d))

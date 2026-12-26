"""Hapus file unggahan (data pasien) yang sudah lama."""
import time
from pathlib import Path


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:  # sudah dihapus sesi lain
        return 0.0


def prune_cache(folder: Path, max_age_s: int = 3600, max_files: int = 24) -> None:
    if not folder.is_dir():
        return
    files = sorted(folder.iterdir(), key=_mtime, reverse=True)
    for i, path in enumerate(files):
        try:
            if i >= max_files or time.time() - path.stat().st_mtime > max_age_s:
                path.unlink()
        except OSError:
            pass

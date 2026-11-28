"""Stage each Lyra DCP shard on local scratch before deserializing its tensors."""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.util
import logging
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.filesystem import FileSystem

from lyra2_assets import SOURCE_REVISION

logger = logging.getLogger(__name__)
_MODULE = "lyra_2._src.utils.model_loader"
_RELATIVE = Path("lyra_2/_src/utils/model_loader.py")
_PATCH = Path(__file__).resolve().with_name("upstream_patched") / _RELATIVE
_SOURCE_SHA256 = "5eea64821b3b489058c0c854ff42610d0de33f250936ba3c3b39a4b4321f2c46"


class _LocalShardFileSystem(FileSystem):
    @contextmanager
    def create_stream(self, path, mode):
        path = Path(path)
        if mode != "rb" or path.suffix != ".distcp":
            with super().create_stream(path, mode) as stream:
                yield stream
            return

        # DCP seeks within tens of thousands of serialized tensor slices.
        # One sequential read per shard keeps those seeks off the weights mount.
        logger.info("Staging Lyra checkpoint shard %s", path.name)
        started = time.monotonic()
        with (
            super().create_stream(path, mode) as source,
            tempfile.TemporaryFile(mode="w+b") as scratch,
        ):
            shutil.copyfileobj(source, scratch, length=16 * 1024 * 1024)
            size = scratch.tell()
            scratch.seek(0)
            staged = time.monotonic()
            logger.info(
                "Staged Lyra checkpoint shard %s bytes=%s seconds=%.2f",
                path.name,
                size,
                staged - started,
            )
            yield scratch
            logger.info(
                "Loaded Lyra checkpoint shard %s seconds=%.2f",
                path.name,
                time.monotonic() - staged,
            )


class SequentialShardReader(FileSystemReader):
    """Preserve the native DCP reader with seekable local copies of shards."""

    def __init__(self, path: str) -> None:
        super().__init__(path)
        self.fs = _LocalShardFileSystem()


class _LyraLoaderFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == _MODULE:
            return importlib.util.spec_from_file_location(fullname, _PATCH)
        return None


@contextmanager
def patched_model_loader(source: Path):
    """Import the pinned model loader with its sequential filesystem reader."""
    upstream_sha = hashlib.sha256((source / _RELATIVE).read_bytes()).hexdigest()
    if upstream_sha != _SOURCE_SHA256 or (
        f"# Source revision: {SOURCE_REVISION}" not in _PATCH.read_text().splitlines()
    ):
        raise RuntimeError("Lyra DCP loader requires the pinned upstream source")
    loaded = sys.modules.get(_MODULE)
    if loaded is not None and Path(loaded.__file__).resolve() != _PATCH:
        raise RuntimeError("Lyra DCP loader was imported before its pinned override")
    finder = _LyraLoaderFinder()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)

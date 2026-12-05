from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

from grape.cache import stat_key_from_stat

# CLIPModel is under TYPE_CHECKING so that importing search.py does
# not pull in torch/open_clip (~2 s).  The cache-hit path never needs them.
if TYPE_CHECKING:
    from grape.cache import EmbeddingCache
    from grape.cli import _LazyModel
    from grape.model import CLIPModel

log = logging.getLogger("grape")


# Images per forward pass. GPUs are launch-overhead-bound at batch 1
# (~10 ms/img on an Xe3 iGPU whatever the model); by 32 the fp16 XMX
# path is ~1 ms/img for ViT-B-32.
ENCODE_BATCH_SIZE = 32


class ImageRecord(NamedTuple):
    # ``path`` is the display string -- preserves the caller's input style,
    # including a leading ``./`` the way ``find``/``rg``/``du`` do.  Wrapping
    # it in ``pathlib.Path`` would normalize the prefix away.  ``path_key`` is
    # the realpath used as the SQLite cache key.
    path: str
    path_key: str
    file_stat: str

    @classmethod
    def from_display_path(cls, display: str) -> "ImageRecord":
        """Build a record from a user-facing path. Resolves realpath +
        stats the file once, so callers can't drift the cache key by
        recomputing it inconsistently elsewhere."""
        path_key = os.path.realpath(display)
        return cls(
            path=display,
            path_key=path_key,
            file_stat=stat_key_from_stat(os.stat(path_key)),
        )


@dataclass
class ScoredImage:
    # Display string (see ImageRecord). Construct a Path locally where
    # pathlib semantics are needed.
    path: str
    scores: dict[str, float] = field(default_factory=dict)
    like_scores: list[tuple[str, float]] = field(default_factory=list)
    score: float = 0.0


@contextmanager
def _scandir(path: str) -> Iterator[Iterator[os.DirEntry[str]]]:
    """``os.scandir``, through a directory fd where the OS allows it.

    Entries then stat via fstatat() instead of re-walking the full path
    (2.8 vs 5.1us per file on ext4). ``entry.path`` is just the name.
    """
    if sys.platform == "win32" or os.scandir not in os.supports_fd:
        with os.scandir(path) as entries:
            yield entries
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with os.scandir(fd) as entries:
            yield entries
    finally:
        os.close(fd)


def iter_image_records(
    directory: str,
    recursive: bool = False,
    cache: EmbeddingCache | None = None,
    *,
    not_image_hits: set[tuple[str, str]] | None = None,
) -> Iterator[ImageRecord]:
    """Yield a record for each file under *directory* that may be an image.

    Opens no files: that's ``find`` plus a ``stat`` per file. Files the
    cache records as not images (same path and stat) are left out; any
    other file is a candidate, and decoding it is what decides.

    Display paths (``record.path``) preserve the caller's input style:
    a relative *directory* yields relative paths, an absolute one yields
    absolute paths.  Cache keys (``record.path_key``) always use the
    realpath so symlink aliases, ``./`` prefixes, and the like don't
    fragment the cache between scan modes.
    """
    real_root = os.path.realpath(directory)
    if not os.path.isdir(real_root):
        return
    if not_image_hits is None and cache is not None:
        not_image_hits = cache.not_image_index()
    # Track visited real directory paths to avoid infinite loops from
    # symlink cycles (e.g. a -> b -> a).
    seen_dirs: set[str] = {real_root}
    # Each stack entry pairs a display directory (what the user sees)
    # with the realpath we actually scandir.  Scanning the realpath
    # avoids surprises if intermediate dirs are symlinks.
    stack: list[tuple[str, str]] = [(directory, real_root)]
    while stack:
        display_dir, real_dir = stack.pop()
        log.debug("scanning dir %s", display_dir)
        with _scandir(real_dir) as entries:
            for entry in entries:
                # Check file first to avoid calling is_dir() on every file.
                # On large flat trees this removes a costly extra syscall.
                if not entry.is_file():
                    if recursive and entry.is_dir():
                        real_child = os.path.realpath(
                            os.path.join(real_dir, entry.name),
                        )
                        if real_child not in seen_dirs:
                            seen_dirs.add(real_child)
                            stack.append(
                                (
                                    os.path.join(display_dir, entry.name),
                                    real_child,
                                )
                            )
                    continue
                # Raw string concatenation, not Path: pathlib normalizes
                # away "./" the way Unix tools do not.
                display_path = os.path.join(display_dir, entry.name)
                # real_dir is a realpath, so this is the file's realpath
                # unless the leaf itself is a symlink.
                real_path = os.path.join(real_dir, entry.name)
                if entry.is_symlink():
                    real_path = os.path.realpath(real_path)
                stat_key = stat_key_from_stat(entry.stat())
                if (
                    not_image_hits is not None
                    and (real_path, stat_key) in not_image_hits
                ):
                    continue
                yield ImageRecord(
                    path=display_path,
                    path_key=real_path,
                    file_stat=stat_key,
                )


def _get_embeddings(
    model: CLIPModel | _LazyModel,
    items: list[ImageRecord],
    cache: EmbeddingCache | None,
) -> list[NDArray[np.float32] | OSError | SyntaxError]:
    """Batched ``_get_embedding``: one model call for all cache misses.

    An unreadable file's slot holds its exception (see
    ``CLIPModel.encode_images``) and is not cached.
    """
    results: list[NDArray[np.float32] | OSError | SyntaxError | None] = []
    missing = []
    for item in items:
        cached = None
        if cache is not None:
            cached = cache.get(
                item.path, model.model_id(),
                path_key=item.path_key, file_stat=item.file_stat,
            )
        if cached is None:
            missing.append(len(results))
        results.append(cached)
    if missing:
        fresh = model.encode_images([items[i].path for i in missing])
        for i, emb in zip(missing, fresh, strict=True):
            results[i] = emb
            if cache is not None and not isinstance(emb, BaseException):
                cache.put(
                    items[i].path, model.model_id(), emb,
                    path_key=items[i].path_key, file_stat=items[i].file_stat,
                )
    return results  # type: ignore[return-value]

from __future__ import annotations

import argparse
import faulthandler
import logging
import os
import shlex
import signal
import sys
import threading
import traceback
import types
from concurrent.futures import FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, closing, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

# OpenBLAS starts a busy thread per core on load: 35-100ms and ~1.5s of CPU
# for a ~4ms matmul. It reads this only at load, so set it just for numpy.
_blas_threads = os.environ.get("OPENBLAS_NUM_THREADS")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

if _blas_threads is None:
    del os.environ["OPENBLAS_NUM_THREADS"]

from grape import __version__  # noqa: E402
from grape.search import (  # noqa: E402
    ImageRecord,
    ScoredImage,
    iter_image_records,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import jinja2
    from numpy.typing import NDArray

    from grape.cache import EmbeddingCache, EmbeddingIndex
    from grape.model import CLIPModel

log = logging.getLogger("grape")

# SigLIP 2 (Tschannen et al., 2025) https://arxiv.org/abs/2502.14786
DEFAULT_MODEL = "ViT-L-16-SigLIP2-256/webli"

# Keywords are embedded as written. Averaging several templates per keyword
# (--ensemble-prompts, CLIP section 3.1.4, https://arxiv.org/abs/2103.00020)
# didn't help photo retrieval: over 164 keyword queries on 443 Unsplash
# photos, the bare keyword scored mAP 0.480 with SigLIP2-L vs 0.474 for
# open_clip's ImageNet templates, and it encodes far less text.
DEFAULT_PROMPT_ENSEMBLE = ["{}"]

_HTML_TEMPLATE_TEXT = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>grape results</title>
  <style>
    /* proximity, not mandatory: small wheel scrolls don't snap. */
    {% if snap %}html { scroll-snap-type: y proximity; }{% endif %}
    body { margin: 12px; color-scheme: light dark; font-family: sans-serif; }
    .meta { font-size: 12px; line-height: 1.3; margin: 0; }
    /* Space/PgDn lands on the start of each result. */
    .path-line {
      display: flex; align-items: baseline; gap: 8px;
      scroll-snap-align: start;
    }
    /* One line: a long path shrinks with an ellipsis. */
    .path {
      flex: 0 1 auto; min-width: 0;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .scoreline {
      opacity: 0.6; font-size: 11px; margin-bottom: 4px;
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    /* max-height: 100vh: never taller than one viewport. */
    img { display: block; max-width: 100%; max-height: 100vh; margin-bottom: 16px; }
    /* Click an image (or its checkbox) to select it; grape prints the
       selected paths when the window closes. */
    .result img { cursor: pointer; }
    .result.selected img { outline: 4px solid #2a7ae2; outline-offset: -4px; }
    .pick { margin: 0; }
    #find { position: fixed; top: 8px; right: 8px; z-index: 1; }
  </style>
</head>
<body>
  <input id="find" type="search" placeholder="Find" hidden>
  <p class="meta">{{ count }} image(s) for {{ keywords }}</p>
  {% for row in rows %}
  <div class="result" data-path="{{ row.path_text }}">
  <p class="meta path-line">
    <input type="checkbox" class="pick" aria-label="select">
    <span class="path" title="{{ row.path_text }}">{{ row.path_text }}</span>
  </p>
  <p class="meta scoreline" title="{{ row.score_line }}">{{ row.score_line }}</p>
  <img src="{{ row.image_src }}" alt="{{ row.path_text }}">
  </div>
  {% endfor %}
  <script>
    // Click an image or its checkbox to (de)select it. The selection is
    // sent to grape (window.pywebview.api), which prints it on close.
    document.addEventListener("click", (e) => {
      const result = e.target.closest(".result");
      if (!result || !e.target.matches("img, .pick")) return;
      const box = result.querySelector(".pick");
      if (e.target.tagName === "IMG") box.checked = !box.checked;
      result.classList.toggle("selected", box.checked);
      const paths = [...document.querySelectorAll(".result.selected")]
        .map((r) => r.dataset.path);
      if (window.pywebview) window.pywebview.api.set_selected(paths);
    });

    // Ctrl+F: the window has no find bar of its own on Linux or macOS.
    // Enter finds the next match (Shift+Enter the previous), Esc closes.
    const find = document.getElementById("find");
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "f") {
        e.preventDefault();
        find.hidden = false;
        find.select();
      } else if (e.key === "Escape") {
        find.hidden = true;
      }
    });
    find.addEventListener("keydown", (e) => {
      if (e.key === "Enter") window.find(find.value, false, e.shiftKey, true);
    });
  </script>
</body>
</html>
""".strip()



def _get_webview() -> Any:
    """Lazily import pywebview for --view mode only."""
    import webview

    return webview


class GrapeError(Exception):
    """User-facing failure: printed as ``grape: <message>`` with exit 2."""


def _os_reason(e: OSError) -> str:
    """The part of an OSError worth showing after ``grape: <path>:``.

    A real filesystem error carries an errno and a strerror ("No such
    file or directory"). PIL raises OSError with errno unset and puts
    the explanation in the message ("cannot identify image file ...").
    """
    if e.errno is not None and e.strerror:
        return e.strerror
    return str(e)


# ---------------------------------------------------------------------------
# Pipeline building blocks
#
# Each function below is a node in the in-process task graph wired up by
# _run_pipeline(), which runs the independent roots concurrently on a
# stdlib ThreadPoolExecutor:
#
#   _load_model (instant) ------+-- _encode_keywords ------+
#                                \-- _encode_like_images --+ |
#                                                    _combine +
#   _resolve_and_index_cache --+-- _prepare --+               |
#   _scan_files ---------------+               \-- _score_all --+
#
# _scan_files opens no files (a walk plus a stat each), so it starts at
# once instead of waiting for the cache index.
#
# After the graph completes, _filter_and_sort and _emit run on the main
# thread (pywebview requires it, stdout is cleaner without interleaving).
#
# We used to use dask.delayed here, but dask itself takes ~99ms to import
# -- a tax the warm-cache path can't afford. concurrent.futures has zero
# extra import cost (stdlib) and the graph is small enough that explicit
# Future chaining is easy to read.
#
# Performance notes:
# - _load_model creates a _LazyModel proxy; the expensive torch/open_clip
#   import and weight loading only happen if a downstream node actually
#   accesses the model (i.e. cache miss).  When everything is cached,
#   no import happens and _scan_files runs uncontested by the GIL.
# - _resolve_and_index_cache caches model_id in SQLite so it can skip
#   the open_clip import on warm-cache runs.  Every run re-checks the
#   cached id against the HF cache on disk (_refresh_model_id, filesystem
#   only): a new snapshot with the same weight blob renames the rows, a
#   real weight change starts fresh under the new id.  If the loaded
#   model still disagrees, _encode_keywords logs a warning and stores
#   new embeddings under the loaded id.
# ---------------------------------------------------------------------------


# Up to this many prompts, encoding them in NumPy beats loading torch
# (~0.5-1 s per prompt in NumPy against ~6 s to load torch and the model;
# measured with the default model, SigLIP2-L).
FAST_TEXT_MAX_PROMPTS = 8


class _LazyModel:
    """Deferred model loader: imports torch/open_clip only on first use.

    When all embeddings (text + image) are cached, the model is never
    accessed and no heavy import happens -- keeping scan_files free
    from GIL contention.  Thread-safe for concurrent worker threads.
    """

    def __init__(
        self, model_name: str, pretrained: str, quiet: bool,
        cache: EmbeddingCache | None = None,
    ) -> None:
        self.model_name = model_name
        self._pretrained = pretrained
        self._quiet = quiet
        self._cache = cache
        self._model: CLIPModel | None = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> CLIPModel:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    # Before importing torch, so the read overlaps it.
                    if self._cache is not None:
                        model_id = self._cache.get_model_id(
                            self.model_name, self._pretrained,
                        )
                        if model_id is not None:
                            _start_reading_weights(model_id)
                    import grape.model
                    self._model = grape.model.CLIPModel(
                        model_name=self.model_name,
                        pretrained=self._pretrained,
                        quiet=self._quiet,
                    )
        return self._model

    def encode_image(self, image_path: str) -> NDArray[np.float32]:
        return self._ensure_loaded().encode_image(image_path)

    def encode_images(
        self, image_paths: list[str],
    ) -> list[NDArray[np.float32] | OSError | SyntaxError]:
        return self._ensure_loaded().encode_images(image_paths)

    def encode_texts(self, texts: list[str]) -> NDArray[np.float32]:
        return self._ensure_loaded().encode_texts(texts)

    def model_id(self) -> str:
        return self._ensure_loaded().model_id()


def _load_model(
    model_name: str, pretrained: str, quiet: bool,
    cache: EmbeddingCache | None = None,
) -> _LazyModel:
    """Return a lazy model proxy -- no import until first method call.

    When everything is cached, no downstream node touches the model
    and torch/open_clip are never imported.  scan_files runs without
    GIL contention.
    """
    return _LazyModel(model_name, pretrained, quiet, cache)


def _encode_keywords(
    model: _LazyModel,
    score_keywords: list[str],
    prompt_templates: list[str],
    cache_context: tuple[str | None, EmbeddingIndex | None],
    cache: EmbeddingCache | None,
    images_to_encode: bool,
) -> NDArray[np.float32]:
    """Encode keyword prompts into text embeddings.

    Caches at the prompt level (the actual text sent to the model), not
    at the keyword level.  This means "a photo of a dog" is cached once
    and reused regardless of which template set generated it.

    With ensembling, each keyword produces N prompts.  We cache each
    prompt individually, then average + renormalize per keyword.

    When no images need encoding (*images_to_encode* false), a few new
    prompts are encoded in NumPy (grape.textfast): a search for a new
    keyword over an indexed library then never imports torch. Otherwise
    torch loads for the images anyway, and encodes the text too.
    """

    model_id = cache_context[0] if cache_context else None

    # Build all prompts: one per (keyword, template) pair.
    all_prompts = [
        template.format(kw)
        for kw in score_keywords
        for template in prompt_templates
    ]

    # Check cache for each prompt.
    cached_prompts: dict[str, NDArray[np.float32]] = {}
    if cache is not None and model_id is not None:
        cached_prompts = cache.get_text_embeddings(model_id, all_prompts)

    uncached_prompts = [p for p in all_prompts if p not in cached_prompts]
    log.debug(
        "text prompts: %d total, %d cached, %d to encode",
        len(all_prompts), len(cached_prompts), len(uncached_prompts),
    )

    if uncached_prompts:
        encoder = None
        few = len(uncached_prompts) <= FAST_TEXT_MAX_PROMPTS
        if few and not images_to_encode and model_id is not None:
            from grape.textfast import text_encoder
            encoder = text_encoder(model.model_name, model_id)
        if encoder is not None:
            # It read model_id's own weight file, so model_id stands.
            log.debug("text: encoded without torch")
            fresh = encoder(uncached_prompts)
        else:
            fresh = model.encode_texts(uncached_prompts)

            # Now that the model is loaded, verify our cached model_id is
            # still correct. _refresh_model_id already reconciled it with the
            # disk, so a mismatch here means the weights were downloaded just
            # now (bare id -> @commit) or the HF cache moved under us.
            real_model_id = model.model_id()
            if model_id is not None and real_model_id != model_id:
                if real_model_id.startswith(model_id + "@"):
                    # Format migration: bare hf_hub path gained a @commit suffix.
                    # Rename all existing cache entries so they don't need
                    # to be recomputed.
                    log.debug("migrating model_id %r -> %r", model_id, real_model_id)
                    if cache is not None:
                        cache.rename_model_id(model_id, real_model_id)
                else:
                    log.warning(
                        "model_id changed after load: cached %r, loaded %r;"
                        " new embeddings are stored under the loaded id",
                        model_id, real_model_id,
                    )
            model_id = real_model_id

        new_pairs: list[tuple[str, NDArray[np.float32]]] = []
        for i, prompt in enumerate(uncached_prompts):
            emb = fresh[i : i + 1]
            cached_prompts[prompt] = emb
            new_pairs.append((prompt, emb))
        if cache is not None and model_id is not None:
            cache.put_text_embeddings(model_id, new_pairs)

    # Reassemble per-keyword embeddings: average across templates,
    # then L2-normalize.
    n_templates = len(prompt_templates)
    keyword_embs: list[NDArray[np.float32]] = []
    for kw in score_keywords:
        prompts = [t.format(kw) for t in prompt_templates]
        embs = np.vstack([cached_prompts[p] for p in prompts])
        if n_templates == 1:
            keyword_embs.append(embs)
        else:
            merged = embs.mean(axis=0, keepdims=True)
            norm = np.linalg.norm(merged)
            if norm == 0:
                raise ValueError(f"prompt embeddings for {kw!r} average to zero")
            merged = merged / norm
            keyword_embs.append(merged.astype(np.float32))

    return np.vstack(keyword_embs)



def _like_records(like_paths: list[str]) -> list[ImageRecord]:
    """Stat each --like reference and reject what can't be an image.

    Runs on the main thread before the executor starts, so a typo'd
    path fails immediately instead of after a wasted model load. A
    missing, unreadable or non-regular reference is a hard error
    (``GrapeError``), not a skip: the user named the file explicitly,
    unlike scanned files, which _score_all skips with a warning. A
    FIFO would otherwise block forever inside ``Image.open``.
    """
    records: list[ImageRecord] = []
    for p in like_paths:
        try:
            record = ImageRecord.from_display_path(p)
        except OSError as e:
            raise GrapeError(f"{p}: {_os_reason(e)}") from e
        if not os.path.isfile(record.path_key):
            kind = (
                "Is a directory" if os.path.isdir(record.path_key)
                else "Not a regular file"
            )
            raise GrapeError(f"{p}: {kind}")
        records.append(record)
    return records


def _encode_like_images(
    model: _LazyModel,
    like_records: list[ImageRecord],
    cache_context: tuple[str | None, EmbeddingIndex | None],
    cache: EmbeddingCache | None,
) -> NDArray[np.float32]:
    """Encode --like reference images into query embeddings.

    Uses cached embeddings when available so that --like self-matches
    produce identical bytes (and therefore exactly 1.0 similarity).
    Falls back to model.encode_image() on cache miss, and writes the
    result back, so a reference outside the searched library doesn't
    force a model load on every later run.

    A reference PIL can't decode is a hard error (``GrapeError``), for
    the same reason _like_records rejects a missing one.
    """
    model_id, _index = cache_context
    embeddings = []
    for record in like_records:
        p = record.path
        cached = None
        if cache is not None and model_id is not None:
            cached = cache.get(
                p, model_id,
                path_key=record.path_key, file_stat=record.file_stat,
            )
        if cached is not None:
            embeddings.append(cached)
            continue
        # Cache miss: the model loads now, and PIL with it.
        from PIL import Image
        try:
            emb = model.encode_image(p)
        except (SyntaxError, Image.DecompressionBombError) as e:
            # PIL raises SyntaxError for some corrupt/unrecognized
            # formats; DecompressionBombError is not an OSError.
            raise GrapeError(f"{p}: {e}") from e
        except OSError as e:
            raise GrapeError(f"{p}: {_os_reason(e)}") from e
        if cache is not None:
            # The model is loaded now, so use its real id like
            # _encode_and_cache does, not the cheap cached one.
            cache.put(
                p, model.model_id(), emb,
                path_key=record.path_key, file_stat=record.file_stat,
            )
        embeddings.append(emb)
    return np.vstack(embeddings)


def _combine_query_embeddings(
    text_emb: NDArray[np.float32] | None,
    like_emb: NDArray[np.float32] | None,
) -> NDArray[np.float32]:
    """Stack text and --like image query embeddings into one matrix."""
    parts = [e for e in (text_emb, like_emb) if e is not None]
    return np.vstack(parts)


def _refresh_model_id(
    cache: EmbeddingCache,
    model_name: str,
    pretrained: str,
    stored: str,
) -> str:
    """Re-check a cached model_id against the HF cache on disk.

    Filesystem only, no torch: this runs on every warm-cache run.

    An hf_hub id is ``org/repo@<snapshot commit>``. The commit moves
    whenever something refreshes the HF cache (another tool, a new
    ``HF_HOME``...), usually for a README-only snapshot whose weight
    file is the very same blob. Then the rows are renamed to the new id
    and nothing is re-encoded. When the weights really changed, or the
    old snapshot is gone so that can't be proven, the new id is stored
    and the library is re-encoded under it; the old rows stay behind as
    harmless orphans.

    Ids without an hf_hub (``model_name/pretrained``), bare hf_hub ids
    whose weights are still not on disk, and opaque ids are returned
    unchanged.
    """
    from grape import hf_cache

    if stored == f"{model_name}/{pretrained}":
        # Pretrained tag with no hf_hub: nothing on disk to compare.
        return stored

    hf_hub, _, old_commit = stored.partition("@")
    current = hf_cache.resolve_model_id(hf_hub)
    if current in (stored, hf_hub):
        # Unchanged, or no weights cached right now (the post-load path
        # in _encode_keywords handles the download case).
        return stored

    _, _, new_commit = current.partition("@")
    old_blob = None if not old_commit else (
        hf_cache.cached_weight_blob(hf_hub, old_commit)
    )
    if not old_commit or (
        old_blob is not None
        and old_blob == hf_cache.cached_weight_blob(hf_hub, new_commit)
    ):
        # Bare id gained its @commit, or the new snapshot holds the
        # same weight file: the cached embeddings are still valid.
        log.debug("renaming model_id %r -> %r", stored, current)
        cache.rename_model_id(stored, current)
        return current

    cache.put_model_id(model_name, pretrained, current)
    log.info(
        "model %s/%s: cached weights changed (%s -> %s);"
        " the library will be re-encoded",
        model_name, pretrained, stored, current,
    )
    return current


def _start_reading_weights(model_id: str) -> None:
    """Read the model's weight file in the background, discarding the data."""
    from grape import hf_cache
    hf_hub, _, commit = model_id.partition("@")
    path = hf_cache.cached_weight_blob(hf_hub, commit) if commit else None
    if path is None:
        return

    def _read() -> None:
        # Gets the file into the OS cache while torch imports. Loading it
        # uncached is 10+ s slower. (fadvise didn't help in my test.)
        with open(path, "rb", buffering=0) as f:
            buf = bytearray(16 << 20)
            while f.readinto(buf):
                pass

    threading.Thread(target=_read, daemon=True, name="grape-read-weights").start()


def _resolve_and_index_cache(
    model_name: str,
    pretrained: str,
    cache: "EmbeddingCache | None",
) -> tuple[str | None, EmbeddingIndex | None]:
    """Resolve model_id and materialize the cache index.

    Caches model_id in SQLite so subsequent runs skip the torch import.
    On first use, imports grape.model to resolve the id; later runs
    only re-check the cached id against the HF cache on disk.
    """
    if cache is None:
        return None, None

    model_id = cache.get_model_id(model_name, pretrained)
    if model_id is None:
        # First run with this model -- must import to resolve.
        import grape.model
        model_id = grape.model.resolve_model_id(model_name, pretrained)
        cache.put_model_id(model_name, pretrained, model_id)
        log.debug("model_id resolved fresh: %s", model_id)
    else:
        log.debug("model_id from cache: %s", model_id)
        model_id = _refresh_model_id(cache, model_name, pretrained, model_id)

    cached_index = cache.embedding_index_for_model(model_id)
    log.debug("cache index: %d image embeddings", len(cached_index.rows))
    return model_id, cached_index


def _expand_stdin_paths(path_args: list[str]) -> list[str]:
    """Replace any '-' arguments with newline-delimited lines from stdin."""
    if "-" not in path_args:
        return path_args
    expanded: list[str] = []
    for p in path_args:
        if p == "-":
            for raw in sys.stdin:
                line = raw.rstrip("\n\r")
                # Skip NUL bytes -- a path with one would crash os.stat
                # with embedded-null ValueError. Most likely a user
                # piped find -print0 without xargs -0.
                if line and "\0" not in line:
                    expanded.append(line)
        else:
            expanded.append(p)
    return expanded


def _check_paths(path_args: list[str]) -> None:
    """Fail on a missing search path before any model work starts.

    Checks command-line paths only; _scan_files reports missing paths
    read from stdin ('-'), so a long list isn't stat'd twice.
    """
    for p in path_args:
        if p == "-":
            continue
        if os.path.isfile(p) or os.path.isdir(p):
            continue
        if os.path.exists(p):  # a FIFO or device, say
            raise GrapeError(f"{p}: Not a regular file or directory")
        raise GrapeError(f"{p}: No such file or directory")


def _scan_files(
    path_args: list[str],
    recursive: bool,
    cache: "EmbeddingCache | None",
    report: "ScanReport",
) -> list[ImageRecord]:
    """List candidate image files from CLI paths, opening none of them.

    Every file is a candidate except those the cache records as not
    images; _score_all decodes each new one, and a file that fails to
    decode is skipped and recorded in not_images for the next scan.
    A bad path is reported, noted in *report*, and skipped.
    """
    not_image_hits = cache.not_image_index() if cache is not None else None
    items: list[ImageRecord] = []

    for p in path_args:
        # Use os.path here, not pathlib: pathlib normalizes "./" away,
        # but `find`/`rg`/`du` (and now grape) preserve the caller's
        # input style verbatim.
        if os.path.isfile(p):
            record = ImageRecord.from_display_path(p)
            cache_key = (record.path_key, record.file_stat)
            if not_image_hits is not None and cache_key in not_image_hits:
                continue
            items.append(record)
            continue
        if os.path.isdir(p):
            if not recursive:
                print(f"grape: {p}: Is a directory", file=sys.stderr)
                report.had_error = True
                continue
            log.debug("scanning %s ...", p)
            items.extend(iter_image_records(
                p,
                recursive=True,
                cache=cache,
                not_image_hits=not_image_hits,
            ))
            continue
        # Read from stdin, or removed since _check_paths: skip it.
        print(f"grape: {p}: No such file or directory", file=sys.stderr)
        report.had_error = True

    log.debug("scan_files: %d candidate files", len(items))
    return items


def _prepare_cached_embeddings(
    items: list[ImageRecord],
    cache_context: tuple[str | None, EmbeddingIndex | None],
    cached_only: bool = False,
) -> tuple[
    NDArray[np.float32] | None, list[int],
    list[ImageRecord], list[ImageRecord],
]:
    """Split scanned images into cached/uncached.

    Returns (cache matrix | None, matrix row of each cached item,
    cached_items, uncached_items).
    """
    _model_id, cached_index = cache_context

    cached_items: list[ImageRecord] = []
    cached_rows: list[int] = []
    uncached_items: list[ImageRecord] = []

    if cached_index is not None:
        rows = cached_index.rows
        for item in items:
            row = rows.get((item.path_key, item.file_stat))
            if row is not None:
                cached_items.append(item)
                cached_rows.append(row)
            else:
                uncached_items.append(item)
    else:
        uncached_items = items

    log.debug(
        "prepare: %d cached, %d uncached images",
        len(cached_items), len(uncached_items),
    )
    if cached_only and uncached_items:
        log.info("--cached-only: skipping %d uncached images", len(uncached_items))
        uncached_items = []
    image_emb = (
        cached_index.matrix
        if cached_index is not None and cached_rows else None
    )
    return image_emb, cached_rows, cached_items, uncached_items


def _score_all(
    prepared: tuple[
        NDArray[np.float32] | None, list[int],
        list[ImageRecord], list[ImageRecord],
    ],
    model: _LazyModel,
    get_query: Callable[[], NDArray[np.float32]],
    cache: EmbeddingCache | None,
    report: "ScanReport",
    quiet: bool,
    verbose: bool,
) -> ScoreTable:
    """Compute every scanned image's similarity to each query embedding.

    *get_query* is only called once the new images are encoded, so image
    encoding doesn't wait for the keywords to be encoded. Unreadable and
    broken images are reported (even with -q), noted in *report*, and
    skipped.
    """

    from grape.search import ENCODE_BATCH_SIZE, _encode_and_cache

    image_emb, cached_rows, cached_items, uncached_items = prepared

    paths = [item.path for item in cached_items]
    new_embs: list[NDArray[np.float32]] = []

    # Slow path: encode uncached images through the model in batches.
    # Fully cached runs skip this, tqdm included: creating even a disabled
    # bar imports multiprocessing and starts its resource tracker (~30 ms).
    if uncached_items:
        from PIL import UnidentifiedImageError
        from tqdm import tqdm

        # tqdm's default lock is a multiprocessing semaphore, which our
        # os._exit leaves behind ("leaked semaphore" warning at exit);
        # grape uses threads, so a thread lock is enough.
        tqdm.set_lock(threading.RLock())

        log.debug("score_all: encoding %d uncached images", len(uncached_items))
        progress = tqdm(
            total=len(uncached_items), desc="Encoding", file=sys.stderr,
            disable=quiet,
        )
        for start in range(0, len(uncached_items), ENCODE_BATCH_SIZE):
            chunk = uncached_items[start:start + ENCODE_BATCH_SIZE]
            if verbose:
                for item in chunk:
                    # tqdm.write avoids breaking the progress bar.
                    tqdm.write(item.path, file=sys.stderr)
            # One commit per batch, not per row: each is a disk sync (~1 ms).
            # Ctrl-C hard-exits, so it loses at most this batch's writes.
            with cache.deferred_commits() if cache is not None else nullcontext():
                # Key by the scan's stat: if the file changes mid-encode, the
                # next run re-encodes instead of trusting a stale embedding.
                embeddings = _encode_and_cache(model, chunk, cache)
                for item, img_emb in zip(chunk, embeddings, strict=True):
                    if isinstance(img_emb, OSError) and img_emb.errno is not None:
                        # Unreadable (permissions, deleted mid-run): skip it
                        # but don't record it, so a later run tries again.
                        tqdm.write(f"grape: {item.path}: {_os_reason(img_emb)}",
                                   file=sys.stderr)
                        report.had_error = True
                        continue
                    if isinstance(img_emb, (OSError, SyntaxError)):
                        # Files that aren't images at all (videos, sidecars,
                        # documents) are normal in a photo folder: -v only.
                        if isinstance(img_emb, UnidentifiedImageError):
                            log.debug("not an image: %s", item.path)
                        else:
                            tqdm.write(f"  skipping {item.path}: {img_emb}",
                                       file=sys.stderr)
                            report.had_error = True
                        # Record as not-image so future scans skip this file.
                        if cache is not None:
                            cache.put_not_image(
                                item.path,
                                path_key=item.path_key,
                                file_stat=item.file_stat,
                            )
                        continue
                    new_embs.append(img_emb)
                    paths.append(item.path)
            progress.update(len(chunk))
        progress.close()

    query_emb = get_query()
    sims: list[NDArray[np.float32]] = [
        np.empty((0, len(query_emb)), dtype=np.float32),
    ]
    if image_emb is not None:
        # Score every cached row, then pick ours: indexing image_emb first
        # would copy the whole matrix.
        sims.append((image_emb @ query_emb.T)[cached_rows])
    if new_embs:
        sims.append(np.vstack(new_embs) @ query_emb.T)
    return ScoreTable(paths=paths, sims=np.vstack(sims))


def _filter_and_sort(
    table: ScoreTable,
    keywords: list[str],
    exclude_keywords: list[str],
    like_paths: list[str],
    threshold: float | None,
    top: int | None,
    quiet: bool,
) -> Ranking:
    """Rank, and apply threshold and top-N.

    Runs on the main thread after the executor finishes.
    """

    if not quiet:
        n = len(table.paths)
        query_text = _format_query_summary(
            keywords, exclude_keywords, [Path(p).name for p in like_paths],
        )
        print(
            f"{n} image{'s' * (n != 1)}, {query_text}",
            file=sys.stderr,
        )

    scores = _combined_scores(table.sims, len(keywords), len(exclude_keywords))
    # Stable, so ties keep scan order.
    order = np.argsort(-scores, kind="stable")
    if threshold is not None:
        order = order[scores[order] >= threshold]
    if top is not None:
        order = order[:top]

    return Ranking(
        table=table, order=order.tolist(), scores=scores[order].tolist(),
    )


def _scored_images(
    ranking: Ranking,
    keywords: list[str],
    exclude_keywords: list[str],
    like_paths: list[str],
) -> list[ScoredImage]:
    """Per-query score breakdown of each ranked image, for -s/-v/--view."""

    table = ranking.table
    labels = keywords + [f"not:{kw}" for kw in exclude_keywords]
    n_text = len(labels)
    return [
        ScoredImage(
            path=table.paths[i],
            scores=dict(zip(labels, sims[:n_text])),
            like_scores=list(zip(like_paths, sims[n_text:])),
            score=score,
        )
        for i, sims, score in zip(
            ranking.order,
            table.sims[ranking.order].astype(np.float64).tolist(),
            ranking.scores,
        )
    ]


def _emit(
    ranking: Ranking,
    keywords: list[str],
    exclude_keywords: list[str],
    like_paths: list[str],
    scores: bool,
    verbose: bool,
    print0: bool,
    view: bool,
    quiet: bool,
) -> int:
    """Format and output results on the main thread.

    Runs after the pipeline finishes, so pywebview
    and stdout output happen on the main thread where they belong.
    """
    if not ranking.order:
        print("grape: no images above threshold", file=sys.stderr)
        return 0

    show_scores = scores or verbose
    if view:
        display_keywords = (
            keywords
            + [f"like:{Path(p).name}" for p in like_paths]
            + [f"not:{kw}" for kw in exclude_keywords]
        )
        results = _scored_images(
            ranking, keywords, exclude_keywords, like_paths,
        )
        html_doc = _format_html(results, display_keywords)
        selected = _show_in_webview(html_doc, verbose=verbose)
        if print0:
            sys.stdout.write("".join(f"{path}\0" for path in selected))
        elif selected:
            # One line of shell-quoted words, to paste as arguments.
            sys.stdout.write(" ".join(_shell_quote(p) for p in selected) + "\n")
        return len(results)
    if show_scores:
        results = _scored_images(
            ranking, keywords, exclude_keywords, like_paths,
        )
        sys.stdout.write(
            _format_results(results, verbose=verbose, print0=print0),
        )
        sys.stdout.flush()
        return len(results)
    # Path-only output skips the breakdowns: ~30ms at 20k results.
    paths = [ranking.table.paths[i] for i in ranking.order]
    sys.stdout.write("".join(_path_record(p, print0) for p in paths))
    sys.stdout.flush()
    return len(paths)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class ScanReport:
    """Non-fatal errors seen by the scan and scoring, for the exit status.

    _scan_files writes it, then _score_all, which waits for the scan's
    result, so the writes never overlap and need no lock.
    """
    had_error: bool = False


@dataclass
class ScoreTable:
    """Raw similarities of every scanned image, before ranking.

    ``sims[i, j]`` is ``paths[i]`` against query j. Queries are ordered
    include keywords, exclude keywords, --like images; --like columns are
    kept by path so repeated basenames can't collide.
    """
    paths: list[str]
    sims: NDArray[np.float32]


@dataclass
class Ranking:
    """The ``ScoreTable`` rows to show, best first."""
    table: ScoreTable
    order: list[int]
    # Combined score of each shown row, parallel to ``order``.
    scores: list[float]


# ---------------------------------------------------------------------------
# Pure helpers (not delayed -- used inside delayed tasks or at parse time)
# ---------------------------------------------------------------------------

def parse_keywords(raw: str, separator: str = ",") -> list[str]:
    """Split a keyword string on a separator. Strips whitespace from each.

    If *separator* is empty, the entire string is treated as a single keyword.
    """
    if not separator:
        stripped = raw.strip()
        return [stripped] if stripped else []
    return [k.strip() for k in raw.split(separator) if k.strip()]


def parse_prompt_templates(raw: str) -> list[str]:
    """Split comma-separated prompt templates."""
    return [t.strip() for t in raw.split(",") if t.strip()]


def _path_record(path: str, print0: bool) -> str:
    """A path plus the byte that ends it, for every stdout format.

    Default: shell-quoted, newline-terminated, so the output pastes back
    into a shell. ``-print0``: raw and NUL-terminated, so ``xargs -0``
    and friends get the exact bytes. Like grep's ``-Z``, only what
    follows the path changes; a score before it or a breakdown line
    after it is formatted the same either way.
    """
    return f"{path}\0" if print0 else f"{_shell_quote(path)}\n"


def _shell_quote(path: str) -> str:
    """Quote *path* for a POSIX shell; on Windows, leave it as is."""
    # POSIX quoting would wrap every Windows path (\ is special to sh),
    # and cmd and PowerShell disagree on quoting, so don't try there.
    if sys.platform == "win32":
        return path
    return shlex.quote(path)


def _format_results(
    results: list[ScoredImage], *, verbose: bool, print0: bool,
) -> str:
    """Format scored results for display, terminators included."""
    chunks = []
    for r in results:
        chunks.append(f"{r.score:.3f}  {_path_record(r.path, print0)}")
        if verbose:
            parts = [f"  {kw}: {s:.3f}" for kw, s in r.scores.items()]
            for lp, s in r.like_scores:
                parts.append(f"  like:{Path(lp).name}: {s:.3f}")
            chunks.append("".join(parts) + "\n")
    return "".join(chunks)


def _combined_scores(
    sims: NDArray[np.float32],
    n_include: int,
    n_exclude: int,
) -> NDArray[np.float64]:
    """Per-image score: mean(include and --like sims) - mean(exclude sims).

    Columns of ``sims`` are ordered as in ``ScoreTable``.
    """

    sims64 = sims.astype(np.float64)
    exclude = slice(n_include, n_include + n_exclude)
    include_sims = np.delete(sims64, exclude, axis=1)
    scores: NDArray[np.float64] = np.zeros(len(sims64))
    if include_sims.shape[1]:
        scores += include_sims.mean(axis=1)
    if n_exclude:
        scores -= sims64[:, exclude].mean(axis=1)
    return scores


_html_template_cache: jinja2.Template | None = None

# --view pages with more results than this don't scroll-snap (too slow).
SNAP_MAX_RESULTS = 500


def _format_html(
    results: list[ScoredImage],
    keywords: list[str],
) -> str:
    """Format results as simple HTML with file-backed <img> tags."""
    global _html_template_cache  # noqa: PLW0603
    if _html_template_cache is None:
        from jinja2 import Template
        _html_template_cache = Template(_HTML_TEMPLATE_TEXT, autoescape=True)
    template = _html_template_cache
    rows: list[dict[str, str]] = []
    for r in results:
        # Path.as_uri() requires absolute; .absolute() is a no-op when already so.
        src_uri = Path(r.path).absolute().as_uri()
        parts: list[str] = [f"score: {r.score:.3f}"]
        for kw, score in r.scores.items():
            parts.append(f"{kw}: {score:.3f}")
        for lp, score in r.like_scores:
            parts.append(f"like:{Path(lp).name}: {score:.3f}")
        score_line = " \N{MIDDLE DOT} ".join(parts)
        rows.append({
            "image_src": src_uri,
            "path_text": r.path,
            "score_line": score_line,
        })
    result: str = template.render(
        count=len(results),
        # Snapping recomputes every snap point on layout: at 45,000 results
        # each scroll cost ~85 ms with it, ~1.5 ms without.
        snap=len(results) <= SNAP_MAX_RESULTS,
        keywords=", ".join(keywords),
        rows=rows,
    )
    return result


class _SelectionApi:
    """Exposed to the --view page as ``window.pywebview.api``."""

    def __init__(self) -> None:
        self._paths: list[str] = []

    def set_selected(self, paths: list[str]) -> None:
        self._paths = list(paths)


def _show_in_webview(html_doc: str, verbose: bool = False) -> list[str]:
    """Display HTML in a native webview window; return the selected paths.

    Blocks until the window is closed. The page reports its selection
    (clicked images) to a _SelectionApi as it changes.
    """
    api = _SelectionApi()
    # start(debug=True) below would print pywebview's internal debug log;
    # show it only with -v.
    os.environ.setdefault("PYWEBVIEW_LOG", "DEBUG" if verbose else "WARNING")
    webview = _get_webview()
    import tempfile

    with tempfile.TemporaryDirectory(prefix="grape-view-") as tmpdir:
        html_path = Path(tmpdir) / "index.html"
        html_path.write_text(html_doc, encoding="utf-8")
        # debug=True is the only way pywebview 6.x enables the right-click
        # context menu (Copy Image, Save As) -- all backends hardcode the
        # coupling. OPEN_DEVTOOLS_IN_DEBUG=False keeps the inspector hidden.
        webview.settings["OPEN_DEVTOOLS_IN_DEBUG"] = False
        # Right-click > Save Image As is a download, off by default.
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.create_window(
            "grape results",
            url=html_path.as_uri(),
            width=1280,
            height=900,
            maximized=True,
            resizable=True,
            text_select=True,
            zoomable=True,
            min_size=(480, 320),
            js_api=api,
        )
        # The taskbar and alt-tab icon. Windows wants .ico. On Wayland most
        # desktops ignore it and look for an installed .desktop file instead.
        icon_file = "grape.ico" if sys.platform == "win32" else "grape.png"
        icon = Path(__file__).parent / "icons" / icon_file
        webview.start(debug=True, icon=str(icon))
    return api._paths


def _format_query_summary(
    keywords: list[str],
    exclude_keywords: list[str],
    like_names: list[str] | None = None,
) -> str:
    """Build status text shown before scoring."""
    query_parts: list[str] = []
    if keywords:
        query_parts.append(", ".join(keywords))
    if like_names:
        query_parts.append(f"like: {', '.join(like_names)}")
    if exclude_keywords:
        query_parts.append(f"excluding: {', '.join(exclude_keywords)}")
    if query_parts:
        return "; ".join(query_parts)
    return "(no keywords)"





# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def _user_cache_dir() -> str:
    """grape's cache directory: platformdirs' user_cache_dir("grape").

    On Linux that is just $XDG_CACHE_HOME (or ~/.cache) plus "grape", and
    importing platformdirs costs ~25 ms of a ~200 ms cached run.
    """
    if sys.platform.startswith("linux"):
        base = os.environ.get("XDG_CACHE_HOME", "").strip()
        if not base:  # unset or empty
            base = os.path.expanduser("~/.cache")
        return os.path.join(base, "grape")
    from platformdirs import user_cache_dir
    return user_cache_dir("grape")


def _build_parser() -> argparse.ArgumentParser:
    """Construct and return the CLI parser."""
    parser = argparse.ArgumentParser(
        prog="grape",
        description=(
            "Find images matching keywords using CLIP.\n"
            "\n"
            "Each image's score is:\n"
            "    mean(similarity to --keywords and --like)"
            " - mean(similarity to --exclude)"
        ),
        epilog="examples:\n"
               "  grape --keywords sunset photo.jpg\n"
               "  grape -R --keywords 'cat,dog' ~/Pictures\n"
               "  grape -R --like ref.jpg ~/Pictures\n"
               "  grape -R --keywords dog --exclude cat ~/Pictures\n"
               "  grape -R -n 20"
               " --keywords 'beautiful photo' --exclude 'ugly photo'"
               " --view ~/Pictures\n"
               "  find ~/Pictures -mtime -7 | grape --keywords selfie -\n"
               "  grape -R -print0 -n 10 --keywords cat ~/Pictures"
               " | xargs -0 cp -t ~/cats/\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # -- Positional ---------------------------------------------------------
    parser.add_argument(
        "path",
        nargs="+",
        metavar="PATH",
        help="image file; directory (use -R to recurse); '-' to read paths from stdin",
    )

    # -- Query: what to search for ------------------------------------------
    parser.add_argument(
        "-k", "--keywords",
        default=None,
        metavar="KEYWORDS",
        help="comma-separated keywords to match",
    )
    parser.add_argument(
        "-x", "--exclude",
        dest="exclude",
        default=None,
        metavar="KEYWORDS",
        help="comma-separated keywords to penalize",
    )
    parser.add_argument(
        "--like",
        action="append",
        default=[],
        metavar="IMAGE",
        help="reference image for similarity search (repeatable)",
    )

    # -- Input: where to search ---------------------------------------------
    parser.add_argument(
        "-R", "--dereference-recursive",
        action="store_true",
        dest="recursive",
        default=False,
        help="search directories recursively, following symlinks",
    )

    # -- Filtering -----------------------------------------------------------
    parser.add_argument(
        "-t", "--threshold",
        type=float,
        default=None,
        metavar="SCORE",
        help=argparse.SUPPRESS,  # deprecated: only show scores >= SCORE
    )
    parser.add_argument(
        "-n", "--top",
        type=int,
        default=None,
        metavar="N",
        help="show only top N results",
    )

    # -- Output format -------------------------------------------------------
    parser.add_argument(
        "-s", "--scores",
        action="store_true",
        help="show scores alongside paths",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="show per-keyword score breakdown (implies -s);"
             " print each newly-encoded file's path to stderr",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="suppress progress messages on stderr",
    )
    parser.add_argument(
        "-print0",
        action="store_true",
        help="NUL after each path instead of newline; paths unquoted"
             " (works with -s/-v like grep -Z, and with --view)",
    )
    parser.add_argument(
        "--view",
        action="store_true",
        help="open results in a graphical window"
             " (HTML grid with thumbnails); click images to select"
             " them, and their paths are printed when the window"
             " closes, shell-quoted on one line (NUL-terminated with"
             " -print0)",
    )

    # -- Configuration -------------------------------------------------------
    default_cache = os.path.join(_user_cache_dir(), "embeddings.db")
    parser.add_argument(
        "--cache",
        metavar="PATH",
        default=default_cache,
        help=f"embedding cache file (default: {default_cache})",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=False,
        help="disable caching",
    )
    parser.add_argument(
        "--cached-only",
        action="store_true",
        default=False,
        help="search only the images already in the cache (--like images"
             " are still encoded)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        metavar="NAME/PRETRAINED",
        help=f"CLIP model (default: {DEFAULT_MODEL});"
             " valid values at https://github.com/mlfoundations/open_clip",
    )
    parser.add_argument(
        "--ensemble-prompts",
        nargs="?",
        const=",".join(DEFAULT_PROMPT_ENSEMBLE),
        default=",".join(DEFAULT_PROMPT_ENSEMBLE),
        metavar="TEMPLATES",
        help="comma-separated prompt templates ('{}' is replaced with each"
             " keyword); a keyword's embedding is the normalized mean across"
             " templates, e.g. '{},a photo of a {}.'. Default: '{}', the"
             " keyword as written",
    )
    parser.add_argument(
        "--keyword-separator",
        default=",",
        metavar="SEP",
        help=argparse.SUPPRESS,
    )

    # -- Meta ----------------------------------------------------------------
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _validate_model_arg(parser: argparse.ArgumentParser, model: str) -> tuple[str, str]:
    """Validate model format and split into model/pretrained components."""
    if "/" not in model:
        parser.error(
            f"invalid model '{model}':"
            " expected format model_name/pretrained"
            " (e.g. ViT-B-16/laion2b_s34b_b88k)"
        )
    model_name, pretrained = model.split("/", 1)
    return model_name, pretrained


def _parse_prompt_templates(
    parser: argparse.ArgumentParser,
    raw_templates: str,
) -> list[str]:
    """Parse prompt templates; each must place the keyword exactly once.

    Checked by formatting with a marker, which also catches what a
    substring test misses: ``{{}}`` (a literal brace pair, no keyword),
    ``{} {}`` or ``{0}`` mixups that would only fail later in a worker.
    """
    templates = parse_prompt_templates(raw_templates)
    if not templates:
        parser.error("--ensemble-prompts needs at least one template")
    marker = "\x00keyword\x00"
    for t in templates:
        try:
            ok = t.format(marker).count(marker) == 1
        except (IndexError, KeyError, ValueError):
            ok = False
        if not ok:
            parser.error(
                f"--ensemble-prompts template {t!r} must include '{{}}'"
                " exactly once, where the keyword goes"
            )
    return templates


# ---------------------------------------------------------------------------
# Pipeline assembly
# ---------------------------------------------------------------------------

def _run_pipeline(
    *,
    score_keywords: list[str],
    keywords: list[str],
    exclude_keywords: list[str],
    like_paths: list[str],
    model_name: str,
    pretrained: str,
    prompt_templates: list[str],
    cache: "EmbeddingCache | None",
    report: ScanReport,
    cached_only: bool,
    quiet: bool,
    path_args: list[str],
    recursive: bool,
    threshold: float | None,
    top: int | None,
    scores: bool,
    verbose: bool,
    print0: bool,
    view: bool,
) -> int:
    """Run the full CLI pipeline on a small ThreadPoolExecutor.

    Returns the number of results output (or displayed, for --view).
    """
    # Cheap usage errors first, before any thread or model starts.
    like_records = _like_records(like_paths)
    # Each dependent task is wrapped in a closure that calls .result()
    # on its inputs -- the executor schedules Futures, workers blocked
    # on .result() don't consume CPU. max_workers=4 covers the model,
    # cache index + scan, query encoding and scoring branches;
    # higher counts left idle threads competing during the encode loop
    # and added ~9% to cold-large wall time.
    ex = ThreadPoolExecutor(max_workers=4, thread_name_prefix="grape")
    try:
        # Two independent roots, started in parallel.
        f_model = ex.submit(_load_model, model_name, pretrained, quiet, cache)
        f_cache_ctx = ex.submit(
            _resolve_and_index_cache, model_name, pretrained, cache,
        )
        f_scan = ex.submit(_scan_files, path_args, recursive, cache, report)

        # vstack of cached embeddings; overlaps with model load + encoding.
        f_prepared = ex.submit(
            lambda: _prepare_cached_embeddings(
                f_scan.result(), f_cache_ctx.result(), cached_only,
            ),
        )

        # Text keyword embeddings (None when no text keywords). Waits for
        # the scan: unless there are new images to encode (prepared[3]),
        # the text is encoded without loading torch.
        f_text_emb = ex.submit(
            lambda: _encode_keywords(
                f_model.result(), score_keywords, prompt_templates,
                f_cache_ctx.result(), cache,
                images_to_encode=bool(f_prepared.result()[3]),
            ),
        ) if score_keywords else None
        # --like image embeddings (None when no --like). Depends on
        # cache_context so cached --like embeddings match exactly.
        f_like_emb = ex.submit(
            lambda: _encode_like_images(
                f_model.result(), like_records, f_cache_ctx.result(), cache,
            ),
        ) if like_records else None
        # Combined query matrix: [text keywords..., like embeddings...].
        f_query = ex.submit(
            lambda: _combine_query_embeddings(
                f_text_emb.result() if f_text_emb is not None else None,
                f_like_emb.result() if f_like_emb is not None else None,
            ),
        )
        # Image encoding needs only the model; scoring waits for the query.
        f_score = ex.submit(
            lambda: _score_all(
                f_prepared.result(), f_model.result(), f_query.result,
                cache, report, quiet, verbose,
            ),
        )
        # _score_all asks for the query only after encoding every new
        # image, so watch f_query too: a failed keyword encode ends the
        # run now, not after the whole library is encoded.
        watched: list[Future[Any]] = [f_query, f_score]
        wait(watched, return_when=FIRST_EXCEPTION)
        if f_query.done():
            f_query.result()  # raises its error, if any
        table = f_score.result()
    finally:
        # After a failure, don't wait for the remaining work; run()
        # exits without joining the threads.
        ex.shutdown(wait=False, cancel_futures=True)

    if not table.paths:
        # Checked after encoding: the scan lists candidates, and only
        # decoding shows which files are images.
        print("grape: no images found", file=sys.stderr)
        return 0

    # Post-processing and output run on the main thread (pywebview
    # requires it, and stdout is cleaner without thread interleaving).
    ranking = _filter_and_sort(
        table, keywords, exclude_keywords, like_paths,
        threshold, top, quiet,
    )
    return _emit(
        ranking, keywords, exclude_keywords, like_paths,
        scores, verbose, print0, view, quiet,
    )


def _configure_logging(*, verbose: bool, quiet: bool) -> None:
    """grape's messages at INFO (DEBUG with -v); other libraries only at WARNING.

    Libraries such as open_clip and httpx log routine INFO chatter
    ("Parsing model identifier ...", HTTP requests) that would otherwise
    show on every run.
    """
    if quiet and not verbose:
        return
    # -v is for diagnosing slow or stuck runs: stamp each line.
    fmt = "%(name)s: %(message)s"
    if verbose:
        fmt = "%(asctime)s.%(msecs)03d " + fmt
    logging.basicConfig(
        level=logging.WARNING, format=fmt, datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stderr,
    )
    logging.getLogger("grape").setLevel(logging.DEBUG if verbose else logging.INFO)


def _sigint_handler(verbose: bool):
    """Hard-exit on Ctrl-C: torch threads otherwise wedge the shutdown.

    With -v, dump every thread's stack first so a hang shows where it is.
    """
    def handler(*_):
        if verbose:
            faulthandler.dump_traceback(all_threads=True)
        os._exit(128 + signal.SIGINT)
    return handler


def _stub_imports_HACK() -> None:
    """Put stand-ins in sys.modules for heavy modules open_clip imports
    but grape doesn't use, so importing open_clip takes ~3 s less.

    For the CLI only: they're process-wide, which grape as a library
    shouldn't impose on the program importing it. grape.model drops any
    stub a model needs the real module for.
    """
    def stub(name: str, **attrs: Any) -> None:
        if name in sys.modules:  # already imported for real
            return
        module = types.ModuleType(name, "grape startup stub")
        for attr, value in attrs.items():
            setattr(module, attr, value)
        sys.modules[name] = module

    # HF text towers; plain CLIP and SigLIP don't need them. (Not CoCa's
    # or timm's modules: open_clip 4 imports from the first and imports
    # timm elsewhere anyway, so stubbing them saved nothing, and a timm
    # stub broke loading a timm-based model, like the default, later on.)
    stub("transformers")

    # torchvision.ops pulls in torch._dynamo and sympy (~1.3 s), and grape
    # never calls torch.compile. torch uses `disable` as a decorator.
    def disable(fn: Any = None, recursive: bool = True, **kwargs: Any) -> Any:
        if fn is None:
            return disable
        return fn

    stub("torch._dynamo.utils", is_compile_supported=lambda: False)
    stub("torch._dynamo", disable=disable, utils=sys.modules["torch._dynamo.utils"])


def main() -> int:
    """Run grape; return the exit status, as grep does.

    0: something matched. 1: nothing matched. 2: an error, even if
    some results were printed.
    """
    _stub_imports_HACK()
    parser = _build_parser()

    args = parser.parse_args()
    signal.signal(signal.SIGINT, _sigint_handler(args.verbose))
    if args.threshold is not None:
        print("grape: -t/--threshold is deprecated and will be removed",
              file=sys.stderr)

    _configure_logging(verbose=args.verbose, quiet=args.quiet)
    sep = args.keyword_separator
    keywords = parse_keywords(args.keywords, sep) if args.keywords else []
    exclude_keywords: list[str] = []
    if args.exclude:
        exclude_keywords = parse_keywords(args.exclude, sep)
    prompt_templates = _parse_prompt_templates(parser, args.ensemble_prompts)
    model_name, pretrained = _validate_model_arg(parser, args.model)
    score_keywords = keywords + exclude_keywords
    like_paths = args.like

    if not keywords and not like_paths:
        parser.error("at least one of -k/--keywords or --like is required")
    if args.cached_only and args.no_cache:
        parser.error("--cached-only and --no-cache are mutually exclusive")
    if args.top is not None and args.top < 1:
        parser.error("-n/--top must be at least 1")

    # Before opening the cache: a mistyped path shouldn't create or touch it.
    try:
        _check_paths(args.path)
    except GrapeError as e:
        print(f"grape: {e}", file=sys.stderr)
        return 2

    # Open cache before scanning so iter_image_records can skip files
    # already known not to be images.
    cache_cm: AbstractContextManager[EmbeddingCache | None]
    if not args.no_cache:
        import sqlite3

        from grape.cache import EmbeddingCache

        # Default cache: auto-mkdir, fail soft. User --cache: as-is, fail hard.
        is_default_cache = args.cache == parser.get_default("cache")
        try:
            if is_default_cache:
                os.makedirs(os.path.dirname(args.cache), exist_ok=True)
            cache_cm = closing(EmbeddingCache(args.cache))
        except sqlite3.OperationalError as e:
            if is_default_cache:
                print(f"grape: cache disabled: {args.cache}: {e}", file=sys.stderr)
                cache_cm = nullcontext()
            else:
                print(f"grape: cannot open cache {args.cache}: {e}", file=sys.stderr)
                return 2
        except sqlite3.DatabaseError as e:
            if is_default_cache:
                print(f"grape: cache disabled: {args.cache}: {e}", file=sys.stderr)
                cache_cm = nullcontext()
            else:
                print(
                    f"grape: cache corrupted: {args.cache}\n"
                    f"grape: delete it and retry",
                    file=sys.stderr,
                )
                return 2
        except OSError as e:
            # makedirs of the default cache parent failed.
            print(f"grape: cache disabled: {args.cache}: {e}", file=sys.stderr)
            cache_cm = nullcontext()
    else:
        cache_cm = nullcontext()

    report = ScanReport()
    with cache_cm as cache:
        try:
            n_shown = _run_pipeline(
                score_keywords=score_keywords,
                keywords=keywords,
                exclude_keywords=exclude_keywords,
                like_paths=like_paths,
                model_name=model_name,
                pretrained=pretrained,
                prompt_templates=prompt_templates,
                cache=cache,
                report=report,
                cached_only=args.cached_only,
                quiet=args.quiet,
                path_args=_expand_stdin_paths(args.path),
                recursive=args.recursive,
                threshold=args.threshold,
                top=args.top,
                scores=args.scores,
                verbose=args.verbose,
                print0=args.print0,
                view=args.view,
            )
        except GrapeError as e:
            # From the main thread, or an executor worker via .result().
            print(f"grape: {e}", file=sys.stderr)
            return 2

    if report.had_error:
        return 2
    if n_shown == 0:
        return 1
    return 0


def run() -> None:
    """Console entry point: main(), then exit without interpreter teardown.

    Tearing down torch and open_clip takes ~1s after a run that loaded the
    model (~20ms on a cached run), and nothing left needs it. os._exit
    skips buffered-output flushing too, so flush stdout first. Every
    exit goes this way, errors included: a normal exit would wait for the
    pipeline's worker threads, which may still be encoding the library.
    """
    try:
        try:
            status = main()
        finally:
            # Inside the outer try: the reader may close before this flush.
            sys.stdout.flush()
    except SystemExit as e:
        # Same statuses as a normal SystemExit exit.
        if e.code is None:
            status = 0
        elif isinstance(e.code, int):
            status = e.code
        else:
            print(e.code, file=sys.stderr)
            status = 1
    except BrokenPipeError:
        # The reader went away (`grape ... | head`).
        status = 1
    except BaseException:
        traceback.print_exc()
        status = 2
    sys.stderr.flush()
    os._exit(status)



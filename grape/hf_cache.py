"""HF Hub cache filesystem probing -- no torch/open_clip imports.

Replicates the model_id resolution and weight-file discovery from
grape.model without pulling in heavy dependencies.  Only needs os
and pathlib.  This lets the CLI skip the ~1.5s torch import on
warm-cache runs.
"""

from __future__ import annotations

import os
from pathlib import Path

WEIGHT_FILENAMES = (
    "open_clip_model.safetensors",
    "open_clip_pytorch_model.safetensors",
    "open_clip_pytorch_model.bin",
)


def hf_cache_root() -> Path:
    """Return the huggingface hub cache root directory.

    Mirrors HF_HUB_CACHE in huggingface_hub/constants.py: HF_HUB_CACHE,
    then HUGGINGFACE_HUB_CACHE, then $HF_HOME/hub, where HF_HOME
    defaults to $XDG_CACHE_HOME/huggingface (or ~/.cache/huggingface).
    """
    xdg_cache = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    hf_home = os.environ.get("HF_HOME", os.path.join(xdg_cache, "huggingface"))
    hf_home = os.path.expandvars(os.path.expanduser(hf_home))
    legacy = os.environ.get("HUGGINGFACE_HUB_CACHE", os.path.join(hf_home, "hub"))
    hub_cache = os.environ.get("HF_HUB_CACHE", legacy)
    return Path(os.path.expandvars(os.path.expanduser(hub_cache)))


def cached_file_from_repo(repo_id: str, filename: str) -> str | None:
    """Return cached file path for ``repo_id/filename`` if present."""
    repo_dir = hf_cache_root() / f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None

    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        commit = ref_main.read_text(encoding="utf-8").strip()
        if commit:
            candidate = snapshots_dir / commit / filename
            if candidate.is_file():
                return str(candidate)

    newest: Path | None = None
    newest_mtime = -1
    for snapshot in snapshots_dir.iterdir():
        candidate = snapshot / filename
        if not candidate.is_file():
            continue
        mtime = candidate.stat().st_mtime_ns
        if mtime > newest_mtime:
            newest = candidate
            newest_mtime = mtime
    if newest is None:
        return None
    return str(newest)


def resolve_model_id(hf_hub: str) -> str:
    """Resolve model_id from an hf_hub repo string by probing the cache.

    Returns ``hf_hub@commit`` if cached weights are found, or just
    ``hf_hub`` as a fallback.
    """
    for filename in WEIGHT_FILENAMES:
        cached = cached_file_from_repo(hf_hub, filename)
        if cached:
            commit = Path(cached).parent.name
            return f"{hf_hub}@{commit}"
    return hf_hub


def cached_weight_file(hf_hub: str, commit: str) -> Path | None:
    """The weight file in snapshot *commit* (by its name there), or None."""
    snapshot = (
        hf_cache_root() / f"models--{hf_hub.replace('/', '--')}"
        / "snapshots" / commit
    )
    for filename in WEIGHT_FILENAMES:
        candidate = snapshot / filename
        if candidate.is_file():
            return candidate
    return None


def cached_weight_blob(hf_hub: str, commit: str) -> str | None:
    """Realpath of the weight file in snapshot *commit*, or None.

    HF hub snapshots are symlinks into ``blobs/<sha256>``, so two
    snapshots that resolve to the same realpath hold identical weights.
    """
    path = cached_weight_file(hf_hub, commit)
    if path is None:
        return None
    return os.path.realpath(path)


def find_cached_weight(hf_hub: str) -> str | None:
    """Return the local path to cached model weights, or None."""
    for filename in WEIGHT_FILENAMES:
        cached = cached_file_from_repo(hf_hub, filename)
        if cached is not None:
            return cached
    return None

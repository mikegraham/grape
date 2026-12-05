"""Tests for HF Hub cache filesystem probing (no torch, no network)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from grape import hf_cache


def _make_snapshot(
    root: Path,
    repo_id: str,
    commit: str,
    filename: str,
    *,
    write_ref: bool = True,
) -> Path:
    """Create ``models--org--repo/snapshots/<commit>/<filename>``."""
    repo_dir = root / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / commit
    snapshot.mkdir(parents=True, exist_ok=True)
    weight = snapshot / filename
    weight.write_bytes(b"weights")
    if write_ref:
        ref = repo_dir / "refs" / "main"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(commit, encoding="utf-8")
    return weight


@pytest.fixture
def hub(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    return root


# --- hf_cache_root env resolution ---

@pytest.fixture
def no_hf_env(monkeypatch):
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME",
                 "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)


def test_root_prefers_hf_hub_cache(tmp_path, monkeypatch, no_hf_env):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "new"))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "legacy"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "ignored"))
    assert hf_cache.hf_cache_root() == tmp_path / "new"


def test_root_then_legacy_hub_cache(tmp_path, monkeypatch, no_hf_env):
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "legacy"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "ignored"))
    assert hf_cache.hf_cache_root() == tmp_path / "legacy"


def test_root_then_hf_home(tmp_path, monkeypatch, no_hf_env):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hfhome"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "ignored"))
    assert hf_cache.hf_cache_root() == tmp_path / "hfhome" / "hub"


def test_root_then_xdg_cache_home(tmp_path, monkeypatch, no_hf_env):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert hf_cache.hf_cache_root() == tmp_path / "xdg" / "huggingface" / "hub"


def test_root_default_location(no_hf_env):
    assert hf_cache.hf_cache_root() == (
        Path.home() / ".cache" / "huggingface" / "hub"
    )


def test_root_expands_user(monkeypatch, no_hf_env):
    monkeypatch.setenv("HF_HUB_CACHE", "~/hfcache")
    assert hf_cache.hf_cache_root() == Path.home() / "hfcache"


def test_root_matches_huggingface_hub(tmp_path, monkeypatch, no_hf_env):
    """Agree with huggingface_hub itself, which reads the env at import."""
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "legacy"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    out = subprocess.run(
        [sys.executable, "-c",
         "from huggingface_hub import constants; print(constants.HF_HUB_CACHE)"],
        capture_output=True, text=True, check=True,
    )
    assert Path(out.stdout.strip()) == hf_cache.hf_cache_root()


# --- cached_file_from_repo ---

def test_cached_file_uses_refs_main(hub):
    _make_snapshot(hub, "org/model", "abc123", "open_clip_model.safetensors")
    got = hf_cache.cached_file_from_repo(
        "org/model", "open_clip_model.safetensors"
    )
    assert got is not None
    assert got.endswith(
        os.path.join("snapshots", "abc123", "open_clip_model.safetensors")
    )


def test_cached_file_missing_repo_returns_none(hub):
    assert hf_cache.cached_file_from_repo(
        "org/absent", "open_clip_model.safetensors"
    ) is None


def test_cached_file_newest_snapshot_when_no_ref(hub):
    older = _make_snapshot(
        hub, "org/model", "old", "open_clip_pytorch_model.bin",
        write_ref=False,
    )
    newer = _make_snapshot(
        hub, "org/model", "new", "open_clip_pytorch_model.bin",
        write_ref=False,
    )
    os.utime(older, ns=(1_000_000_000, 1_000_000_000))
    os.utime(newer, ns=(2_000_000_000, 2_000_000_000))
    got = hf_cache.cached_file_from_repo(
        "org/model", "open_clip_pytorch_model.bin"
    )
    assert got is not None
    assert os.path.join("snapshots", "new", "") in got


# --- resolve_model_id / find_cached_weight ---

def test_resolve_model_id_appends_commit(hub):
    _make_snapshot(hub, "org/model", "deadbeef", "open_clip_model.safetensors")
    assert hf_cache.resolve_model_id("org/model") == "org/model@deadbeef"


def test_resolve_model_id_fallback_when_uncached(hub):
    assert hf_cache.resolve_model_id("org/uncached") == "org/uncached"


def test_find_cached_weight_hit_and_miss(hub):
    assert hf_cache.find_cached_weight("org/model") is None
    _make_snapshot(
        hub, "org/model", "c0ffee", "open_clip_pytorch_model.safetensors"
    )
    got = hf_cache.find_cached_weight("org/model")
    assert got is not None
    assert got.endswith("open_clip_pytorch_model.safetensors")

"""Tests for image discovery (no model needed)."""

import os

import numpy as np
import pytest
from PIL import Image

from grape.cache import EmbeddingCache
from grape.search import iter_image_records


def _scan(directory, recursive=False, cache=None):
    return [r.path for r in iter_image_records(directory, recursive, cache)]


def test_finds_images(fixtures_dir):
    images = _scan(str(fixtures_dir), recursive=False)
    names = {os.path.basename(p) for p in images}
    assert "dog.jpg" in names
    assert "cat.jpg" in names


def test_recursive_finds_subdirs(fixtures_dir):
    images = _scan(str(fixtures_dir), recursive=True)
    names = {os.path.basename(p) for p in images}
    assert "sunset.jpg" in names


def test_non_recursive_skips_subdirs(fixtures_dir):
    images = _scan(str(fixtures_dir), recursive=False)
    names = {os.path.basename(p) for p in images}
    assert "sunset.jpg" not in names


def test_nonexistent_dir():
    images = _scan("/tmp/nonexistent_dir_grape_test")
    assert images == []


def test_scan_lists_every_file_without_opening(tmp_path, monkeypatch):
    """The scan is a walk plus a stat: it never opens a file. Whether a
    file is an image is decided when it's decoded for encoding."""
    Image.new("RGB", (1, 1)).save(tmp_path / "photo.dat", format="JPEG")
    (tmp_path / "fake.jpg").write_bytes(b"not an image at all")
    (tmp_path / "notes.txt").write_bytes(b"hello world")

    def _fail_open(*_args, **_kwargs):
        pytest.fail("the scan must not open files")

    monkeypatch.setattr("PIL.Image.open", _fail_open)
    names = {os.path.basename(p) for p in _scan(str(tmp_path))}
    assert names == {"photo.dat", "fake.jpg", "notes.txt"}


def test_iter_image_records_includes_cache_keys(tmp_path):
    image_path = tmp_path / "real.jpg"
    Image.new("RGB", (1, 1)).save(image_path, format="JPEG")

    records = list(iter_image_records(str(tmp_path)))
    assert len(records) == 1
    record = records[0]
    assert record.path == str(image_path)
    assert record.path_key == str(image_path)
    assert isinstance(record.file_stat, str)


# --- scanning with a cache ---

def test_scan_skips_files_recorded_as_not_images(tmp_path):
    lib = tmp_path / "lib"
    lib.mkdir()
    Image.new("RGB", (1, 1)).save(lib / "real.jpg", format="JPEG")
    (lib / "data.bin").write_bytes(b"not an image")

    cache = EmbeddingCache(tmp_path / "test.db")
    assert len(_scan(str(lib), cache=cache)) == 2
    cache.put_not_image(lib / "data.bin")  # as _score_all does
    images = _scan(str(lib), cache=cache)
    assert {os.path.basename(p) for p in images} == {"real.jpg"}
    cache.close()


def test_scan_retries_recorded_non_image_once_it_changes(tmp_path):
    """A not_images row is keyed by stat: replace the file and it's a
    candidate again."""
    lib = tmp_path / "lib"
    lib.mkdir()
    bad = lib / "file.dat"
    bad.write_bytes(b"not an image")

    cache = EmbeddingCache(tmp_path / "test.db")
    cache.put_not_image(bad)
    assert _scan(str(lib), cache=cache) == []

    Image.new("RGB", (1, 1)).save(bad, format="PNG")
    assert len(_scan(str(lib), cache=cache)) == 1
    cache.close()


def test_recursive_symlink_cycle_terminates(tmp_path):
    """Symlink cycles must not cause infinite traversal."""
    sub_a = tmp_path / "a"
    sub_b = tmp_path / "a" / "b"
    sub_a.mkdir()
    sub_b.mkdir()
    # Create a cycle: a/b/loop -> a
    (sub_b / "loop").symlink_to(sub_a)
    Image.new("RGB", (1, 1)).save(sub_a / "img.jpg", format="JPEG")

    images = _scan(str(tmp_path), recursive=True)
    # The image should appear exactly once, not infinitely.
    names = [os.path.basename(p) for p in images]
    assert names.count("img.jpg") == 1


def _symlinked_tree(root):
    """Images reached directly, via a symlinked file, a symlinked dir, and
    a symlink cycle; plus a non-image and a dangling link."""
    real = root / "real"
    (real / "sub").mkdir(parents=True)
    other = root / "other"
    other.mkdir()
    Image.new("RGB", (2, 2)).save(real / "a.jpg")
    Image.new("RGB", (2, 2)).save(real / "sub" / "sp ace.png")
    Image.new("RGB", (2, 2)).save(other / "b.jpg")
    (real / "notes.txt").write_text("not an image")
    (real / "linkdir").symlink_to(other)
    (real / "filelink.jpg").symlink_to(other / "b.jpg")
    (real / "sub" / "cycle").symlink_to(real)
    (real / "dangling.jpg").symlink_to(root / "missing")
    return real


def test_scan_without_dir_fd_support_matches(tmp_path, monkeypatch):
    """Where os.scandir can't take an fd (Windows), the path-based fallback
    must yield the same display paths, cache keys, and stat tokens."""
    real = _symlinked_tree(tmp_path)
    monkeypatch.chdir(tmp_path)
    via_fd = sorted(iter_image_records("real", recursive=True))
    monkeypatch.setattr(os, "supports_fd", set())
    via_path = sorted(iter_image_records("real", recursive=True))

    assert via_path == via_fd
    assert [r.path for r in via_fd] == [
        os.path.join("real", *p.split("/")) for p in (
            "a.jpg", "filelink.jpg", "linkdir/b.jpg", "notes.txt", "sub/sp ace.png",
        )
    ]
    assert via_fd[1].path_key == str((tmp_path / "other" / "b.jpg").resolve())
    assert via_fd[0].path_key == str((real / "a.jpg").resolve())


@pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="needs /proc/self/fd",
)
def test_scan_closes_directory_fds(tmp_path):
    real = _symlinked_tree(tmp_path)
    before = len(os.listdir("/proc/self/fd"))
    list(iter_image_records(str(real), recursive=True))
    abandoned = iter_image_records(str(real), recursive=True)
    next(abandoned)
    abandoned.close()
    assert len(os.listdir("/proc/self/fd")) == before


def test_scan_lists_broken_and_non_image_fixtures(fixtures_dir):
    """truncated.jpg and not_an_image.mp4 are candidates; encoding finds
    out they aren't images (see test_load_frames_rejects_truncated_jpeg)."""
    # The broken file has its own folder, so a search over the fixtures
    # (the README's example) reports no error.
    names = set()
    for folder in (fixtures_dir, fixtures_dir.parent / "broken"):
        images = _scan(str(folder), recursive=False)
        names.update(os.path.basename(p) for p in images)
    assert {"truncated.jpg", "not_an_image.mp4"} <= names


def test_not_image_takes_priority_over_image_hit(tmp_path):
    """A file in both image_paths and not_image_hits is excluded.

    This happens when a file was once embedded successfully but later
    found to be broken (e.g. truncated).  not_images must win.
    """
    scan_dir = tmp_path / "images"
    scan_dir.mkdir()
    bad = scan_dir / "broken.jpg"
    bad.write_bytes(b"not a real image")

    cache = EmbeddingCache(tmp_path / "test.db")
    # Simulate: file has a stale embedding from a previous run.
    cache.put(bad, "old-model", np.ones((1, 4), dtype=np.float32))
    # And it was also recorded as not-image (e.g. by _score_all).
    cache.put_not_image(bad)

    records = list(iter_image_records(str(scan_dir), cache=cache))
    assert len(records) == 0, "not_image should take priority over image_hit"
    cache.close()

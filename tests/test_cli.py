"""Tests for CLI argument parsing, formatting, and error handling."""

import os
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import pytest
from PIL import Image

from grape.cache import EmbeddingIndex
from grape.cli import (
    DEFAULT_PROMPT_ENSEMBLE,
    GrapeError,
    ScanReport,
    ScoreTable,
    _combined_scores,
    _encode_like_images,
    _expand_stdin_paths,
    _format_results,
    _like_records,
    _shell_quote,
    _user_cache_dir,  # the real one: conftest patches grape.cli's
    main,
    parse_keywords,
)
from grape.search import ImageRecord, ScoredImage
from grape.view import _format_html, _show_in_webview


def _no_such_file(path) -> str:
    """The OS's own wording for a missing file (Windows words it differently)."""
    try:
        os.stat(path)
    except FileNotFoundError as e:
        return e.strerror
    raise AssertionError(f"{path} exists")


def run_main(args, monkeypatch):
    """Call main() in-process so coverage is tracked.

    Returns (stdout, stderr, exit_code).
    """
    import io

    monkeypatch.setattr("sys.argv", ["grape", *args])
    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr("sys.stdout", out)
    monkeypatch.setattr("sys.stderr", err)
    try:
        code = main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
    return out.getvalue(), err.getvalue(), code


def test_cached_run_imports_stay_light():
    """A fully cached run needs none of PIL, tqdm, torch or grape.view."""
    import subprocess
    import sys

    code = (
        "import sys, grape.cli;"
        "print([m for m in ('PIL', 'tqdm', 'torch', 'grape.view') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True,
    )
    assert out.stdout.strip() == "[]"


@pytest.mark.skipif(
    not os.path.isdir("/proc/self/task"), reason="needs /proc/self/task",
)
def test_import_starts_no_blas_threads_and_leaves_env_alone():
    """numpy's BLAS is capped at one thread, but only for numpy: the env
    var must be gone again so torch keeps its own threading."""
    import subprocess
    import sys

    code = (
        "import os; os.environ.pop('OPENBLAS_NUM_THREADS', None);"
        "import grape.cli;"
        "print(len(os.listdir('/proc/self/task')),"
        " os.environ.get('OPENBLAS_NUM_THREADS'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=True,
    )
    assert out.stdout.split() == ["1", "None"]


def test_threshold_prints_deprecation_notice(tmp_path, monkeypatch):
    image_path = tmp_path / "a.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)
    _, err, code = run_main(["-t", "0.2", "-k", "dog", str(image_path)], monkeypatch)
    assert code == 0
    assert "-t/--threshold is deprecated" in err


# --- parse_keywords ---

def test_parse_keywords_splits_on_comma():
    assert parse_keywords("cat,dog") == ["cat", "dog"]


def test_parse_keywords_strips_whitespace():
    assert parse_keywords(" cat , dog ") == ["cat", "dog"]


def test_parse_keywords_preserves_phrases():
    assert parse_keywords("golden retriever,tennis ball") == [
        "golden retriever",
        "tennis ball",
    ]


def test_parse_keywords_single():
    assert parse_keywords("single") == ["single"]


def test_parse_keywords_empty():
    assert parse_keywords(",,,") == []


def test_parse_keywords_custom_separator():
    assert parse_keywords("cat;dog", separator=";") == ["cat", "dog"]


def test_parse_keywords_empty_separator_no_split():
    """Empty separator treats the whole string as one keyword."""
    assert parse_keywords("red, white, and blue", separator="") == [
        "red, white, and blue",
    ]


def test_parse_keywords_empty_separator_blank_input():
    assert parse_keywords("  ", separator="") == []


# --- _expand_stdin_paths ---

def test_expand_stdin_paths_no_dash():
    assert _expand_stdin_paths(["a.jpg", "b.jpg"]) == ["a.jpg", "b.jpg"]


def test_expand_stdin_paths_reads_stdin(monkeypatch):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO("/a/one.jpg\n/b/two.jpg\n"))
    assert _expand_stdin_paths(["-"]) == ["/a/one.jpg", "/b/two.jpg"]


def test_expand_stdin_paths_mixed(monkeypatch):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO("/x.jpg\n"))
    assert _expand_stdin_paths(["a.jpg", "-", "b.jpg"]) == [
        "a.jpg", "/x.jpg", "b.jpg",
    ]


def test_expand_stdin_paths_skips_blank_lines(monkeypatch):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO("a.jpg\n\n\nb.jpg\n"))
    assert _expand_stdin_paths(["-"]) == ["a.jpg", "b.jpg"]


# --- _format_results ---

def test_format_results_shows_score_and_path():
    results = [
        ScoredImage(path="/a/dog.jpg", scores={"dog": 0.85}, score=0.85),
        ScoredImage(path="/a/cat.jpg", scores={"dog": 0.42}, score=0.42),
    ]
    output = _format_results(results, verbose=False, print0=False)
    lines = output.strip().split("\n")
    assert len(lines) == 2
    assert "0.850" in lines[0]
    assert "dog.jpg" in lines[0]
    assert "0.420" in lines[1]


def test_format_results_print0_nul_terminates_unquoted_paths():
    results = [
        ScoredImage(path="/a/my dog.jpg", scores={"dog": 0.85}, score=0.85),
        ScoredImage(path="/a/cat.jpg", scores={"dog": 0.42}, score=0.42),
    ]
    output = _format_results(results, verbose=False, print0=True)
    assert output == "0.850  /a/my dog.jpg\x000.420  /a/cat.jpg\x00"


def test_format_results_verbose_shows_breakdown():
    results = [
        ScoredImage(
            path="/a/img.jpg",
            scores={"dog": 0.8, "cat": 0.4}, score=0.6,
        ),
    ]
    output = _format_results(results, verbose=True, print0=False)
    assert "dog: 0.800" in output
    assert "cat: 0.400" in output


def _table(paths, sims):
    return ScoreTable(paths=paths, sims=np.array(sims, dtype=np.float32))


def test_scored_images_adjusts_score_and_labels_excludes():
    from grape.cli import _filter_and_sort, _scored_images

    table = _table(["/a/img.jpg"], [[0.9, 0.2]])
    ranking = _filter_and_sort(
        table, ["dog"], ["cat"], [],
        None, None, True,
    )
    results = _scored_images(ranking, ["dog"], ["cat"], [])
    assert results[0].score == pytest.approx(0.7)
    assert results[0].scores["dog"] == pytest.approx(0.9)
    assert results[0].scores["not:cat"] == pytest.approx(0.2)


def test_combined_scores_with_empty_include():
    sims = np.array([[0.2]], dtype=np.float32)
    assert _combined_scores(sims, 0, 1) == pytest.approx([-0.2])


def test_combined_scores_counts_like_as_include():
    """Columns are include, exclude, like: like joins the include mean."""
    sims = np.array([[0.8, 0.1, 0.4]], dtype=np.float32)
    assert _combined_scores(sims, 1, 1) == pytest.approx([0.6 - 0.1])


def test_filter_and_sort_ranks_best_first_ties_in_scan_order():
    from grape.cli import _filter_and_sort

    table = _table(
        ["/low.jpg", "/tie1.jpg", "/high.jpg", "/tie2.jpg"],
        [[0.1], [0.5], [0.9], [0.5]],
    )
    ranking = _filter_and_sort(
        table, ["dog"], [], [], None, None, True,
    )
    assert [table.paths[i] for i in ranking.order] == [
        "/high.jpg", "/tie1.jpg", "/tie2.jpg", "/low.jpg",
    ]
    assert ranking.scores == pytest.approx([0.9, 0.5, 0.5, 0.1])


def test_format_html_embeds_images(tmp_path):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path, format="JPEG")
    results = [
        ScoredImage(path=str(image_path), scores={"dog": 0.75}, score=0.75),
    ]

    html_doc = _format_html(results, ["dog"])
    assert "max-width: 100%" in html_doc
    assert "<img " in html_doc
    assert image_path.resolve().as_uri() in html_doc
    assert str(image_path.resolve()) in html_doc
    assert "0.750" in html_doc
    assert html_doc.index("0.750") < html_doc.index("<img ")


def test_format_html_structure(tmp_path):
    """Rendered HTML parses correctly and has the right structural bones."""
    from html.parser import HTMLParser

    images = []
    for i in range(3):
        p = tmp_path / f"img{i}.jpg"
        Image.new("RGB", (1, 1)).save(p, format="JPEG")
        images.append(p)
    results = [
        ScoredImage(path=str(p), scores={"dog": 0.5 + i * 0.1}, score=0.5 + i * 0.1)
        for i, p in enumerate(images)
    ]

    html_doc = _format_html(results, ["dog"])

    # Parses without error and collect tag counts.
    tags: dict[str, int] = {}

    class Counter(HTMLParser):
        def handle_starttag(self, tag, attrs):
            tags[tag] = tags.get(tag, 0) + 1
        def handle_decl(self, decl):
            tags["!doctype"] = tags.get("!doctype", 0) + 1

    Counter().feed(html_doc)

    assert tags.get("!doctype", 0) == 1, "missing doctype"
    assert tags.get("html", 0) == 1
    assert tags.get("head", 0) == 1
    assert tags.get("body", 0) == 1
    assert tags.get("style", 0) == 1
    assert tags.get("img", 0) == len(results), "one <img> per result"
    assert tags.get("meta", 0) >= 1, "missing <meta> tags"


def test_format_html_verbose_shows_breakdown(tmp_path):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path, format="JPEG")
    results = [
        ScoredImage(
            path=str(image_path),
            scores={"dog": 0.75, "cat": 0.25},
            score=0.75,
        ),
    ]

    html_doc = _format_html(results, ["dog", "cat"])
    assert "score: 0.750" in html_doc
    assert "dog: 0.750" in html_doc
    assert "cat: 0.250" in html_doc


def test_format_html_shows_original_path_text(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    image_path = Path("relative name.jpg")
    Image.new("RGB", (1, 1)).save(image_path, format="JPEG")
    results = [
        ScoredImage(path=str(image_path), scores={"dog": 0.75}, score=0.75),
    ]

    html_doc = _format_html(results, ["dog"])
    assert (
        "<span class=\"path\""
        " title=\"relative name.jpg\">relative name.jpg</span>"
    ) in html_doc
    assert str((tmp_path / image_path).as_uri()) in html_doc


def test_show_in_webview_calls_create_window_and_start(monkeypatch):
    calls: list[tuple] = []
    loaded_html: list[str] = []
    class FakeWebview:
        def __init__(self):
            self.settings = {"OPEN_DEVTOOLS_IN_DEBUG": True, "ALLOW_DOWNLOADS": False}

        def create_window(self, *args, **kwargs):
            calls.append(("create", args, kwargs))
            html_path = Path(url2pathname(urlparse(kwargs["url"]).path))
            loaded_html.append(html_path.read_text(encoding="utf-8"))

        def start(self, **kwargs):
            calls.append(("start", kwargs))

    fake_webview = FakeWebview()
    monkeypatch.setattr("grape.view.webview", fake_webview)
    assert _show_in_webview("<html>ok</html>") == []
    assert calls[0][0] == "create"
    assert calls[0][1] == ("grape results",)
    assert "url" in calls[0][2]
    assert calls[0][2]["width"] == 1280
    assert calls[0][2]["height"] == 900
    assert calls[0][2]["maximized"] is True
    assert calls[0][2]["resizable"] is True
    assert calls[0][2]["text_select"] is True
    assert calls[0][2]["zoomable"] is True
    assert calls[0][2]["min_size"] == (480, 320)
    assert loaded_html == ["<html>ok</html>"]
    assert calls[1][0] == "start"
    assert calls[1][1]["debug"] is True
    assert Path(calls[1][1]["icon"]).is_file()  # shipped with the package
    assert fake_webview.settings["OPEN_DEVTOOLS_IN_DEBUG"] is False
    assert fake_webview.settings["ALLOW_DOWNLOADS"] is True


# --- argument validation ---

def test_bad_model_format(monkeypatch):
    _, err, code = run_main(["--model", "noslash", "-k", "dog", "x.jpg"], monkeypatch)
    assert code != 0
    assert "model_name/pretrained" in err


def test_empty_keywords_errors(tmp_path, monkeypatch):
    image_path = tmp_path / "empty keywords.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _, err, code = run_main(["-q", "-k", ",,,", str(image_path)], monkeypatch)
    assert code != 0
    assert "keyword" in err.lower() or "--like" in err.lower()


def test_empty_exclude_keywords_errors(tmp_path, monkeypatch):
    image_path = tmp_path / "empty exclude.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)
    out, _, code = run_main(
        ["-q", "-s", "-x", ",,,", "-k", "dog", str(image_path)],
        monkeypatch,
    )
    assert code == 0
    assert "0.750" in out


def test_exclude_only_without_include_or_like_is_error(tmp_path, monkeypatch):
    """Exclude-only queries are nonsensical (ranks by least similar)."""
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _, err, code = run_main(
        ["-q", "-x", "cat", str(image_path)],
        monkeypatch,
    )
    assert code != 0
    assert "keyword" in err.lower() or "--like" in err.lower()


def test_both_keyword_lists_empty_is_error(tmp_path, monkeypatch):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _, err, code = run_main(
        ["-q", "-x", ",,,", "-k", ",,,", str(image_path)],
        monkeypatch,
    )
    assert code != 0
    assert "keyword" in err.lower()


def test_count_short_flag_is_rejected(monkeypatch):
    _, err, code = run_main(["-c", "-k", "dog", "x.jpg"], monkeypatch)
    assert code != 0
    assert "unrecognized arguments: -c" in err


def test_count_long_flag_is_rejected(monkeypatch):
    _, err, code = run_main(["--count", "-k", "dog", "x.jpg"], monkeypatch)
    assert code != 0
    assert "unrecognized arguments: --count" in err


def test_cached_run_draws_no_progress_bar(tmp_path, monkeypatch):
    """Nothing to encode must not draw an empty "Encoding: 0it" bar."""
    from grape.cache import EmbeddingCache
    from grape.cli import DEFAULT_MODEL

    image = tmp_path / "a.jpg"
    Image.new("RGB", (2, 2)).save(image)
    emb = np.ones((1, 4), dtype=np.float32)
    db = tmp_path / "c.db"
    cache = EmbeddingCache(db)
    cache.put_model_id(*DEFAULT_MODEL.split("/", 1), "model-a")
    cache.put(image, "model-a", emb)
    cache.put_text_embeddings(
        "model-a", [(t.format("dog"), emb) for t in DEFAULT_PROMPT_ENSEMBLE],
    )
    cache.close()

    _, err, code = run_main(
        ["--cache", str(db), "-k", "dog", str(image)], monkeypatch,
    )
    assert code == 0
    assert "Encoding" not in err


@pytest.mark.parametrize("print0", [False, True])
def test_view_prints_selected_paths_on_close(tmp_path, monkeypatch, print0):
    """--view prints the images clicked in the window: shell-quoted words
    on one line, ready to paste as arguments, or raw with -print0."""
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)
    other = "it's.jpg"
    selected = [str(image_path), other]
    monkeypatch.setattr("grape.view._show_in_webview", lambda _html, **_: selected)
    args = ["-q", "--view", "-k", "dog", str(image_path)]
    out, _, code = run_main(args + (["-print0"] if print0 else []), monkeypatch)
    assert code == 0
    if print0:
        assert out == f"{image_path}\0it's.jpg\0"
    else:
        expected = f"{_shell_quote(str(image_path))} {_shell_quote(other)}\n"
        assert out == expected


def test_module_entry_point_flushes_before_fast_exit(tmp_path):
    """run() ends with os._exit, which drops buffered stdout: piped output
    must still arrive."""
    import subprocess
    import sys

    from grape.cache import EmbeddingCache
    from grape.cli import DEFAULT_MODEL

    image = tmp_path / "a.jpg"
    Image.new("RGB", (2, 2)).save(image)
    emb = np.ones((1, 4), dtype=np.float32)
    db = tmp_path / "c.db"
    cache = EmbeddingCache(db)
    cache.put_model_id(*DEFAULT_MODEL.split("/", 1), "model-a")
    cache.put(image, "model-a", emb)
    cache.put_text_embeddings(
        "model-a", [(t.format("dog"), emb) for t in DEFAULT_PROMPT_ENSEMBLE],
    )
    cache.close()

    out = subprocess.run(
        [sys.executable, "-m", "grape", "-q", "--cache", str(db),
         "-k", "dog", str(image)],
        capture_output=True, text=True, check=True,
    )
    assert out.stdout == f"{_shell_quote(str(image))}\n"


def test_closed_stdout_pipe_exits_quietly():
    """`grape ... | head` exits 1 with no BrokenPipeError traceback."""
    import subprocess
    import sys

    code = (
        "import sys, grape.cli as c;"
        "c.main = lambda: sys.stdout.write('x\\n' * 1_000_000);"
        "c.run()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert proc.stdout.readline() == "x\n"
    proc.stdout.close()
    assert proc.stderr.read() == ""
    assert proc.wait() == 1


# Windows reports this write as EINVAL, not a broken pipe.
@pytest.mark.skipif(sys.platform == "win32", reason="EINVAL on Windows")
def test_stdout_closed_before_final_flush_exits_quietly():
    """Output still buffered when main() returns, to a reader that has
    already gone: exit 1 with no traceback."""
    import subprocess
    import sys

    # main() buffers a line, then returns once the reader has gone.
    code = (
        "import sys, grape.cli as c;"
        "c.main = lambda: (sys.stdout.write('x\\n'), sys.stdin.read());"
        "c.run()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    proc.stdout.close()
    proc.stdin.close()
    assert proc.stderr.read() == ""
    assert proc.wait() == 1


def test_unexpected_error_exits_without_waiting_for_workers():
    """An unexpected error exits 2 with its traceback at once, not after
    the pipeline's worker threads finish."""
    import subprocess
    import sys

    code = (
        "import threading, grape.cli as c\n"
        "from concurrent.futures import ThreadPoolExecutor\n"
        "def main():\n"
        "    ex = ThreadPoolExecutor(1)\n"
        "    ex.submit(threading.Event().wait)\n"
        "    ex.shutdown(wait=False)\n"
        "    raise RuntimeError('boom')\n"
        "c.main = main\n"
        "c.run()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 2
    assert proc.stderr.startswith("Traceback")
    assert proc.stderr.endswith("RuntimeError: boom\n")


# --- error paths ---

def test_nonexistent_path_errors(monkeypatch):
    _stub_pipeline(monkeypatch)
    _, err, code = run_main(
        ["-q", "-k", "dog", "/tmp/grape_nonexistent_path_xyz"],
        monkeypatch,
    )
    assert code == 2
    assert "No such file" in err


def test_dir_without_r_warns(tmp_path, monkeypatch):
    """Passing a directory without -r warns and finds no images."""
    Image.new("RGB", (1, 1)).save(tmp_path / "img.jpg", format="JPEG")
    _stub_pipeline(monkeypatch)
    _, err, code = run_main(["-q", "-k", "dog", str(tmp_path)], monkeypatch)
    assert "Is a directory" in err


def test_no_images_exits(tmp_path, monkeypatch):
    """Empty directory with -r exits with an error."""
    _stub_pipeline(monkeypatch)
    _, err, code = run_main(["-q", "-R", "-k", "dog", str(tmp_path)], monkeypatch)
    assert code == 1
    assert "no images found" in err


def test_cache_bare_filename_is_accepted(tmp_path, monkeypatch):
    """``--cache grape.db`` (no directory part) opens the cache in CWD."""
    image = tmp_path / "img.jpg"
    Image.new("RGB", (1, 1)).save(image, format="JPEG")
    _stub_pipeline(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _, _, code = run_main(
        ["-q", "--cache", "grape.db", "-k", "dog", str(image)], monkeypatch,
    )
    assert code == 0
    assert (tmp_path / "grape.db").exists()


def _fake_score_table(prepared, sims_row):
    """Score every (uncached) scanned item with the same similarities."""
    *_, uncached_items = prepared
    return ScoreTable(
        paths=[item.path for item in uncached_items],
        sims=np.array([sims_row] * len(uncached_items), dtype=np.float32),
    )


def _stub_pipeline(monkeypatch, score=0.75):
    """Stub the delayed pipeline tasks so tests don't load the real model.

    Replaces _load_model, _encode_keywords, _resolve_and_index_cache,
    and _score_all with plain plain function stubs that return
    lightweight fake objects so tests don't load the real model.
    """
    import grape.cli as cli_mod

    def _fake_load_model(model_name, pretrained, quiet, cache=None):
        return object()

    def _fake_encode_keywords(
        model, score_keywords, prompt_templates, cache_context, cache,
        images_to_encode,
    ):
        return object()

    def _fake_resolve_and_index_cache(model_name, pretrained, cache):
        return (None, None)

    def _fake_prepare_cached_embeddings(items, cache_context, cached_only=False):
        return (None, [], [], items)

    def _fake_score_all(prepared, model, get_query, cache, report, quiet, verbose):
        get_query()  # like the real one: query errors still fail the run
        return _fake_score_table(prepared, [score])

    def _fake_encode_like_images(model, like_paths, cache_context, cache):
        return np.ones((len(like_paths), 2), dtype=np.float32)

    def _fake_combine_query_embeddings(text_emb, like_emb):
        return object()

    monkeypatch.setattr(cli_mod, "_load_model", _fake_load_model)
    monkeypatch.setattr(cli_mod, "_encode_keywords", _fake_encode_keywords)
    monkeypatch.setattr(
        cli_mod, "_encode_like_images", _fake_encode_like_images,
    )
    monkeypatch.setattr(
        cli_mod, "_combine_query_embeddings", _fake_combine_query_embeddings,
    )
    monkeypatch.setattr(
        cli_mod, "_resolve_and_index_cache", _fake_resolve_and_index_cache,
    )
    monkeypatch.setattr(
        cli_mod, "_prepare_cached_embeddings", _fake_prepare_cached_embeddings,
    )
    monkeypatch.setattr(cli_mod, "_score_all", _fake_score_all)


def test_default_output_shell_quotes_paths(tmp_path, monkeypatch):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)
    out, _, code = run_main(["-q", "-k", "dog", str(image_path)], monkeypatch)
    assert code == 0
    assert out == f"{_shell_quote(str(image_path))}\n"


def test_path_output_skips_score_breakdowns(tmp_path, monkeypatch):
    """Plain and -print0 output need only paths."""
    import grape.cli as cli_mod

    image_path = tmp_path / "a.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)

    def _fail(*_args, **_kwargs):
        raise AssertionError("score breakdowns built for path-only output")

    monkeypatch.setattr(cli_mod, "_scored_images", _fail)
    for flags in ([], ["-print0"]):
        _, _, code = run_main(
            ["-q", *flags, "-k", "dog", str(image_path)], monkeypatch,
        )
        assert code == 0


def test_relative_file_path_kept_relative_in_output(tmp_path, monkeypatch):
    """Relative input → relative display (cache key uses realpath separately)."""
    image_path = tmp_path / "kitten.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)
    monkeypatch.chdir(tmp_path)

    out, _, code = run_main(["-q", "-k", "dog", "kitten.jpg"], monkeypatch)
    assert code == 0
    assert out == "kitten.jpg\n"


def test_recursive_relative_dir_keeps_relative_paths(tmp_path, monkeypatch):
    """`grape -R photos` emits photos/foo.jpg, not /abs/.../photos/foo.jpg."""
    sub = tmp_path / "photos"
    sub.mkdir()
    Image.new("RGB", (1, 1)).save(sub / "kitten.jpg")
    _stub_pipeline(monkeypatch)
    monkeypatch.chdir(tmp_path)

    out, _, code = run_main(["-q", "-R", "-k", "dog", "photos"], monkeypatch)
    assert code == 0
    assert out == os.path.join("photos", "kitten.jpg") + "\n"


def test_recursive_dot_prefix_preserved_like_find(tmp_path, monkeypatch):
    """`grape -R .` emits ./foo.jpg, matching `find .` and `rg --files .`."""
    Image.new("RGB", (1, 1)).save(tmp_path / "kitten.jpg")
    _stub_pipeline(monkeypatch)
    monkeypatch.chdir(tmp_path)

    out, _, code = run_main(["-q", "-R", "-k", "dog", "."], monkeypatch)
    assert code == 0
    assert out == os.path.join(".", "kitten.jpg") + "\n"


def test_stdin_dot_prefix_preserved(tmp_path, monkeypatch):
    """`find . | grape -` keeps the leading ./ that find emits."""
    Image.new("RGB", (1, 1)).save(tmp_path / "kitten.jpg")
    _stub_pipeline(monkeypatch)
    monkeypatch.chdir(tmp_path)
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO("./kitten.jpg\n"))

    out, _, code = run_main(["-q", "-k", "dog", "-"], monkeypatch)
    assert code == 0
    assert out == "./kitten.jpg\n"


def test_stdin_and_recursive_share_cache_key_through_symlink(tmp_path):
    """`find <symlink> | grape -` and `grape -R <symlink>` share cache keys.

    Regression: iter_image_records used to push the unresolved entry.path
    onto its walk stack, so files reached through a symlinked subdirectory
    were cached under their non-realpath display path.  Stdin mode (which
    realpaths each file arg) then missed those cache entries and treated
    the same file as new -- producing the symptom of stdin mode "finding"
    files recursive mode wouldn't (because they had been silently cached
    under a different key).
    """
    from grape.cli import _scan_files

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    bad = real_dir / "data.bin"
    bad.write_bytes(b"not an image")

    # /scan/link -> /real, so /scan/link/data.bin and /real/data.bin
    # are aliases for the same physical file.
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    (scan_dir / "link").symlink_to(real_dir)

    # The not_images row _score_all writes uses the scan's path_key, so
    # both routes must produce the same key for the same file.
    via_recursive = _scan_files([str(scan_dir)], True, None, ScanReport())
    via_stdin = _scan_files(
        [str(scan_dir / "link" / "data.bin")], False, None, ScanReport(),
    )

    keys = {(r.path_key, r.file_stat) for r in via_recursive + via_stdin}
    assert len(keys) == 1
    assert next(iter(keys))[0] == os.path.realpath(bad)


def test_print0_outputs_raw_nul_terminated_paths(tmp_path, monkeypatch):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)
    out, _, code = run_main(
        ["-q", "-print0", "-k", "dog", str(image_path)], monkeypatch,
    )
    assert code == 0
    assert out == f"{image_path}\0"


def test_scores_output_shell_quotes_paths(tmp_path, monkeypatch):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)
    out, _, code = run_main(["-q", "-s", "-k", "dog", str(image_path)], monkeypatch)
    assert code == 0
    assert _shell_quote(str(image_path)) in out


def test_print0_with_scores_nul_terminates_raw_path(tmp_path, monkeypatch):
    """-print0 composes with -s like grep -Z: unquoted path, NUL, no newline."""
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)
    out, _, code = run_main(
        ["-q", "-print0", "-s", "-k", "dog", str(image_path)], monkeypatch,
    )
    assert code == 0
    assert out == f"0.750  {image_path}\0"


def test_print0_with_verbose_keeps_breakdown_line(tmp_path, monkeypatch):
    """-print0 -v: NUL after the path, breakdown line still newline-terminated."""
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)
    out, _, code = run_main(
        ["-q", "-print0", "-v", "-k", "dog", str(image_path)], monkeypatch,
    )
    assert code == 0
    head = f"0.750  {image_path}\0"
    assert out.startswith(head)
    breakdown = out[len(head):]
    assert breakdown.endswith("\n")
    assert "\0" not in breakdown
    assert "dog: 0.750" in breakdown


def test_exclude_keywords_adjusts_output_score(tmp_path, monkeypatch):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)

    # Custom stub that returns different scores per keyword
    import grape.cli as cli_mod

    def _fake_score_all(prepared, model, get_query, cache, report, quiet, verbose):
        get_query()  # like the real one: query errors still fail the run
        return _fake_score_table(prepared, [0.9, 0.2])

    _stub_pipeline(monkeypatch)
    monkeypatch.setattr(cli_mod, "_score_all", _fake_score_all)

    out, _, code = run_main(
        ["-q", "-s", "-x", "cat", "-k", "dog", str(image_path)],
        monkeypatch,
    )
    assert code == 0
    assert "0.700" in out
    assert _shell_quote(str(image_path)) in out


def test_exclude_alias_anti_is_rejected(tmp_path, monkeypatch):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _, err, code = run_main(
        ["-q", "-s", "--anti", "cat", "-k", "dog", str(image_path)],
        monkeypatch,
    )
    assert code != 0
    assert "unrecognized arguments: --anti" in err


def test_exclude_verbose_shows_not_keyword(tmp_path, monkeypatch):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)

    import grape.cli as cli_mod

    def _fake_score_all(prepared, model, get_query, cache, report, quiet, verbose):
        get_query()  # like the real one: query errors still fail the run
        return _fake_score_table(prepared, [0.9, 0.2])

    _stub_pipeline(monkeypatch)
    monkeypatch.setattr(cli_mod, "_score_all", _fake_score_all)

    out, _, code = run_main(
        ["-q", "-v", "-x", "cat", "-k", "dog", str(image_path)],
        monkeypatch,
    )
    assert code == 0
    assert "not:cat: 0.200" in out


def test_ensemble_prompts_uses_default_template_set(tmp_path, monkeypatch):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    captured: dict[str, object] = {}

    import grape.cli as cli_mod

    def _fake_encode_keywords(
        model, score_keywords, prompt_templates, cache_context, cache,
        images_to_encode,
    ):
        captured["prompt_templates"] = prompt_templates
        return object()

    _stub_pipeline(monkeypatch)
    monkeypatch.setattr(cli_mod, "_encode_keywords", _fake_encode_keywords)

    out, _, code = run_main(
        ["-q", "-k", "dog", str(image_path)],
        monkeypatch,
    )
    assert code == 0
    assert out == f"{_shell_quote(str(image_path))}\n"
    assert captured["prompt_templates"] == DEFAULT_PROMPT_ENSEMBLE
    assert DEFAULT_PROMPT_ENSEMBLE == ["{}"]


def test_ensemble_prompts_custom_templates_override_default(tmp_path, monkeypatch):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    captured: dict[str, object] = {}

    import grape.cli as cli_mod

    def _fake_encode_keywords(
        model, score_keywords, prompt_templates, cache_context, cache,
        images_to_encode,
    ):
        captured["prompt_templates"] = prompt_templates
        return object()

    _stub_pipeline(monkeypatch)
    monkeypatch.setattr(cli_mod, "_encode_keywords", _fake_encode_keywords)

    out, _, code = run_main(
        [
            "-q",
            "--ensemble-prompts",
            "one {},two {}",
            "-k", "dog",
            str(image_path),
        ],
        monkeypatch,
    )
    assert code == 0
    assert out == f"{_shell_quote(str(image_path))}\n"
    assert captured["prompt_templates"] == ["one {}", "two {}"]


def test_encode_keywords_rejects_prompts_averaging_to_zero():
    from grape.cli import _encode_keywords

    emb = np.array([[1.0, 0.0]], dtype=np.float32)

    class _Cache:
        def get_text_embeddings(self, model_id, texts):
            return {"a x": emb, "b x": -emb}

    with pytest.raises(ValueError, match="average to zero"):
        _encode_keywords(
            object(), ["x"], ["a {}", "b {}"], ("m", None), _Cache(),
            images_to_encode=False,
        )


# --- cached model_id vs. the HF cache on disk (issue #14) ---

_WEIGHT = "open_clip_model.safetensors"


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """An empty HF hub cache under tmp_path, with torch resolution banned."""
    import grape.model

    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    monkeypatch.setattr(
        grape.model, "resolve_model_id",
        lambda *a: pytest.fail("cached run must not resolve via torch"),
    )
    return root


def _hub_snapshot(root, repo_id, commit, blob, *, ref=False):
    """Create ``snapshots/<commit>/<weight>`` as an HF-style symlink into
    ``blobs/<blob>``, writing the blob if it doesn't exist yet."""
    repo_dir = root / f"models--{repo_id.replace('/', '--')}"
    blob_path = repo_dir / "blobs" / blob
    blob_path.parent.mkdir(parents=True, exist_ok=True)
    if not blob_path.exists():
        blob_path.write_bytes(b"weights:" + blob.encode())
    snapshot = repo_dir / "snapshots" / commit
    snapshot.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.join("..", "..", "blobs", blob), snapshot / _WEIGHT)
    if ref:
        (repo_dir / "refs").mkdir(exist_ok=True)
        (repo_dir / "refs" / "main").write_text(commit, encoding="utf-8")


def _seeded_cache(tmp_path, stored_id, image):
    from grape.cache import EmbeddingCache

    cache = EmbeddingCache(tmp_path / "c.db")
    cache.put_model_id("ViT-B-32", "laion2b_s34b_b79k", stored_id)
    cache.put(image, stored_id, np.ones((1, 4), dtype=np.float32))
    return cache


def _resolve(cache):
    from grape.cli import _resolve_and_index_cache

    return _resolve_and_index_cache("ViT-B-32", "laion2b_s34b_b79k", cache)


def test_refresh_renames_rows_when_new_snapshot_has_same_blob(hub, tmp_path):
    _hub_snapshot(hub, "org/repo", "old", "abc")
    _hub_snapshot(hub, "org/repo", "new", "abc", ref=True)
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    cache = _seeded_cache(tmp_path, "org/repo@old", image)

    model_id, index = _resolve(cache)

    assert model_id == "org/repo@new"
    assert cache.get_model_id("ViT-B-32", "laion2b_s34b_b79k") == "org/repo@new"
    assert cache.get(image, "org/repo@new") is not None
    assert cache.get(image, "org/repo@old") is None
    assert len(index.rows) == 1
    assert {p for p, _ in index.rows} == {os.path.realpath(image)}
    cache.close()


def test_refresh_starts_fresh_when_new_snapshot_has_other_blob(hub, tmp_path):
    _hub_snapshot(hub, "org/repo", "old", "abc")
    _hub_snapshot(hub, "org/repo", "new", "def", ref=True)
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    cache = _seeded_cache(tmp_path, "org/repo@old", image)

    model_id, index = _resolve(cache)

    assert model_id == "org/repo@new"
    assert cache.get_model_id("ViT-B-32", "laion2b_s34b_b79k") == "org/repo@new"
    assert cache.get(image, "org/repo@new") is None
    assert cache.get(image, "org/repo@old") is not None
    assert index.rows == {}
    cache.close()


def test_refresh_starts_fresh_when_old_snapshot_is_gone(hub, tmp_path):
    _hub_snapshot(hub, "org/repo", "new", "abc", ref=True)
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    cache = _seeded_cache(tmp_path, "org/repo@old", image)

    model_id, index = _resolve(cache)

    assert model_id == "org/repo@new"
    assert cache.get_model_id("ViT-B-32", "laion2b_s34b_b79k") == "org/repo@new"
    assert cache.get(image, "org/repo@new") is None
    assert index.rows == {}
    cache.close()


def test_refresh_migrates_bare_hf_hub_id_once_weights_are_cached(
    hub, tmp_path,
):
    _hub_snapshot(hub, "org/repo", "new", "abc", ref=True)
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    cache = _seeded_cache(tmp_path, "org/repo", image)

    model_id, index = _resolve(cache)

    assert model_id == "org/repo@new"
    assert cache.get_model_id("ViT-B-32", "laion2b_s34b_b79k") == "org/repo@new"
    assert cache.get(image, "org/repo@new") is not None
    assert len(index.rows) == 1
    cache.close()


def test_refresh_leaves_non_hf_hub_id_alone(hub, tmp_path, monkeypatch):
    from grape import hf_cache

    monkeypatch.setattr(
        hf_cache, "resolve_model_id",
        lambda *a: pytest.fail("no hf_hub: nothing to probe"),
    )
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    cache = _seeded_cache(tmp_path, "ViT-B-32/laion2b_s34b_b79k", image)

    model_id, index = _resolve(cache)

    assert model_id == "ViT-B-32/laion2b_s34b_b79k"
    assert len(index.rows) == 1
    cache.close()


def test_refresh_leaves_id_alone_when_no_weights_are_cached(hub, tmp_path):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    cache = _seeded_cache(tmp_path, "org/repo@old", image)

    model_id, index = _resolve(cache)

    assert model_id == "org/repo@old"
    assert cache.get_model_id("ViT-B-32", "laion2b_s34b_b79k") == "org/repo@old"
    assert len(index.rows) == 1
    cache.close()


def test_refresh_leaves_opaque_id_alone(hub, tmp_path):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"x")
    cache = _seeded_cache(tmp_path, "model-a", image)

    model_id, index = _resolve(cache)

    assert model_id == "model-a"
    assert cache.get_model_id("ViT-B-32", "laion2b_s34b_b79k") == "model-a"
    assert len(index.rows) == 1
    cache.close()


def test_encode_keywords_post_load_mismatch_warns_and_uses_loaded_id(caplog):
    from grape.cli import _encode_keywords

    emb = np.array([[1.0, 0.0]], dtype=np.float32)

    class _Model:
        def encode_texts(self, texts):
            return np.vstack([emb] * len(texts))

        def model_id(self):
            return "org/repo@other"

    class _Cache:
        def __init__(self):
            self.stored = []

        def get_text_embeddings(self, model_id, texts):
            return {}

        def put_text_embeddings(self, model_id, pairs):
            self.stored.append((model_id, [t for t, _ in pairs]))

        def rename_model_id(self, old, new):
            pytest.fail("unrelated ids must not be renamed")

    cache = _Cache()
    with caplog.at_level("WARNING", logger="grape"):
        out = _encode_keywords(
            _Model(), ["dog"], ["a {}"], ("org/repo@old", None), cache,
            images_to_encode=True,
        )

    assert out.shape == (1, 2)
    assert cache.stored == [("org/repo@other", ["a dog"])]
    assert any(
        "model_id changed after load" in r.message
        and "'org/repo@old'" in r.message and "'org/repo@other'" in r.message
        for r in caplog.records
    )


def test_ensemble_prompts_template_without_placeholder_errors(monkeypatch):
    _, err, code = run_main(
        ["--ensemble-prompts", "bad template", "-k", "dog", "x.jpg"],
        monkeypatch,
    )
    assert code != 0
    assert "must include '{}'" in err


def test_view_calls_webview_with_html(tmp_path, monkeypatch):
    image_path = tmp_path / "my photo.jpg"
    Image.new("RGB", (1, 1)).save(image_path)
    _stub_pipeline(monkeypatch)
    captured: list[str] = []

    def _show(html_doc, **_):
        captured.append(html_doc)
        return []  # nothing selected

    monkeypatch.setattr("grape.view._show_in_webview", _show)
    out, _, code = run_main(["-q", "--view", "-k", "dog", str(image_path)], monkeypatch)
    assert code == 0
    assert out == ""
    assert len(captured) == 1
    html_doc = captured[0]
    assert "<img " in html_doc
    assert image_path.resolve().as_uri() in html_doc
    assert str(image_path.resolve()) in html_doc
    assert html_doc.index("0.750") < html_doc.index("<img ")


def test_score_all_uses_in_memory_cache_index():
    from grape.cli import (
        _prepare_cached_embeddings,
        _score_all,
    )

    class _NoDbCache:
        """No methods: any DB lookup raises AttributeError."""

    items = [
        ImageRecord(
            path="/tmp/a.jpg",
            path_key="/tmp/a.jpg",
            file_stat="stat-a",
        )
    ]
    cached_index = EmbeddingIndex(
        rows={("/tmp/a.jpg", "stat-a"): 0},
        matrix=np.array([[1.0, 0.0]], dtype=np.float32),
    )
    text_emb = np.array([[1.0, 0.0]], dtype=np.float32)
    cache_context = ("model-id", cached_index)

    prepared = _prepare_cached_embeddings(
        items, cache_context,
    )

    table = _score_all(
        prepared, object(), lambda: text_emb,
        _NoDbCache(), ScanReport(), True, False,
    )

    assert table.paths == ["/tmp/a.jpg"]
    assert table.sims == pytest.approx(np.array([[1.0]]))


def test_reboot_does_not_reencode_cached_images(tmp_path):
    """End-to-end guard for the 0.3.0 device-id fix.

    A pre-0.3.0 row stored the real st_dev; after a reboot/remount the
    live scan computes a different dev. Through the real scan + index +
    split, the file must route to cached_items (reuse), never
    uncached_items (re-encode). Unlike the cache-unit tests, this covers
    the actual pipeline decision a user depends on -- and it would still
    fail if canonicalization regressed, since the scan record's fresh
    stat differs from the stored one only in the dev field.
    """
    import json

    from grape.cache import EmbeddingCache
    from grape.cli import _prepare_cached_embeddings
    from grape.search import iter_image_records

    scan_dir = tmp_path / "images"
    scan_dir.mkdir()
    img = scan_dir / "real.jpg"
    Image.new("RGB", (2, 2)).save(img, format="JPEG")

    cache = EmbeddingCache(tmp_path / "c.db")
    emb = np.arange(4, dtype=np.float32).reshape(1, 4)
    cache.put(img, "model-a", emb)

    # Rewrite the stored row to hold a real device number, as a row
    # cached before 0.3.0 would.
    key = str(img.resolve())
    stored = cache._conn.execute(
        "SELECT file_stat FROM embeddings WHERE path = ?", (key,)
    ).fetchone()[0]
    fields = json.loads(stored)
    fields[3] = 4242
    cache._conn.execute(
        "UPDATE embeddings SET file_stat = ? WHERE path = ?",
        (json.dumps(fields), key),
    )
    cache._conn.commit()

    items = list(iter_image_records(str(scan_dir), cache=cache))
    cached_index = cache.embedding_index_for_model("model-a")
    image_emb, cached_rows, cached_items, uncached_items = (
        _prepare_cached_embeddings(
            items,
            ("model-a", cached_index),
        )
    )

    assert [r.path for r in cached_items] == [str(img)]
    assert uncached_items == []
    np.testing.assert_array_equal(image_emb[cached_rows], emb)
    cache.close()


def test_score_all_duplicate_like_paths_keep_separate_scores():
    """--like /a/ref.jpg --like /b/ref.jpg must preserve both scores.

    Previously, like scores were stored in the same dict as keyword scores
    keyed by basename -- so two like images with the same filename would
    overwrite each other.  Now like_scores is a separate list of
    (path, similarity) tuples, avoiding collisions entirely.
    """
    from grape.cli import (
        _filter_and_sort,
        _prepare_cached_embeddings,
        _score_all,
        _scored_images,
    )

    class _NoDbCache:
        """No methods: any DB lookup raises AttributeError."""

    items = [
        ImageRecord(
            path="/tmp/a.jpg",
            path_key="/tmp/a.jpg",
            file_stat="stat-a",
        )
    ]
    cached_index = EmbeddingIndex(
        rows={("/tmp/a.jpg", "stat-a"): 0},
        matrix=np.array([[1.0, 0.0]], dtype=np.float32),
    )
    # One text keyword + two like images (same basename, different dirs).
    text_keywords = ["dog"]
    like_paths = ["/x/ref.jpg", "/y/ref.jpg"]
    query_emb = np.array(
        [
            [1.0, 0.0],   # "dog"
            [0.0, 1.0],   # like /x/ref.jpg
            [1.0, 1.0],   # like /y/ref.jpg
        ],
        dtype=np.float32,
    )
    cache_context = ("model-id", cached_index)

    prepared = _prepare_cached_embeddings(
        items, cache_context,
    )

    table = _score_all(
        prepared, object(), lambda: query_emb,
        _NoDbCache(), ScanReport(), True, False,
    )
    ranking = _filter_and_sort(
        table, text_keywords, [], like_paths, None, None, True,
    )
    results = _scored_images(ranking, text_keywords, [], like_paths)

    assert len(results) == 1
    r = results[0]
    # Text keyword score is in the dict.
    assert "dog" in r.scores
    # Both like images have their own entry in like_scores.
    assert len(r.like_scores) == 2
    assert r.like_scores[0][0] == "/x/ref.jpg"
    assert r.like_scores[1][0] == "/y/ref.jpg"
    # The two like scores are different (different query vectors).
    assert r.like_scores[0][1] != pytest.approx(r.like_scores[1][1])



def test_scan_files_includes_cache_metadata(tmp_path):
    """_scan_files returns items with cache metadata for plain files."""
    image_path = tmp_path / "a.jpg"
    Image.new("RGB", (1, 1)).save(image_path)

    from grape.cli import _scan_files

    items = _scan_files(
        [str(image_path)], False, None, ScanReport())

    assert len(items) == 1
    item = items[0]
    assert isinstance(item, ImageRecord)
    assert item.path == str(image_path)
    assert item.path_key == str(image_path.resolve())
    # file_stat must be the exact stat token the cache keys on, not just
    # some bracketed string. Asserting equality with the real token keeps
    # this behavioral (and insensitive to the token's internal format).
    from grape.cache import stat_key_from_stat
    assert item.file_stat == stat_key_from_stat(os.stat(item.path_key))


def test_scan_files_lists_files_without_opening_them(tmp_path, monkeypatch):
    """Directories and direct paths alike: every file is a candidate, none
    is opened; _score_all's decode decides (and records non-images)."""
    from grape.cli import _scan_files

    scan_dir = tmp_path / "images"
    scan_dir.mkdir()
    Image.new("RGB", (2, 2)).save(scan_dir / "a.jpg")
    mp4 = tmp_path / "video.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x1cftypisom")
    txt = tmp_path / "readme.txt"
    txt.write_text("not an image")

    def _fail_open(*_args, **_kwargs):
        raise AssertionError("the scan must not open files")

    monkeypatch.setattr("PIL.Image.open", _fail_open)
    items = _scan_files(
        [str(scan_dir), str(mp4), str(txt)], True, None, ScanReport(),
    )

    assert [item.path for item in items] == [
        str(scan_dir / "a.jpg"), str(mp4), str(txt),
    ]


# --- _format_query_summary ---

def test_format_query_summary_keywords_only():
    from grape.cli import _format_query_summary
    assert _format_query_summary(["dog", "cat"], []) == "dog, cat"


def test_format_query_summary_with_like():
    from grape.cli import _format_query_summary
    result = _format_query_summary(["dog"], [], like_names=["ref.jpg"])
    assert result == "dog; like: ref.jpg"


def test_format_query_summary_with_exclude():
    from grape.cli import _format_query_summary
    result = _format_query_summary(["dog"], ["cat"])
    assert result == "dog; excluding: cat"


def test_format_query_summary_all_parts():
    from grape.cli import _format_query_summary
    result = _format_query_summary(
        ["dog"], ["cat"], like_names=["ref.jpg"],
    )
    assert result == "dog; like: ref.jpg; excluding: cat"


def test_format_query_summary_no_keywords():
    from grape.cli import _format_query_summary
    assert _format_query_summary([], []) == "(no keywords)"


# --- _format_results with like_scores ---

def test_format_results_verbose_shows_like_scores():
    results = [
        ScoredImage(
            path="/a/img.jpg",
            scores={"dog": 0.8},
            like_scores=[("/x/ref.jpg", 0.95)],
            score=0.875,
        ),
    ]
    output = _format_results(results, verbose=True, print0=False)
    assert "dog: 0.800" in output
    assert "like:ref.jpg: 0.950" in output


# --- _score_all error handling ---

class _PerImageModel:
    """Fake-model base: batched encode_images over a fake's encode_image,
    returning unreadable files' errors in place like CLIPModel does."""

    def encode_images(self, paths):
        results = []
        for path in paths:
            try:
                results.append(self.encode_image(path))
            except (OSError, SyntaxError) as e:
                results.append(e)
        return results


def test_score_all_skips_syntax_error():
    """SyntaxError during image encoding is caught and recorded as not-image."""
    from grape.cli import (
        _prepare_cached_embeddings,
        _score_all,
    )

    class _RaisingModel(_PerImageModel):
        def model_id(self):
            return "test-model"
        def encode_image(self, path):
            raise SyntaxError("Not a PNG file")

    class _TrackingCache:
        def __init__(self):
            self.not_images = []
        def get(self, path, model_id, *, path_key=None, file_stat=None):
            return None
        def put(self, path, model_id, emb, *, path_key=None, file_stat=None):
            pass
        def put_not_image(self, path, *, path_key=None, file_stat=None):
            self.not_images.append(str(path))
        def deferred_commits(self):
            return nullcontext()

    items = [
        ImageRecord(
            path="/tmp/bad.png",
            path_key="/tmp/bad.png",
            file_stat="stat-bad",
        ),
    ]
    text_emb = np.array([[1.0, 0.0]], dtype=np.float32)
    cache_context = ("model-id", None)
    tracking = _TrackingCache()

    prepared = _prepare_cached_embeddings(
        items, cache_context,
    )

    table = _score_all(
        prepared, _RaisingModel(), lambda: text_emb,
        tracking, ScanReport(), True, False,
    )

    assert table.paths == []
    assert table.sims.shape == (0, 1)
    assert "/tmp/bad.png" in tracking.not_images


def test_score_all_skips_oserror_no_errno():
    """OSError with errno=None (PIL format error) is caught; real errors propagate."""
    from grape.cli import (
        _prepare_cached_embeddings,
        _score_all,
    )

    class _RaisingModel(_PerImageModel):
        def model_id(self):
            return "test-model"
        def encode_image(self, path):
            raise OSError("cannot identify image file")

    items = [
        ImageRecord(
            path="/tmp/bad.jpg",
            path_key="/tmp/bad.jpg",
            file_stat="stat-bad",
        ),
    ]
    text_emb = np.array([[1.0, 0.0]], dtype=np.float32)
    cache_context = ("model-id", None)

    prepared = _prepare_cached_embeddings(
        items, cache_context,
    )

    table = _score_all(
        prepared, _RaisingModel(), lambda: text_emb,
        None, ScanReport(), True, False,
    )

    assert table.paths == []
    assert table.sims.shape == (0, 1)


def test_score_all_skips_unreadable_file_without_caching(capsys):
    """An unreadable file (errno set) is reported and skipped, not cached."""
    import errno

    from grape.cli import (
        _prepare_cached_embeddings,
        _score_all,
    )

    class _RaisingModel(_PerImageModel):
        def model_id(self):
            return "test-model"
        def encode_image(self, path):
            raise PermissionError(
                errno.EACCES, "Permission denied", str(path),
            )

    class _RecordingCache:
        def __init__(self):
            self.not_images: list[str] = []
        def deferred_commits(self):
            return nullcontext()
        def get(self, *args, **kwargs):
            return None
        def put(self, *args, **kwargs):
            pass
        def put_not_image(self, path, **kwargs):
            self.not_images.append(path)

    items = [
        ImageRecord(
            path="/tmp/gone.jpg",
            path_key="/tmp/gone.jpg",
            file_stat="stat-gone",
        ),
    ]
    text_emb = np.array([[1.0, 0.0]], dtype=np.float32)
    cache_context = ("model-id", None)

    prepared = _prepare_cached_embeddings(
        items, cache_context,
    )

    cache = _RecordingCache()
    table = _score_all(
        prepared, _RaisingModel(), lambda: text_emb,
        cache, ScanReport(), False, False,
    )
    assert table.paths == []
    assert cache.not_images == []
    assert "grape: /tmp/gone.jpg: Permission denied" in capsys.readouterr().err


def test_score_all_verbose_prints_uncached_paths(capsys):
    """Verbose mode prints each uncached file's path to stderr."""
    from grape.cli import (
        _prepare_cached_embeddings,
        _score_all,
    )

    class _StubModel(_PerImageModel):
        def model_id(self):
            return "test-model"
        def encode_image(self, path):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    items = [
        ImageRecord(
            path="/tmp/photo-one.jpg",
            path_key="/tmp/photo-one.jpg",
            file_stat="stat-1",
        ),
        ImageRecord(
            path="/tmp/photo-two.jpg",
            path_key="/tmp/photo-two.jpg",
            file_stat="stat-2",
        ),
    ]
    text_emb = np.array([[1.0, 0.0]], dtype=np.float32)
    cache_context = ("model-id", None)

    prepared = _prepare_cached_embeddings(
        items, cache_context,
    )

    _score_all(
        prepared, _StubModel(), lambda: text_emb,
        None, ScanReport(), True, True,
    )

    err = capsys.readouterr().err
    assert "/tmp/photo-one.jpg" in err
    assert "/tmp/photo-two.jpg" in err


def test_score_all_non_verbose_omits_uncached_paths(capsys):
    """Without -v, per-file paths are not printed during encoding."""
    from grape.cli import (
        _prepare_cached_embeddings,
        _score_all,
    )

    class _StubModel(_PerImageModel):
        def model_id(self):
            return "test-model"
        def encode_image(self, path):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    items = [
        ImageRecord(
            path="/tmp/silent-photo.jpg",
            path_key="/tmp/silent-photo.jpg",
            file_stat="stat-s",
        ),
    ]
    text_emb = np.array([[1.0, 0.0]], dtype=np.float32)
    cache_context = ("model-id", None)

    prepared = _prepare_cached_embeddings(
        items, cache_context,
    )

    _score_all(
        prepared, _StubModel(), lambda: text_emb,
        None, ScanReport(), True, False,
    )

    err = capsys.readouterr().err
    assert "/tmp/silent-photo.jpg" not in err


# --- _scan_files with cached not-images ---

def test_scan_files_skips_direct_file_cached_as_not_image(tmp_path):
    """Direct file arg known as not-image via cache is skipped."""
    from grape.cache import EmbeddingCache
    from grape.cli import _scan_files

    jpg = tmp_path / "real.jpg"
    Image.new("RGB", (1, 1)).save(jpg)
    bad = tmp_path / "bad.dat"
    bad.write_bytes(b"not an image")

    cache = EmbeddingCache(tmp_path / "test.db")
    cache.put_not_image(bad)

    items = _scan_files(
        [str(jpg), str(bad)], False, cache, ScanReport())

    assert len(items) == 1
    assert items[0].path == str(jpg)
    cache.close()


# --- corrupt cache ---

def test_corrupt_cache_prints_message(tmp_path, monkeypatch):
    """Corrupt cache file produces a helpful error, not a traceback."""
    db = tmp_path / "bad.db"
    db.write_bytes(b"not a sqlite database")
    img = tmp_path / "img.jpg"
    Image.new("RGB", (1, 1)).save(img, format="JPEG")

    _, err, code = run_main(
        ["-q", "--cache", str(db), "-k", "dog", str(img)],
        monkeypatch,
    )
    assert code == 2
    assert "corrupted" in err
    assert str(db) in err


# --- _filter_and_sort ---

def test_filter_and_sort_threshold(capsys):
    """--threshold filters results below the cutoff."""
    from grape.cli import _filter_and_sort
    table = _table(["/a.jpg", "/b.jpg", "/c.jpg"], [[0.8], [0.3], [0.5]])
    out = _filter_and_sort(
        table,
        ["dog"], [], [], threshold=0.4, top=None, quiet=True,
    )
    assert out.scores == pytest.approx([0.8, 0.5])


def test_filter_and_sort_top_n(capsys):
    """--top limits to N highest-scoring results."""
    from grape.cli import _filter_and_sort
    table = _table(
        [f"/{i}.jpg" for i in range(4)], [[0.3], [0.8], [0.5], [0.7]],
    )
    out = _filter_and_sort(
        table,
        ["dog"], [], [], threshold=None, top=2, quiet=True,
    )
    assert out.scores == pytest.approx([0.8, 0.7])


def test_filter_and_sort_status_message(capsys):
    """Without quiet, prints image count and query to stderr."""
    from grape.cli import _filter_and_sort
    _filter_and_sort(
        _table(["/a.jpg"], [[0.5]]),
        ["sunset"], [], [], threshold=None, top=None, quiet=False,
    )
    err = capsys.readouterr().err
    assert "1 image" in err
    assert "sunset" in err


# --- _like_records / _encode_like_images ---

class _CountingModel:
    """Fake model: counts encode_image calls, returns a fixed embedding."""

    def __init__(self):
        self.calls = 0

    def model_id(self):
        return "m"

    def encode_image(self, path):
        self.calls += 1
        return np.ones((1, 4), dtype=np.float32)


class _RaisingLikeModel:
    def __init__(self, exc):
        self._exc = exc

    def model_id(self):
        return "m"

    def encode_image(self, path):
        raise self._exc


def _like(*paths):
    return _like_records([str(p) for p in paths])


def test_like_records_missing_file_is_clean_error(tmp_path):
    missing = tmp_path / "missing.jpg"
    with pytest.raises(
        GrapeError,
        match=rf"^{re.escape(str(missing))}: {re.escape(_no_such_file(missing))}$",
    ):
        _like(missing)


def test_like_records_directory_is_clean_error(tmp_path):
    with pytest.raises(
        GrapeError, match=rf"^{re.escape(str(tmp_path))}: Is a directory$",
    ):
        _like(tmp_path)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs mkfifo")
def test_like_records_fifo_is_clean_error(tmp_path):
    """A FIFO would block forever in Image.open; reject it up front."""
    fifo = tmp_path / "pipe.jpg"
    os.mkfifo(fifo)
    with pytest.raises(
        GrapeError, match=rf"^{re.escape(str(fifo))}: Not a regular file$",
    ):
        _like(fifo)


def test_like_records_keeps_display_path_and_keys(tmp_path):
    img = tmp_path / "ref.jpg"
    Image.new("RGB", (2, 2)).save(img, format="JPEG")
    link = tmp_path / "link.jpg"
    link.symlink_to(img)
    (record,) = _like(link)
    assert record.path == str(link)
    assert record.path_key == os.path.realpath(img)
    assert record.file_stat


def test_encode_like_images_caches_miss(tmp_path):
    """A --like miss is written back, so the next run is a hit."""
    from grape.cache import EmbeddingCache

    img = tmp_path / "ref.jpg"
    Image.new("RGB", (2, 2)).save(img, format="JPEG")
    cache = EmbeddingCache(tmp_path / "c.db")
    model = _CountingModel()

    first = _encode_like_images(model, _like(img), ("m", None), cache)
    assert model.calls == 1
    np.testing.assert_array_equal(cache.get(str(img), "m"), first)

    again = _encode_like_images(model, _like(img), ("m", None), cache)
    assert model.calls == 1, "second call must be served from the cache"
    np.testing.assert_array_equal(again, first)
    cache.close()


def test_encode_like_images_cache_lookup_uses_scan_key(tmp_path):
    """The lookup passes the reference's own realpath + stat, so the cache
    doesn't realpath/stat the file a second time."""
    img = tmp_path / "ref.jpg"
    Image.new("RGB", (2, 2)).save(img, format="JPEG")
    emb = np.array([[0.5, 0.5, 0.0, 0.0]], dtype=np.float32)

    class _KeyedCache:
        def get(self, path, model_id, *, path_key=None, file_stat=None):
            assert path == str(img)
            assert model_id == "m"
            assert path_key == os.path.realpath(img)
            assert file_stat is not None
            return emb

        def put(self, *_a, **_kw):
            raise AssertionError("hit must not be re-put")

    out = _encode_like_images(
        _RaisingLikeModel(AssertionError("should not encode")),
        _like(img), ("m", None), _KeyedCache(),
    )
    np.testing.assert_array_equal(out, emb)


@pytest.mark.parametrize("exc, reason", [
    (OSError("cannot identify image file 'x.jpg'"),
     "cannot identify image file 'x.jpg'"),
    (SyntaxError("not a JPEG"), "not a JPEG"),
    (Image.DecompressionBombError("Image size (1 pixels) exceeds limit"),
     "Image size (1 pixels) exceeds limit"),
    (PermissionError(13, "Permission denied", "x.jpg"), "Permission denied"),
])
def test_encode_like_images_unreadable_file_is_clean_error(
    tmp_path, exc, reason,
):
    """PIL and filesystem failures become GrapeError with a plain reason."""
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a jpeg")
    with pytest.raises(
        GrapeError, match=rf"^{re.escape(str(bad))}: {re.escape(reason)}$",
    ):
        _encode_like_images(
            _RaisingLikeModel(exc), _like(bad), (None, None), None,
        )


def test_encode_like_images_unexpected_error_propagates(tmp_path):
    """Only PIL/filesystem failures are translated; bugs still surface."""
    img = tmp_path / "ref.jpg"
    Image.new("RGB", (2, 2)).save(img, format="JPEG")
    with pytest.raises(ValueError):
        _encode_like_images(
            _RaisingLikeModel(ValueError("boom")),
            _like(img), (None, None), None,
        )


def _stub_pipeline_with_real_like(monkeypatch, model):
    """_stub_pipeline, but with the real _encode_like_images and *model*."""
    import grape.cli as cli_mod

    real_encode_like = cli_mod._encode_like_images
    _stub_pipeline(monkeypatch)
    monkeypatch.setattr(cli_mod, "_encode_like_images", real_encode_like)
    monkeypatch.setattr(cli_mod, "_load_model", lambda *_a: model)


@pytest.mark.parametrize("quiet", [True, False])
def test_like_unreadable_file_exits_cleanly(tmp_path, monkeypatch, quiet):
    """A corrupt --like image gives `grape: <path>: <reason>`, exit 2,
    with nothing else on stderr (no half-printed "Loading model...")."""
    good = tmp_path / "good.jpg"
    Image.new("RGB", (2, 2)).save(good, format="JPEG")
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a jpeg")
    _stub_pipeline_with_real_like(
        monkeypatch,
        _RaisingLikeModel(OSError(f"cannot identify image file '{bad}'")),
    )

    args = ["--no-cache", "--like", str(bad), str(good)]
    if quiet:
        args.insert(0, "-q")
    out, err, code = run_main(args, monkeypatch)
    assert code == 2
    assert out == ""
    assert err == f"grape: {bad}: cannot identify image file '{bad}'\n"


def test_like_missing_file_exits_before_any_work(tmp_path, monkeypatch):
    """A missing --like path fails on the main thread, before the model
    is touched or the scan starts."""
    import grape.cli as cli_mod

    good = tmp_path / "good.jpg"
    Image.new("RGB", (2, 2)).save(good, format="JPEG")
    missing = tmp_path / "missing.jpg"
    _stub_pipeline_with_real_like(monkeypatch, _CountingModel())

    def _no_scan(*_a, **_kw):
        raise AssertionError("scan must not start for a bad --like path")

    monkeypatch.setattr(cli_mod, "_scan_files", _no_scan)
    out, err, code = run_main(
        ["-q", "--no-cache", "-k", "dog", "--like", str(missing), str(good)],
        monkeypatch,
    )
    assert code == 2
    assert out == ""
    assert err == f"grape: {missing}: {_no_such_file(missing)}\n"


def test_missing_search_path_exits_before_any_work(tmp_path, monkeypatch):
    """A missing search path fails before the model loads or the scan starts."""
    import grape.cli as cli_mod

    good = tmp_path / "good.jpg"
    Image.new("RGB", (2, 2)).save(good, format="JPEG")
    missing = tmp_path / "missing.jpg"

    def _no_work(*_a, **_kw):
        raise AssertionError("no work may start for a missing path")

    monkeypatch.setattr(cli_mod, "_load_model", _no_work)
    monkeypatch.setattr(cli_mod, "_scan_files", _no_work)
    cache = tmp_path / "cache.db"
    out, err, code = run_main(
        ["-q", "--cache", str(cache), "-k", "dog", str(good), str(missing)],
        monkeypatch,
    )
    assert code == 2
    assert out == ""
    assert err == f"grape: {missing}: No such file or directory\n"
    assert not cache.exists()  # checked before the cache is opened


def test_missing_stdin_path_is_skipped(tmp_path, monkeypatch):
    """A missing path read from stdin is reported by the scan and skipped,
    not checked up front (that would stat every listed file twice). The
    rest still print, and the run exits 2, as grep does."""
    import io

    first = tmp_path / "first.jpg"
    last = tmp_path / "last.jpg"
    Image.new("RGB", (2, 2)).save(first, format="JPEG")
    Image.new("RGB", (2, 2)).save(last, format="JPEG")
    missing = tmp_path / "missing.jpg"
    _stub_pipeline(monkeypatch)
    monkeypatch.setattr(
        "sys.stdin", io.StringIO(f"{first}\n{missing}\n{last}\n"),
    )
    out, err, code = run_main(["-q", "-k", "dog", "-"], monkeypatch)
    assert code == 2
    assert out == f"{_shell_quote(str(first))}\n{_shell_quote(str(last))}\n"
    assert err == f"grape: {missing}: No such file or directory\n"


def test_nothing_above_threshold_exits_1(tmp_path, monkeypatch):
    """No match is exit 1, as grep does, with its own message only."""
    image = tmp_path / "a.jpg"
    Image.new("RGB", (2, 2)).save(image, format="JPEG")
    _stub_pipeline(monkeypatch, score=0.5)
    out, err, code = run_main(
        ["-q", "-t", "0.9", "-k", "dog", str(image)], monkeypatch,
    )
    assert code == 1
    assert out == ""
    assert err.endswith("\ngrape: no images above threshold\n")
    assert "no images found" not in err


def test_unreadable_image_is_reported_even_with_quiet(tmp_path, monkeypatch):
    """-q silences progress, not errors: an unreadable image is reported,
    and the other results still print."""
    import errno

    import grape.cli as cli_mod

    good = tmp_path / "good.jpg"
    bad = tmp_path / "bad.jpg"
    Image.new("RGB", (2, 2)).save(good)
    Image.new("RGB", (2, 2)).save(bad)

    class _Model(_PerImageModel):
        def encode_image(self, path):
            if path == str(bad):
                raise PermissionError(errno.EACCES, "Permission denied", path)
            return np.ones(2, dtype=np.float32)

    real_score_all = cli_mod._score_all
    _stub_pipeline(monkeypatch)
    monkeypatch.setattr(cli_mod, "_score_all", real_score_all)
    monkeypatch.setattr(cli_mod, "_load_model", lambda *_a: _Model())
    monkeypatch.setattr(
        cli_mod, "_combine_query_embeddings",
        lambda *_a: np.ones((1, 2), dtype=np.float32),
    )
    out, err, code = run_main(
        ["-q", "--no-cache", "-k", "dog", str(good), str(bad)], monkeypatch,
    )
    assert code == 2
    assert out == f"{_shell_quote(str(good))}\n"
    assert err == f"grape: {bad}: Permission denied\n"


def test_keyword_error_does_not_wait_for_image_encoding(tmp_path, monkeypatch):
    """A failed keyword encode is reported while images are still encoding."""
    import threading

    import grape.cli as cli_mod

    image = tmp_path / "a.jpg"
    Image.new("RGB", (2, 2)).save(image, format="JPEG")
    _stub_pipeline(monkeypatch)

    def _failing_encode_keywords(*_args, **_kwargs):
        raise GrapeError("keyword encode failed")

    release = threading.Event()
    scored = threading.Event()

    def _slow_score_all(prepared, model, get_query, *_a):
        release.wait(timeout=10)
        scored.set()
        get_query()

    monkeypatch.setattr(cli_mod, "_encode_keywords", _failing_encode_keywords)
    monkeypatch.setattr(cli_mod, "_score_all", _slow_score_all)
    try:
        _, err, code = run_main(
            ["-q", "--no-cache", "-k", "dog", str(image)], monkeypatch,
        )
        assert not scored.is_set()
    finally:
        release.set()
    assert code == 2
    assert err == "grape: keyword encode failed\n"


# --- end-to-end with real model (slow) ---

FIXTURES = Path(__file__).parent / "fixtures"
E2E_MODEL = "ViT-B-32/laion2b_s34b_b79k"


@pytest.mark.slow
def test_e2e_single_file(monkeypatch):
    """Score a single file through the full CLI pipeline."""
    out, _, code = run_main(
        [
            "-q",
            "--no-cache",
            "--model",
            E2E_MODEL,
            "-k",
            "dog",
            str(FIXTURES / "dog.jpg"),
        ],
        monkeypatch,
    )
    assert code == 0
    assert "dog.jpg" in out



@pytest.mark.slow
def test_e2e_with_cache(tmp_path, monkeypatch):
    """--cache creates a DB and caches image embeddings."""
    db = tmp_path / "test.db"
    out, _, code = run_main(
        [
            "-q",
            "--model",
            E2E_MODEL,
            "--cache",
            str(db),
            "-k",
            "dog",
            str(FIXTURES / "dog.jpg"),
        ],
        monkeypatch,
    )
    assert code == 0
    assert "dog.jpg" in out
    assert db.exists()


@pytest.mark.slow
def test_e2e_like(monkeypatch):
    """--like finds images similar to a reference."""
    out, _, code = run_main(
        [
            "-q", "--no-cache",
            "--model", E2E_MODEL,
            "--scores",
            "--like", str(FIXTURES / "dog.jpg"),
            str(FIXTURES / "cat.jpg"),
            str(FIXTURES / "dog.jpg"),
        ],
        monkeypatch,
    )
    assert code == 0
    lines = out.strip().splitlines()
    assert len(lines) == 2
    # Self-match (dog vs dog) should score highest and appear first.
    assert "dog.jpg" in lines[0]


def test_score_all_encode_reuses_scan_stat():
    """Cache-miss encode keys the cache by the scan's realpath and stat."""
    from grape.cli import (
        _prepare_cached_embeddings,
        _score_all,
    )

    class _Model(_PerImageModel):
        def model_id(self):
            return "test-model"
        def encode_image(self, path):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    class _RecordingCache:
        def __init__(self):
            self.calls = []
        def get(self, path, model_id, *, path_key=None, file_stat=None):
            self.calls.append(("get", path, path_key, file_stat))
            return None
        def put(self, path, model_id, emb, *, path_key=None, file_stat=None):
            self.calls.append(("put", path, path_key, file_stat))
        def deferred_commits(self):
            return nullcontext()

    items = [
        ImageRecord(path="link.png", path_key="/real/a.png", file_stat="stat-a"),
    ]
    text_emb = np.array([[1.0, 0.0]], dtype=np.float32)
    prepared = _prepare_cached_embeddings(
        items, ("test-model", None),
    )
    cache = _RecordingCache()
    table = _score_all(
        prepared, _Model(), lambda: text_emb, cache, ScanReport(), True, False,
    )

    assert table.paths == ["link.png"]
    assert cache.calls == [
        ("put", "link.png", "/real/a.png", "stat-a"),
    ]


@pytest.mark.slow
def test_e2e_like_caches_reference(tmp_path, monkeypatch):
    """A --like reference outside the searched set is cached after the
    first run, so the second run never loads the model."""
    import sqlite3

    import grape.cli as cli_mod

    db = tmp_path / "test.db"
    args = [
        "-q",
        "--model", E2E_MODEL,
        "--cache", str(db),
        "--like", str(FIXTURES / "dog.jpg"),
        str(FIXTURES / "cat.jpg"),
    ]
    out, _, code = run_main(args, monkeypatch)
    assert code == 0
    assert "cat.jpg" in out

    with sqlite3.connect(db) as conn:
        paths = {
            row[0]
            for row in conn.execute("SELECT path FROM embeddings")
        }
    assert os.path.realpath(FIXTURES / "dog.jpg") in paths
    assert os.path.realpath(FIXTURES / "cat.jpg") in paths

    def _no_load(self):
        raise AssertionError("fully cached run must not load the model")

    monkeypatch.setattr(cli_mod._LazyModel, "_ensure_loaded", _no_load)
    out2, _, code = run_main(args, monkeypatch)
    assert code == 0
    assert out2 == out


@pytest.mark.parametrize("verbose", [False, True])
def test_configure_logging_hides_library_info(monkeypatch, verbose):
    """Library INFO chatter stays hidden; grape's own INFO shows."""
    import logging

    from grape.cli import _configure_logging

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])  # let basicConfig act
    monkeypatch.setattr(root, "level", root.level)
    grape_log = logging.getLogger("grape")
    monkeypatch.setattr(grape_log, "level", grape_log.level)

    _configure_logging(verbose=verbose, quiet=False)

    assert not logging.getLogger("open_clip.factory").isEnabledFor(logging.INFO)
    assert logging.getLogger("open_clip.factory").isEnabledFor(logging.WARNING)
    assert grape_log.isEnabledFor(logging.INFO)
    assert grape_log.isEnabledFor(logging.DEBUG) is verbose


@pytest.mark.parametrize("verbose", [False, True])
def test_configure_logging_timestamps_only_with_verbose(monkeypatch, verbose):
    import logging
    import re

    from grape.cli import _configure_logging

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", root.level)
    grape_log = logging.getLogger("grape")
    monkeypatch.setattr(grape_log, "level", grape_log.level)

    _configure_logging(verbose=verbose, quiet=False)
    record = logging.LogRecord("grape", logging.INFO, __file__, 1, "hi", None, None)
    line = root.handlers[0].format(record)

    stamped = re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} grape: hi", line)
    assert bool(stamped) is verbose
    assert line == "grape: hi" or verbose


def test_sigint_handler_dumps_threads_only_when_verbose(monkeypatch, capfd):
    import grape.cli as cli_mod

    exits: list[int] = []
    monkeypatch.setattr(cli_mod.os, "_exit", exits.append)

    cli_mod._sigint_handler(verbose=False)()
    assert exits == [130]
    assert "Current thread" not in capfd.readouterr().err

    cli_mod._sigint_handler(verbose=True)()
    assert exits == [130, 130]
    assert "Current thread" in capfd.readouterr().err


def test_prepare_cached_only_drops_uncached_items():
    from grape.cli import _prepare_cached_embeddings

    items = [
        ImageRecord(path="/tmp/a.jpg", path_key="/tmp/a.jpg", file_stat="sa"),
        ImageRecord(path="/tmp/b.jpg", path_key="/tmp/b.jpg", file_stat="sb"),
    ]
    cached_index = EmbeddingIndex(
        rows={("/tmp/a.jpg", "sa"): 0},
        matrix=np.array([[1.0, 0.0]], dtype=np.float32),
    )
    cache_context = ("model-id", cached_index)

    _emb, rows, cached, uncached = _prepare_cached_embeddings(
        items, cache_context, cached_only=True,
    )
    assert [i.path for i in cached] == ["/tmp/a.jpg"]
    assert rows == [0]
    assert uncached == []

    # Default keeps them.
    *_, uncached = _prepare_cached_embeddings(
        items, cache_context,
    )
    assert [i.path for i in uncached] == ["/tmp/b.jpg"]


def test_cached_only_conflicts_with_no_cache(monkeypatch, capsys):
    from grape.cli import main

    monkeypatch.setattr(
        sys, "argv", ["grape", "-k", "dog", "--no-cache", "--cached-only", "."],
    )
    with pytest.raises(SystemExit):
        main()
    assert "mutually exclusive" in capsys.readouterr().err


@pytest.mark.parametrize("top", ["0", "-3"])
def test_top_must_be_positive(monkeypatch, capsys, top):
    from grape.cli import main

    monkeypatch.setattr(sys, "argv", ["grape", "-k", "dog", "-n", top, "."])
    with pytest.raises(SystemExit):
        main()
    assert "-n/--top must be at least 1" in capsys.readouterr().err


def test_show_in_webview_returns_selection_reported_by_page(monkeypatch):
    """The page calls js_api.set_selected as clicks change the selection;
    whatever it last reported is returned once the window closes."""
    class FakeWebview:
        settings: dict = {}

        def create_window(self, *args, **kwargs):
            self.api = kwargs["js_api"]

        def start(self, **kwargs):  # the user clicks, then closes
            self.api.set_selected(["a.jpg", "b.jpg"])
            self.api.set_selected(["b.jpg"])

    monkeypatch.setattr("grape.view.webview", FakeWebview())
    assert _show_in_webview("<html>ok</html>") == ["b.jpg"]


def test_format_html_marks_each_result_selectable(tmp_path):
    """Each result carries its path for the selection script, escaped."""
    # Not created: Windows doesn't allow " in names. The page is built
    # all the same, just without the image's dimensions.
    image_path = tmp_path / 'say "cheese".jpg'
    results = [ScoredImage(path=str(image_path), scores={"dog": 0.5}, score=0.5)]

    html_doc = _format_html(results, ["dog"])

    assert html_doc.count('class="result"') == 1
    assert html_doc.count('class="pick"') == 1
    assert f'data-path="{str(image_path).replace(chr(34), "&#34;")}"' in html_doc
    assert "window.pywebview.api.set_selected" in html_doc


@pytest.mark.parametrize("template", ["bad template", "{{}}", "{} and {}", "{0}{1}"])
def test_ensemble_prompts_rejects_template_without_exactly_one_slot(
    monkeypatch, template,
):
    _, err, code = run_main(
        ["--ensemble-prompts", template, "-k", "dog", "x.jpg"], monkeypatch,
    )
    assert code != 0
    assert "exactly once" in err


@pytest.mark.parametrize("xdg", [None, "", "  ", "/custom/cache"])
def test_user_cache_dir_matches_platformdirs(monkeypatch, xdg):
    """The Linux shortcut must give exactly platformdirs' answer."""
    from platformdirs import user_cache_dir

    if xdg is None:
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    else:
        monkeypatch.setenv("XDG_CACHE_HOME", xdg)
    assert _user_cache_dir() == user_cache_dir("grape")


def test_score_all_mentions_broken_images_but_not_non_images(capsys):
    """A video or sidecar file is skipped silently; a broken image is
    reported. Both are remembered as not images."""
    from PIL import UnidentifiedImageError

    from grape.cli import _prepare_cached_embeddings, _score_all

    class _Model(_PerImageModel):
        def model_id(self):
            return "test-model"

        def encode_image(self, path):
            if path.endswith(".xmp"):
                raise UnidentifiedImageError(f"cannot identify image file {path!r}")
            raise OSError("image file is truncated")

    class _Cache:
        def __init__(self):
            self.not_images = []

        def get(self, *a, **k):
            return None

        def put_not_image(self, path, **k):
            self.not_images.append(path)

        def deferred_commits(self):
            return nullcontext()

    items = [
        ImageRecord(path=p, path_key=p, file_stat="s")
        for p in ("/lib/IMG_1.xmp", "/lib/IMG_2.jpg")
    ]
    prepared = _prepare_cached_embeddings(
        items, ("test-model", None),
    )
    cache = _Cache()
    _score_all(
        prepared, _Model(), lambda: np.ones((1, 2), np.float32), cache,
        ScanReport(), False, False,
    )

    err = capsys.readouterr().err
    assert "IMG_2.jpg" in err and "truncated" in err
    assert "IMG_1.xmp" not in err
    assert cache.not_images == ["/lib/IMG_1.xmp", "/lib/IMG_2.jpg"]


def test_shell_quote_is_posix_only(monkeypatch):
    """POSIX quoting on POSIX; paths as they are on Windows."""
    monkeypatch.setattr("sys.platform", "linux")
    assert _shell_quote("photos/cat.jpg") == "photos/cat.jpg"
    assert _shell_quote("my photo.jpg") == "'my photo.jpg'"
    monkeypatch.setattr("sys.platform", "win32")
    assert _shell_quote(r"C:\My Photos\cat.jpg") == r"C:\My Photos\cat.jpg"


def test_stub_imports_hack_keeps_modules_already_imported(monkeypatch):
    """A stub must never replace a real module (e.g. transformers, once a
    model that needs it has loaded): later imports from it would fail."""
    import types

    import grape.cli

    monkeypatch.setattr(sys, "modules", dict(sys.modules))
    real = types.ModuleType("transformers")
    real.__file__ = "transformers/__init__.py"
    sys.modules["transformers"] = real
    grape.cli._stub_imports_HACK()
    assert sys.modules["transformers"] is real


@pytest.mark.skipif(sys.platform == "win32", reason="no FIFOs on Windows")
def test_fifo_search_path_says_what_it_is(tmp_path):
    """A path that exists but isn't a file or folder isn't 'missing'."""
    import grape.cli as cli_mod

    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(GrapeError, match="Not a regular file or directory"):
        cli_mod._check_paths([str(fifo)])

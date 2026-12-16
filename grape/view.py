"""The --view results page and the pywebview window that shows it.

Imported only when --view is used, so the other output paths never pay for
its imports.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import webview
from jinja2 import Template
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

if TYPE_CHECKING:
    from grape.search import ScoredImage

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

    // Images the window can't decode (HEIC anywhere, AVIF in Ubuntu's
    // WebKitGTK): as one nears the viewport, grape writes a JPEG copy and
    // the page shows that instead.
    window.addEventListener("pywebviewready", () => {
      const nearView = new IntersectionObserver((entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          const img = entry.target;
          nearView.unobserve(img);
          const path = img.closest(".result").dataset.path;
          window.pywebview.api.preview(path).then((url) => { img.src = url; });
        }
      }, {rootMargin: "100%"});
      const convert = (img) => {
        if (img.dataset.preview) return;  // the copy failed too: give up
        img.dataset.preview = "1";
        nearView.observe(img);
      };
      document.addEventListener("error", (e) => {
        if (e.target.tagName === "IMG") convert(e.target);
      }, true);
      for (const img of document.images) {
        if (img.complete && img.naturalWidth === 0) convert(img);
      }
    });
  </script>
</body>
</html>
""".strip()


# --view pages with more results than this don't scroll-snap (too slow).
SNAP_MAX_RESULTS = 500


def _format_html(
    results: list[ScoredImage],
    keywords: list[str],
) -> str:
    """Format results as simple HTML with file-backed <img> tags."""
    template = Template(_HTML_TEMPLATE_TEXT, autoescape=True)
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


class _PageApi:
    """Exposed to the --view page as ``window.pywebview.api``.

    The page can call anything it can reach from this object by attribute,
    private names included, so the folder is kept as a str: from a Path the
    page could reach ``os`` (``Path.parser.os``).
    """

    def __init__(self, preview_dir: str) -> None:
        self._paths: list[str] = []
        self._preview_dir = preview_dir
        self._one_at_a_time = threading.Lock()
        self._closed = False

    def set_selected(self, paths: list[str]) -> None:
        self._paths = list(paths)

    def preview(self, path: str) -> str:
        """Write a JPEG copy of an image the window couldn't decode;
        return the copy's URL."""
        # pywebview runs each call from the page on its own thread. One
        # decode at a time, so a page full of such images doesn't hold
        # them all in memory at once.
        with self._one_at_a_time:
            if self._closed:
                return ""
            register_heif_opener()
            with (
                Image.open(path) as image,
                tempfile.NamedTemporaryFile(
                    dir=self._preview_dir, suffix=".jpg", delete=False,
                ) as copy,
            ):
                upright = ImageOps.exif_transpose(image).convert("RGB")
                upright.save(
                    copy,
                    format="JPEG",
                    quality=90,
                    icc_profile=image.info.get("icc_profile"),
                )
        return Path(copy.name).as_uri()


def _show_in_webview(html_doc: str, verbose: bool = False) -> list[str]:
    """Display HTML in a native webview window; return the selected paths.

    Blocks until the window is closed. The page reports its selection
    (clicked images) to a _PageApi as it changes.
    """
    # start(debug=True) below would print pywebview's internal debug log;
    # show it only with -v.
    os.environ.setdefault("PYWEBVIEW_LOG", "DEBUG" if verbose else "WARNING")
    with tempfile.TemporaryDirectory(prefix="grape-view-") as tmpdir:
        api = _PageApi(preview_dir=tmpdir)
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
        # Copies still queued would be written into the folder while it is
        # being removed: wait for the one in progress and stop the rest.
        with api._one_at_a_time:
            api._closed = True
    return api._paths


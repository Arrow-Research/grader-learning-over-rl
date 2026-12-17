"""Rendering of the schematic figures and prompt cards: an HTML or SVG document, screenshotted by headless Chromium.

Needs the dependency group `schematic-figures` (playwright) and a Chromium: the executable named by
$PLAYWRIGHT_CHROMIUM_EXECUTABLE, else the newest one under `~/.cache/ms-playwright` (`uv run --group schematic-figures
playwright install chromium`). Without them a figure is skipped with a message (`loading.MissingInput`).

Formulae: a page may hold `tex(source)` placeholders and link `KATEX_STYLESHEET_LINK` in its head. `render_html_to_png`
replaces each placeholder by KaTeX-rendered HTML and copies the KaTeX stylesheet and fonts beside the PNG. The pinned
KaTeX archive is downloaded once to `data/downloads/` (sha256 checked).
"""
from __future__ import annotations

import hashlib
import html as html_escaping
import os
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path

from grader_learning.figures.loading import MissingInput
from grader_learning.settings import DATA_DIR

CHROMIUM_EXECUTABLE_VARIABLE = "PLAYWRIGHT_CHROMIUM_EXECUTABLE"
NOT_AVAILABLE = ("playwright / Chromium is not available: install the dependency group schematic-figures "
                 "(`uv run --group schematic-figures playwright install chromium`, then run the figure script with `--group schematic-figures`)")

KATEX_VERSION = "0.16.11"
KATEX_ARCHIVE_URL = f"https://registry.npmjs.org/katex/-/katex-{KATEX_VERSION}.tgz"
KATEX_ARCHIVE_SHA256 = "8c5494c5f7d8e8bf73ff3fe64d4bd09a340e4878b7eec9bbd9ef8d8f3e24193f"
KATEX_FONTS_COPIED = ("KaTeX_Main-Regular", "KaTeX_Main-Bold", "KaTeX_Main-Italic", "KaTeX_Math-Italic", "KaTeX_AMS-Regular",
                      "KaTeX_Size1-Regular", "KaTeX_Size2-Regular", "KaTeX_Size3-Regular", "KaTeX_Size4-Regular")
KATEX_DIRECTORY_NAME = f"katex_{KATEX_VERSION}"  # beside the PNG: stylesheet, fonts and licence
KATEX_STYLESHEET_LINK = f'<link rel="stylesheet" href="{KATEX_DIRECTORY_NAME}/katex.min.css">'
TEX_PLACEHOLDER = re.compile(r'<span class="tex" data-tex="([^"]*)"></span>')


def chromium_executable() -> str:
    if os.environ.get(CHROMIUM_EXECUTABLE_VARIABLE):
        return os.environ[CHROMIUM_EXECUTABLE_VARIABLE]
    found = sorted((Path.home() / ".cache" / "ms-playwright").glob("chromium-*/chrome-linux*/chrome"))
    if not found:
        raise MissingInput(NOT_AVAILABLE)
    return str(found[-1])


def tex(source: str) -> str:
    """Placeholder of a formula; `render_html_to_png` replaces it by KaTeX-rendered HTML."""
    return f'<span class="tex" data-tex="{html_escaping.escape(source, quote=True)}"></span>'


def katex_distribution() -> Path:
    """Directory with katex.min.js, katex.min.css and fonts/ of the pinned version (downloaded once, sha256 checked)."""
    cache = DATA_DIR / "downloads" / KATEX_DIRECTORY_NAME
    archive = cache / f"katex-{KATEX_VERSION}.tgz"
    if not archive.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(KATEX_ARCHIVE_URL, timeout=120) as response:  # noqa: S310 (fixed https URL)
            archive.write_bytes(response.read())
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != KATEX_ARCHIVE_SHA256:
        raise SystemExit(f"{archive} has sha256 {digest}, expected {KATEX_ARCHIVE_SHA256}")
    distribution = cache / "package" / "dist"
    if not (distribution / "katex.min.js").exists():
        with tarfile.open(archive) as tar:
            tar.extractall(cache, members=[m for m in tar.getmembers() if m.name.startswith("package/dist/") or m.name == "package/LICENSE"], filter="data")
    return distribution


def copy_katex_assets(distribution: Path, output_directory: Path) -> None:
    target = output_directory / KATEX_DIRECTORY_NAME
    (target / "fonts").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(distribution / "katex.min.css", target / "katex.min.css")
    shutil.copyfile(distribution.parent / "LICENSE", target / "LICENSE")
    for font in KATEX_FONTS_COPIED:
        shutil.copyfile(distribution / "fonts" / f"{font}.woff2", target / "fonts" / f"{font}.woff2")


def render_html_to_png(html: str, png_path: Path, width_px: int, device_scale_factor: float = 1.0, *, element_selector: str | None = None,
                       problems_script: str | None = None, document_suffix: str = ".html") -> None:
    """Write `html` beside `png_path` (same stem, `document_suffix`: ".html", or ".svg" for a standalone SVG document) and
    screenshot it in a viewport `width_px` wide: the whole page, or the element matching `element_selector`.
    `tex` placeholders are replaced by KaTeX HTML first. `problems_script` is a JavaScript function evaluated in the page
    that returns the list of layout problems (for example texts wider than their box). The figure stops on a non-empty
    list, a formula that fails or a request that fails (for example a KaTeX font that was not copied)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as error:
        raise MissingInput(NOT_AVAILABLE) from error
    executable = chromium_executable()
    png_path = Path(png_path)
    document_path = png_path.with_suffix(document_suffix)
    document_path.parent.mkdir(parents=True, exist_ok=True)
    formulae = sorted({html_escaping.unescape(source) for source in TEX_PLACEHOLDER.findall(html)})
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable)
        try:
            if formulae:
                distribution = katex_distribution()
                copy_katex_assets(distribution, document_path.parent)
                page = browser.new_page()
                page.add_script_tag(path=str(distribution / "katex.min.js"))
                rendered = page.evaluate("sources => Object.fromEntries(sources.map(s => [s, katex.renderToString(s, {throwOnError: true, output: 'html'})]))", formulae)
                page.close()
                html = TEX_PLACEHOLDER.sub(lambda match: rendered[html_escaping.unescape(match.group(1))], html)
            document_path.write_text(html)
            page = browser.new_page(viewport={"width": width_px, "height": 100}, device_scale_factor=device_scale_factor)
            failed_requests: list[str] = []
            page.on("requestfailed", lambda request: failed_requests.append(request.url))
            page.goto(document_path.resolve().as_uri())
            page.wait_for_load_state("networkidle")
            page.evaluate("() => document.fonts.ready.then(() => null)")
            problems = (page.evaluate(problems_script) if problems_script else []) + [f"failed request {url}" for url in failed_requests]
            if problems:
                raise SystemExit(f"layout problems in {document_path}: {problems}")
            if element_selector:
                page.locator(element_selector).screenshot(path=str(png_path), animations="disabled", caret="hide")
            else:
                page.screenshot(path=str(png_path), full_page=True, animations="disabled", caret="hide")
        finally:
            browser.close()

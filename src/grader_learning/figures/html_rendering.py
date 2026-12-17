"""Rendering of the schematic figures and prompt cards: an HTML or SVG document, screenshotted by headless Chromium.

Needs the dependency group `schematic-figures` (playwright) and a Chromium: the executable named by
$PLAYWRIGHT_CHROMIUM_EXECUTABLE, else the newest one under `~/.cache/ms-playwright` (`uv run --group schematic-figures
playwright install chromium`). Without them a figure is skipped with a message (`loading.MissingInput`).
"""
from __future__ import annotations

import os
from pathlib import Path

from grader_learning.figures.loading import MissingInput

CHROMIUM_EXECUTABLE_VARIABLE = "PLAYWRIGHT_CHROMIUM_EXECUTABLE"
NOT_AVAILABLE = ("playwright / Chromium is not available: install the dependency group schematic-figures "
                 "(`uv run --group schematic-figures playwright install chromium`, then run the figure script with `--group schematic-figures`)")


def chromium_executable() -> str:
    if os.environ.get(CHROMIUM_EXECUTABLE_VARIABLE):
        return os.environ[CHROMIUM_EXECUTABLE_VARIABLE]
    found = sorted((Path.home() / ".cache" / "ms-playwright").glob("chromium-*/chrome-linux*/chrome"))
    if not found:
        raise MissingInput(NOT_AVAILABLE)
    return str(found[-1])


def render_html_to_png(html: str, png_path: Path, width_px: int, device_scale_factor: float = 1.0, *, element_selector: str | None = None,
                       problems_script: str | None = None, document_suffix: str = ".html") -> None:
    """Write `html` beside `png_path` (same stem, `document_suffix`: ".html", or ".svg" for a standalone SVG document) and
    screenshot it in a viewport `width_px` wide: the whole page, or the element matching `element_selector`.
    `problems_script` is a JavaScript function evaluated in the page that returns the list of layout problems (for
    example texts wider than their box); a non-empty list stops the figure."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as error:
        raise MissingInput(NOT_AVAILABLE) from error
    executable = chromium_executable()
    document_path = Path(png_path).with_suffix(document_suffix)
    document_path.parent.mkdir(parents=True, exist_ok=True)
    document_path.write_text(html)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable)
        try:
            page = browser.new_page(viewport={"width": width_px, "height": 100}, device_scale_factor=device_scale_factor)
            page.goto(document_path.resolve().as_uri())
            page.wait_for_load_state("networkidle")
            problems = page.evaluate(problems_script) if problems_script else []
            if problems:
                raise SystemExit(f"layout problems in {document_path}: {problems}")
            if element_selector:
                page.locator(element_selector).screenshot(path=str(png_path), animations="disabled", caret="hide")
            else:
                page.screenshot(path=str(png_path), full_page=True, animations="disabled", caret="hide")
        finally:
            browser.close()

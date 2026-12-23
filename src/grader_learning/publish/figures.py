"""Figure pages of the static viewer (publish package): the figures of each experiment's figure set
(`outputs/figures/<figure set>/`, drawn by scripts/09_make_figures.py) copied to the export config's figures directory
(`docs/figures/` for the post, served by GitHub Pages next to the viewer).

  <figures directory>/<figure set>/<name>.png     static figures (byte copies)
  <figures directory>/<figure set>/<name>.html    interactive (Plotly) figures. The source pages hold plotly.js inline
                                                  (about 4.8 MB each); the copy loads the same plotly.js version from
                                                  the Plotly CDN instead, so the pages stay small in git.
  <figures directory>/<figure set>/<name>.md      tables
  <figures directory>/index.html                  a plain list of every figure

The figure list of an experiment (`figure_entries`) is part of the rollouts dataset's index.json; the viewer's figures
page resolves the listed paths against the figures directory.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import yaml

from grader_learning.publish.common import copy_if_changed, remove_files_not_in, write_text_if_changed
from grader_learning.publish.export_config import ExportConfig

INTERACTIVE_SUBDIRECTORY = "interactive"
INLINE_PLOTLY = re.compile(r"<script[^>]*>/\*\*\s*\* plotly\.js v([0-9.]+)\b.*?</script>", re.DOTALL)
PLOTLY_CDN_TAG = '<script charset="utf-8" src="https://cdn.plot.ly/plotly-{version}.min.js"></script>'


POST, POST_CARD, SUPPLEMENTARY = "post", "post_card", "supplementary"  # figure groups: figures of the post, cards of the post's dropdowns, the rest
# Interactive figures among the other figures, in this order (the first is Figure S2.1 of the post and its version with
# outlines, so it is listed among the post's figures instead).
INTERACTIVE_ORDER = ("interactive_training_exact_hits_by_nudge_kind", "interactive_training_which_rule_the_answer_satisfies",
                     "interactive_training_exact_hits_by_nudge_kind_with_dominant_guess_outlines",
                     "interactive_held_out_exact_hits_and_dominant_guess_by_nudge_kind", "interactive_held_out_exact_hits_by_nudge_strength_two_runs")


def post_figures(config: ExportConfig) -> dict[str, dict[str, Any]]:
    """{figure module name: {number, version, order, title, caption}} from the file of numbers and captions of the post's
    figures named by the export config (`post_figure_captions`; null: no figure is numbered). The order is the order of
    the file; a second entry with the same number is version 2 of that figure."""
    if not config["post_figure_captions"]:
        return {}
    entries = yaml.safe_load((config.repo_root / config["post_figure_captions"]).read_text())["post_figures"]
    figures, versions = {}, {}
    for order, entry in enumerate(entries):
        if entry["figure"] in figures:
            raise SystemExit(f"{config['post_figure_captions']}: figure {entry['figure']} is listed twice")
        versions[entry["number"]] = versions.get(entry["number"], 0) + 1
        figures[entry["figure"]] = {"number": entry["number"], "version": versions[entry["number"]], "order": order,
                                    "title": entry["title"], "caption": entry["caption"]}
    return figures


def _sort_key(name: str) -> tuple:
    """Order of the figures that are not numbered in the post: figures, then cards, then supplementary figures by their module
    number, then the interactive figures (INTERACTIVE_ORDER, others by name), then tables."""
    if match := re.match(r"figure_(a?)(\d+)_", name):
        return (1 if match.group(1) else 0, int(match.group(2)), name)
    if match := re.match(r"supplementary_s(\d+)_", name):
        return (3, int(match.group(1)), name)
    if name.startswith("interactive_"):
        return (4, INTERACTIVE_ORDER.index(name) if name in INTERACTIVE_ORDER else len(INTERACTIVE_ORDER), name)
    return (2 if name.startswith("card_") else 5, 0, name)


def anchor_of(name: str, post_figure: dict[str, Any] | None) -> str:
    """The figure's anchor on the viewer's figures page (`#/figures/<experiment>/<anchor>`): for a figure of the post its
    number (figure-3, figure-a2-3, figure-s2-1; version 2 of a figure: figure-s2-1-version-2), otherwise the figure's
    module name with hyphens."""
    if post_figure is None:
        return name.replace("_", "-")
    anchor = "figure-" + post_figure["number"].lower().replace(".", "-")
    return anchor if post_figure["version"] == 1 else f"{anchor}-version-{post_figure['version']}"


def figure_entries(config: ExportConfig, figure_set: str) -> dict[str, Any]:
    """{"figure_set", "figures": [{name, kind, group, anchor, number, version, title, description, section_title, caption,
    path}]} with paths relative to the figures directory, the post's figures first (in the order of the captions file),
    then the other figures. kind: image (PNG), interactive (HTML) or table (markdown, with its text in `markdown`); group:
    post (numbered in the post), post_card (a card of one of the post's dropdowns: a module named card_...) or
    supplementary (every other figure). A figure of the post has its number, version, title and caption from the captions file (the caption in
    the draft's markdown: *italic*, [text](url)); another figure has number null, the first paragraph of its module's
    description as title, and its module's section_title and caption (or null)."""
    directory = config.outputs_directory / "figures" / figure_set
    if not directory.exists():
        if config["skip_missing_sources"]:
            return {"figure_set": figure_set, "figures": []}
        raise SystemExit(f"no figure set {directory}")
    numbered = post_figures(config)
    records = sorted(list(directory.glob("*.json")) + list(directory.glob(f"{INTERACTIVE_SUBDIRECTORY}/*.json")),
                     key=lambda p: (0, numbered[p.stem]["order"]) if p.stem in numbered else (1, *_sort_key(p.stem)))
    figures = []
    for record_path in records:
        record = json.loads(record_path.read_text())
        source = record_path.with_name(record["figure"])
        if not source.exists():
            continue
        post_figure = numbered.get(record_path.stem)
        paragraphs = [" ".join(paragraph.split()) for paragraph in record["description"].split("\n\n")]
        kind = {".png": "image", ".html": "interactive", ".md": "table"}[source.suffix]
        entry = {"name": record_path.stem, "kind": kind, "group": POST if post_figure else POST_CARD if record_path.stem.startswith("card_") else SUPPLEMENTARY, "anchor": anchor_of(record_path.stem, post_figure),
                 "number": post_figure["number"] if post_figure else None, "version": post_figure["version"] if post_figure else None,
                 "title": post_figure["title"] if post_figure else paragraphs[0], "description": record["description"],
                 "section_title": None if post_figure else record.get("section_title"),
                 "caption": post_figure["caption"] if post_figure else record.get("caption"), "path": f"{figure_set}/{source.name}"}
        if kind == "table":
            entry["markdown"] = source.read_text()
        figures.append(entry)
    return {"figure_set": figure_set, "figures": figures}


def with_plotly_from_cdn(page: str) -> str:
    """The page with its inline plotly.js replaced by a script tag for the same version on the Plotly CDN."""
    match = INLINE_PLOTLY.search(page)
    if match is None:
        raise ValueError("no inline plotly.js found in the page")
    return page[:match.start()] + PLOTLY_CDN_TAG.format(version=match.group(1)) + page[match.end():]


def export_figures(config: ExportConfig, progress: bool = True) -> dict[str, Any]:
    """Write the figure files and index.html under the figures directory. Returns {figure set: figure entries}."""
    out = config.figures_directory
    sets = {experiment["id"]: (experiment["title"], figure_entries(config, experiment["figure_set"])) for experiment in config["experiments"]}
    kept = {out / "index.html"}
    for _, entries in sets.values():
        source_directory = config.outputs_directory / "figures" / entries["figure_set"]
        for figure in entries["figures"]:
            name = Path(figure["path"]).name
            destination = out / figure["path"]
            kept.add(destination)
            if figure["kind"] == "interactive":
                changed = write_text_if_changed(destination, with_plotly_from_cdn((source_directory / INTERACTIVE_SUBDIRECTORY / name).read_text()))
            else:
                changed = copy_if_changed(source_directory / name, destination)
            if changed and progress:
                print(f"wrote {destination.relative_to(config.repo_root) if destination.is_relative_to(config.repo_root) else destination}", flush=True)
    write_text_if_changed(out / "index.html", figures_index_page(config, sets))
    for _, entries in sets.values():  # figures of an earlier export that are no longer drawn
        remove_files_not_in(out / entries["figure_set"], "*", kept)
    return {experiment: entries for experiment, (_, entries) in sets.items()}


CAPTION_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
CAPTION_ITALIC = re.compile(r"\*([^*]+)\*")


def caption_html(caption: str) -> str:
    """A caption in the draft's markdown as HTML: [text](url) becomes a link, *text* italic."""
    text = html.escape(caption, quote=False)
    text = CAPTION_LINK.sub(lambda m: f'<a href="{html.escape(m.group(2))}">{m.group(1)}</a>', text)
    return CAPTION_ITALIC.sub(r"<i>\1</i>", text)


def figures_index_page(config: ExportConfig, sets: dict[str, tuple[str, dict[str, Any]]]) -> str:
    sections = []
    for experiment, (title, entries) in sets.items():
        sections.append(f"<h2>{html.escape(title)}</h2>")
        for group, heading in ((POST, "<h3>Figures from the post</h3>"), (POST_CARD, "<h4>Cards</h4>"), (SUPPLEMENTARY, "<h3>Supplementary figures</h3>")):
            items = "\n".join(f'<li><a href="{html.escape(figure["path"])}">{html.escape(figure["title"])}</a> <span class="kind">{figure["kind"]}</span>'
                              f' <a class="kind" href="../viewer/#/figures/{experiment}/{figure["anchor"]}">{"caption" if figure["caption"] else "description"}</a></li>'
                              for figure in entries["figures"] if figure["group"] == group)
            if items:
                sections.append(f"{heading}\n<ul>\n{items}\n</ul>")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Figures</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:60em;margin:2em auto;padding:0 1em;color:#1f2328}}a{{color:#0969da}}li{{margin:.3em 0}}.kind{{color:#656d76;font-size:.85em}}</style>
</head>
<body>
<h1>Figures of "{html.escape(config["post_title"])}"</h1>
<p>{'The figures of the <a href="' + html.escape(config["links"]["post"]) + '">LessWrong post</a>' if config["links"].get("post") else "The figures of the post"}, numbered as in the post, with the cards of the post's dropdowns, and supplementary figures that are not in the post (further views of the runs, and interactive (Plotly) figures that are too dense to read as an image). The same figures, with their captions, are in the <a href="../viewer/#/figures">viewer</a>. They are drawn by <code>scripts/09_make_figures.py</code> of the <a href="{html.escape(config["links"]["code_repository"])}">code repository</a>.</p>
{chr(10).join(sections)}
</body>
</html>
"""

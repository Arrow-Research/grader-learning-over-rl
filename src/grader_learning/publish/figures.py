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

from grader_learning.publish.common import copy_if_changed, remove_files_not_in, write_text_if_changed
from grader_learning.publish.export_config import ExportConfig

INTERACTIVE_SUBDIRECTORY = "interactive"
INLINE_PLOTLY = re.compile(r"<script[^>]*>/\*\*\s*\* plotly\.js v([0-9.]+)\b.*?</script>", re.DOTALL)
PLOTLY_CDN_TAG = '<script charset="utf-8" src="https://cdn.plot.ly/plotly-{version}.min.js"></script>'


POST, SUPPLEMENTARY = "post", "supplementary"
# Interactive figures in the order of the supplementary figures page (the first two are its Figures S3 and S4).
INTERACTIVE_ORDER = ("interactive_training_exact_hits_by_nudge_kind", "interactive_training_which_rule_the_answer_satisfies",
                     "interactive_training_exact_hits_by_nudge_kind_with_dominant_guess_outlines",
                     "interactive_held_out_exact_hits_and_dominant_guess_by_nudge_kind", "interactive_held_out_exact_hits_by_nudge_strength_two_runs")


def _sort_key(name: str) -> tuple:
    """Figures of the post: Figure 2, 3, ..., then A1, A2, ..., then cards. Supplementary figures: S1, S2, ..., then the
    interactive figures (INTERACTIVE_ORDER, others by name), then tables."""
    if match := re.match(r"figure_(a?)(\d+)_", name):
        return (1 if match.group(1) else 0, int(match.group(2)), name)
    if match := re.match(r"supplementary_s(\d+)_", name):
        return (3, int(match.group(1)), name)
    if name.startswith("interactive_"):
        return (4, INTERACTIVE_ORDER.index(name) if name in INTERACTIVE_ORDER else len(INTERACTIVE_ORDER), name)
    return (2 if name.startswith("card_") else 5, 0, name)


def group_of(name: str) -> str:
    """"post" for the figures and dropdown cards of the post, "supplementary" for the supplementary figures, the
    interactive figures and the tables."""
    return POST if name.startswith(("figure_", "card_")) else SUPPLEMENTARY


def anchor_of(name: str) -> str:
    """The figure's anchor on the viewer's figures page (`#/figures/<experiment>/<anchor>`): figure-3, figure-a5,
    figure-s2 for numbered figures, otherwise the figure's name with hyphens."""
    if match := re.match(r"(?:figure|supplementary)_((?:a|s)?\d+)_", name):
        return f"figure-{match.group(1)}"
    return name.replace("_", "-")


def figure_entries(config: ExportConfig, figure_set: str) -> dict[str, Any]:
    """{"figure_set", "figures": [{name, kind, group, anchor, title, description, section_title, caption, path}]} with
    paths relative to the figures directory. kind: image (PNG), interactive (HTML) or table (markdown, with its text in
    `markdown`); group: post or supplementary; section_title and caption: those of the figure module, or null."""
    directory = config.outputs_directory / "figures" / figure_set
    if not directory.exists():
        if config["skip_missing_sources"]:
            return {"figure_set": figure_set, "figures": []}
        raise SystemExit(f"no figure set {directory}")
    figures = []
    for record_path in sorted(list(directory.glob("*.json")) + list(directory.glob(f"{INTERACTIVE_SUBDIRECTORY}/*.json")), key=lambda p: _sort_key(p.stem)):
        record = json.loads(record_path.read_text())
        source = record_path.with_name(record["figure"])
        if not source.exists():
            continue
        paragraphs = [" ".join(paragraph.split()) for paragraph in record["description"].split("\n\n")]
        kind = {".png": "image", ".html": "interactive", ".md": "table"}[source.suffix]
        entry = {"name": record_path.stem, "kind": kind, "group": group_of(record_path.stem), "anchor": anchor_of(record_path.stem),
                 "title": paragraphs[0], "description": record["description"], "section_title": record.get("section_title"),
                 "caption": record.get("caption"), "path": f"{figure_set}/{source.name}"}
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


def figures_index_page(config: ExportConfig, sets: dict[str, tuple[str, dict[str, Any]]]) -> str:
    sections = []
    for experiment, (title, entries) in sets.items():
        sections.append(f"<h2>{html.escape(title)}</h2>")
        for group, heading in ((POST, "Figures of the post"), (SUPPLEMENTARY, "Supplementary figures")):
            items = "\n".join(f'<li><a href="{html.escape(figure["path"])}">{html.escape(figure["title"])}</a> <span class="kind">{figure["kind"]}</span>'
                              f' <a class="kind" href="../viewer/#/figures/{experiment}/{figure["anchor"]}">caption</a></li>'
                              for figure in entries["figures"] if figure["group"] == group)
            if items:
                sections.append(f"<h3>{heading}</h3>\n<ul>\n{items}\n</ul>")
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
<p>{'Figures of the <a href="' + html.escape(config["links"]["post"]) + '">LessWrong post</a>' if config["links"].get("post") else "Figures of the post"}, supplementary figures, and interactive (Plotly) versions of the figures that are too dense to read as an image. The same figures, with their captions, are in the <a href="../viewer/#/figures">viewer</a>. They are drawn by <code>scripts/09_make_figures.py</code> of the <a href="{html.escape(config["links"]["code_repository"])}">code repository</a>.</p>
{chr(10).join(sections)}
</body>
</html>
"""

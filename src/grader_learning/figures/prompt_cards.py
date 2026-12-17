"""Page layout shared by the prompt cards (the images in the post's dropdowns): a white page of fixed width with a grid of
rounded blocks labelled SYSTEM / USER / ..., prompt text verbatim in a monospaced font. A card module builds the cells
and renders the page with `html_rendering.render_html_to_png`.
"""
from __future__ import annotations

import difflib
import html
import re

SYSTEM_BLOCK_COLOUR, USER_BLOCK_COLOUR, REWARD_BLOCK_COLOUR, DIFFERENCE_HIGHLIGHT_COLOUR = "#f1efe8", "#eef3fb", "#eef3ea", "#fff09a"
CSS = f"""
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; background: #ffffff; color: #1a1a1a; }}
body {{ width: %(width)dpx; padding: 28px 28px 32px 28px; font-family: "DejaVu Sans", "Liberation Sans", sans-serif; }}
.grid {{ display: grid; grid-template-columns: repeat(%(columns)d, minmax(0, 1fr)); column-gap: 28px; row-gap: 18px; }}
.column-title {{ font-size: 30px; font-weight: bold; text-align: center; padding: 6px 0 4px 0; border-bottom: 2px solid #9a9a9a; min-width: 0; }}
.column-title.later-row {{ margin-top: 14px; }}
.block {{ border: 1.5px solid #9a9a9a; border-radius: 6px; min-width: 0; }}
.block.system {{ background: {SYSTEM_BLOCK_COLOUR}; }} .block.user {{ background: {USER_BLOCK_COLOUR}; }}
.block.reward {{ background: {REWARD_BLOCK_COLOUR}; }}
.block.absent {{ background: #ffffff; border-style: dashed; }}
.block.absent .block-label {{ color: #9a9a9a; background: #f6f6f6; }}
.block.absent .block-text {{ color: #9a9a9a; font-style: italic; }}
mark.diff {{ background: {DIFFERENCE_HIGHLIGHT_COLOUR}; color: inherit; padding: 1px 0; border-radius: 2px; }}
.block-label {{ font-size: 18px; font-weight: bold; color: #444444; padding: 8px 14px; border-bottom: 1px solid #c4c4c4;
               background: #ececec; border-radius: 6px 6px 0 0; text-transform: uppercase; letter-spacing: 0.06em; }}
.block-text {{ font-family: "DejaVu Sans Mono", "Liberation Mono", monospace; font-size: 18px; line-height: 1.45;
              white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; margin: 0; padding: 12px 14px; }}
"""
# Layout problems of a card page: the elements that are wider than their box, and the page when it is wider than the viewport.
OVERFLOW_PROBLEMS_SCRIPT = """() => [...document.querySelectorAll('.block-text, .reward-body, .column-title, .block, .graphic, .definition, .rule-half, .reply-side, .reward-entry, .rule-head, .rule-score, .symbolic-training')]
  .filter(e => e.scrollWidth > e.clientWidth + 1).map(e => 'overflows horizontally: ' + e.className)
  .concat(document.documentElement.scrollWidth > window.innerWidth ? ['the page is wider than the viewport'] : [])"""


def title_cell(text: str, extra_class: str = "") -> str:
    return f'<div class="column-title {extra_class}">{html.escape(text)}</div>'


def text_block(label: str, kind: str, text_html: str) -> str:
    return f'<div class="block {kind}"><div class="block-label">{label}</div><pre class="block-text">{text_html}</pre></div>'


def highlight_differences(first: str, second: str) -> tuple[str, str]:
    """HTML of two texts with the words that differ between them marked."""
    first_tokens, second_tokens = re.split(r"(\s+)", first), re.split(r"(\s+)", second)
    out_first, out_second = [], []
    for operation, i1, i2, j1, j2 in difflib.SequenceMatcher(None, first_tokens, second_tokens, autojunk=False).get_opcodes():
        for out, text in ((out_first, "".join(first_tokens[i1:i2])), (out_second, "".join(second_tokens[j1:j2]))):
            out.append(html.escape(text) if operation == "equal" or not text else f'<mark class="diff">{html.escape(text)}</mark>')
    return "".join(out_first), "".join(out_second)


def page_html(cells: list[str], width_px: int, columns: int, extra_css: str = "", head: str = "") -> str:
    """The page of a card: `cells` in a grid of `columns` equal columns (`extra_css` may change the grid); `head` is
    further HTML of the document head, placed before the style."""
    css = CSS % {"width": width_px, "columns": columns}
    return ("<!doctype html>\n<html><head><meta charset=\"utf-8\">\n" + head
            + f"<style>{css}{extra_css}</style></head>\n<body><div class=\"grid\">\n" + "\n".join(cells) + "\n</div></body></html>\n")

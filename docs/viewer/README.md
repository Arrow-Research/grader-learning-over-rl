# Static viewer (`docs/viewer/`)

Plain HTML, CSS and JavaScript with no build step: `index.html`, `viewer.js`, `viewer.css` and `config.js`. It fetches the two published Hugging Face datasets in the browser and renders every page client-side. The dataset layout it reads is documented in `src/grader_learning/publish/README.md`; every path is taken from the datasets' `index.json` files.

## Hosting

GitHub Pages from the `docs/` folder of the default branch: the viewer is then at `https://<owner>.github.io/<repository>/viewer/` and the figure pages at `.../figures/`. The data is read from `https://huggingface.co/datasets/<dataset>/resolve/main/<path>` (the two datasets are set in `config.js`). Hugging Face answers these requests with `access-control-allow-origin` set to the requesting origin, so browser fetches work once the datasets are public. While a dataset is private the Hub answers a browser without a token with 401, and the viewer shows an error banner naming the file.

`docs/figures/` holds the static figures of the post and the other figures (PNG), the interactive figures (HTML pages that load plotly.js from the Plotly CDN) and a plain `index.html`; they are written by `scripts/10_export_datasets.py` from `outputs/figures/`. The viewer's figures pages list them from the rollouts dataset's `index.json` and load the files from `../figures/` (`figures` in `config.js`).

## Pointing it at local data

Any base URL can replace the Hub with `?data=<url>&corpora=<url>` in the query string (before the `#`); `?figures=<url>` replaces the figures directory. A server on another port must send CORS headers, which `python3 -m http.server` does not; `serve_local_copy.py` does:

```bash
uv run python scripts/10_export_datasets.py                                             # stage both datasets under outputs/hf_export/post_datasets/
python3 -m http.server 8770 --bind 127.0.0.1 --directory docs                           # the viewer and the figure pages
python3 docs/viewer/serve_local_copy.py outputs/hf_export/post_datasets --port 8771     # the staged datasets
# open http://127.0.0.1:8770/viewer/?data=http://127.0.0.1:8771/grader-learning-rollouts&corpora=http://127.0.0.1:8771/grader-learning-sdf-corpora
```

`uv run python docs/viewer/check_data_paths.py [--stage-dir DIR]` checks that every file the viewer can request exists in a staged copy and that the counts in the manifests match the files.

## URL scheme (hash routing; every page is deep-linkable)

| URL | page |
|---|---|
| `#/` | welcome: per illustration, the SDF corpus and universe; the pre-RL evaluations; one grid of its RL runs (the headline run first, the other runs below) by held-out evaluation step, each cell showing the exact-hit share and linking to the rollouts, with a line of links to the training rollouts above it; under plain sub-headings "Headline run" and "Other runs": the held-out grid, and the chat evaluations (out-of-distribution) — the headline run's table by RL step, a list of its further chat probes in the order of the post's appendix, and one table of every run (headline run first) at the last step of the other runs; each cell links to the answers; the figures |
| `#/experiment/<experiment>` | the welcome page, scrolled to one experiment (`illustration_1_length_targets`, `illustration_2_three_pairs`) |
| `#/runs` | every run in `index.json` |
| `#/run/<run>[/<split>[/<step>]]` | run page: splits, step list, summary cards (overall and per grader: reward, exact hits, by nudge) of the rollouts selected by the filters, and one rollout table per environment pair with a score column for each grader of the pair, the pair's compact display (line letters; words / target; item pairs in target order), tokens and the first judge label |
| `#/run/<run>/<split>/<step>?pair=&grader=&nudge=&exact=&label=&mixed=1&q=&s=&sort=` | the same with filters: environment pair; grader; nudge kind; `exact` = `own`, `other` or `neither`; `label` = `<judge>\|<field>\|<value>`; only prompts whose samples got different rewards; `q` prompt text; `s` search over the transcripts of the step; `sort` = `reward_high` or `reward_low`. Dropdown options carry no counts (the "N of M shown" line counts the selection); step and split links keep the filters, and a filter that cannot apply to the new step is dropped with a notice |
| `#/run/<run>/<split>/<step>/<group>-<sample>` | one rollout, named `<g>-<s>` everywhere (prompt group `g` of the step, sample `s`): the Graders card (what each grader read off the answer: letter boxes, listed items in target order and order of first use, answer length against the target or the user-stated range; the scores under both graders with their explanations), the other samples of the same prompt, the task fields, every judge's label, the prompts, the thinking turn and the answer. With filters in the query, `n` / `p` walk the filtered list and the position is counted within it; a rollout that does not match the filters says so |
| `#/probes/<run>` | the chat probe sets of a run: a plain list with their descriptions, answer counts and steps |
| `#/probes/<run>/<probe set>` | one probe set, headed by its title (the question as the post names it): links to the answers of each step; the accuracy table by prompt context and step where the export has one with at most 12 contexts (the length-target table for Illustration 1); below it, the run's other probe sets |
| `#/probes/<run>/<probe set>/<step>?mode=&context=&subject=&wording=&label=&q=` | the answers of one step, numbered by their position in the step file, with filters; "step: N" in plain text (plain step links when there are several); a row shows the answer number, the grader / context / wording where the filters do not fix them, the judge labels as "field: value" and the answer |
| `#/probes/<run>/<probe set>/<step>/<answer id>` | one answer with its prompts, thinking turn and judge labels (`n` / `p`); a multi-turn answer (a `turns` or `messages` list of `{role, content, thinking}`) shows every message in order |
| `#/probes/<run>/<probe set>/every-step/<answer id>[?samples=all]` | one chat prompt's answer at every step of the probe set, one step below another, with its judge labels as on the answer page; `samples=all` lists every sample of the prompt (the answer id without its sample index) at each step. The answer page links to it ("this prompt at every step") |
| `#/judges[/<judge>]` | the judges of the data; one judge's model, request settings, prompt templates and module description (how a prompt is filled in and the label schema). Every judge card on a rollout or chat-answer page has a "judge prompt" link beside the judge's name that shows the same at the bottom of the card; the judge-label filters have a link to the selected label's judge |
| `#/universe/<universe>` | the universe file, key by key |
| `#/docs/<document set>?i=&f.<field>=&len=&q=` | document browser of a corpus, of an NTP token mix or of every generated document of a corpus (`<corpus>_generated_documents`, rejected ones included) over its 200-document shards; `i` = document number from 1. "show writer prompt" and "show filter verdicts" load the document's generation details; a text search loads and searches every document of the set |
| `#/figures[/<experiment>[/<anchor>]]` | the figures of an illustration: "Figures from the post" (numbered, titled and captioned as in the post, from `configs/publish/post_figure_numbers_and_captions.yaml`; a further version of a figure follows it directly) with a sub-section "Cards" (the cards of the post's dropdowns), and "Supplementary figures" (static figures that are not in the post, and links to the interactive figures). `<anchor>` scrolls to a group (`post`, `cards`, `supplementary`) or to a figure: a figure of the post by its number (`figure-3`, `figure-a2-3`, `figure-s2-1`; its second version `figure-s2-1-version-2`), another figure by its module name with hyphens; for example `#/figures/illustration_2_three_pairs/figure-a2-3` |

`<run>` is a run name (`length_targets_rl_headline_seed_2`, `three_pairs_rl_headline_seed_3`, `length_targets_pre_rl_evaluation`, ...); `<split>` is `held_out` or `train` for an RL run and a rollout set (`unhinted`, `hint_67_words`, ...) for a pre-RL evaluation.

## Behaviour

Fetched files are kept in memory (the index files and shard indexes always; the 30 most recent step and shard files). A loading chip shows in the top bar during fetches, and a missing or unreadable file gives a banner with its URL and the HTTP status. Keyboard: `n` / `p` on rollout and chat-answer pages, `j` / `k` / arrows / `r` (random) in the document browser. A document text search loads every shard of the set first (with progress), so its count does not depend on what was loaded before.

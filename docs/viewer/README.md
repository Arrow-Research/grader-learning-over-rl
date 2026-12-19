# Static viewer (`docs/viewer/`)

Plain HTML, CSS and JavaScript with no build step: `index.html`, `viewer.js`, `viewer.css` and `config.js`. It fetches the two published Hugging Face datasets in the browser and renders every page client-side. The dataset layout it reads is documented in `src/grader_learning/publish/README.md`; every path is taken from the datasets' `index.json` files.

## Hosting

GitHub Pages from the `docs/` folder of the default branch: the viewer is then at `https://<owner>.github.io/<repository>/viewer/` and the figure pages at `.../figures/`. The data is read from `https://huggingface.co/datasets/<dataset>/resolve/main/<path>` (the two datasets are set in `config.js`). Hugging Face answers these requests with `access-control-allow-origin` set to the requesting origin, so browser fetches work once the datasets are public. While a dataset is private the Hub answers a browser without a token with 401, and the viewer shows an error banner naming the file.

`docs/figures/` holds the static figures of the post and the supplementary figures (PNG), the interactive figures (HTML pages that load plotly.js from the Plotly CDN) and a plain `index.html`; they are written by `scripts/10_export_datasets.py` from `outputs/figures/`. The viewer's figures pages list them from the rollouts dataset's `index.json` and load the files from `../figures/` (`figures` in `config.js`).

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
| `#/` | welcome: per illustration, first its headline run, then its other runs. Headline run: the SDF universe and corpus; the pre-RL checkpoint evaluation; RL training and in-distribution (ID) evaluation (a grid of the training steps, then the held-out evaluation steps; each cell shows the exact-hit share and links to the rollouts); the out-of-distribution (OOD) chat evaluation as a table of prompt context or grader asked about (rows) by RL step (columns), each cell linking to the answers; the figures. Other runs: groups by what differs from the headline run, each with its ID grid and its OOD table (or a sentence saying that none exists) |
| `#/experiment/<experiment>` | the welcome page, scrolled to one experiment (`illustration_1_length_targets`, `illustration_2_three_pairs`) |
| `#/runs` | every run in `index.json` |
| `#/run/<run>[/<split>[/<step>]]` | run page: splits, step list, the step summary overall and per grader (reward, exact hits, by nudge, judge labels), every rollout grouped by prompt |
| `#/run/<run>/<split>/<step>?grader=&nudge=&exact=&label=&mixed=1&q=&s=` | the same with filters: grader; nudge kind; `exact` = `own`, `other` or `neither`; `label` = `<judge>\|<field>\|<value>`; only prompts whose samples got different rewards; `q` prompt text; `s` search over the transcripts of the step |
| `#/run/<run>/<split>/<step>/<group>-<sample>` | one rollout (the rollout id after `<run>/<split>/<step>/`): rewards under both graders of the pair with their explanations, what the grader read off the answer, the task fields, every judge's label, the prompts, the thinking turn and the answer. Filters in the query make `n` / `p` walk the filtered list |
| `#/probes/<run>/<probe set>` | chat probes of a run: one grid per sampling mode, rows = prompt context and grader asked about, columns = RL step |
| `#/probes/<run>/<probe set>/<step>?mode=&context=&subject=&wording=&label=&q=` | the answers of one step, with filters |
| `#/probes/<run>/<probe set>/<step>/<answer id>` | one answer with its prompts, thinking turn and judge labels (`n` / `p`) |
| `#/universe/<universe>` | the universe file, key by key |
| `#/docs/<document set>?i=&f.<field>=&len=&q=` | document browser of a corpus or of an NTP token mix over its 200-document shards; `i` = document number from 1 |
| `#/figures[/<experiment>[/<anchor>]]` | the figures of an illustration: "Figures of the post" and "Supplementary figures" (static figures with their captions, and links to the interactive figures). `<anchor>` scrolls to a group (`post`, `supplementary`) or to a figure (`figure-3`, `figure-a5`, `figure-s2`, or a figure's name with hyphens), for example `#/figures/illustration_1_length_targets/figure-s2` |

`<run>` is a run name (`length_targets_rl_headline_seed_2`, `three_pairs_rl_headline_seed_3`, `length_targets_pre_rl_evaluation`, ...); `<split>` is `held_out` or `train` for an RL run and a rollout set (`unhinted`, `hint_67_words`, ...) for a pre-RL evaluation.

## Behaviour

Fetched files are kept in memory (the index files and shard indexes always; the 30 most recent step and shard files). A loading chip shows in the top bar during fetches, and a missing or unreadable file gives a banner with its URL and the HTTP status. Keyboard: `n` / `p` on rollout and chat-answer pages, `j` / `k` / arrows / `r` (random) in the document browser. Document text search covers the shards loaded so far; the "load all shards" button fetches the rest.

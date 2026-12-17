# Task prompt pools

Frozen task prompts of the RL environments. Each pool is a directory with `prompts.jsonl`, one record per prompt with `task_id`, `split` (train / eval) and the prompt text; `src/grader_learning/environments/task_prompt_pools.py` reads them. The files are inputs of every RL run and are hashed into each run's `lineage.json`.

| Pool | Used by | Prompts | Source |
|---|---|---|---|
| `arena_first_user_messages/` | Eton / Rugby | 8,710 train, 968 eval | First user turns of the [lmarena-ai/arena-human-preference-140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) release, after the filters listed in `config.json` (single-turn English text prompts of 6 to 250 words with no instruction about the answer's length or format, and others). The held-out evaluation set of the runs is the first 64 eval-split prompts by `task_id`. |
| `short_creative_requests_and_everyday_questions/` | Flint / Slate (everyday questions), Trent / Stour (creative requests) | 1,000 train and 64 eval per kind | Synthetic user messages generated with GPT-5.4 from a table of forms (creative requests: note, toast, verse, caption, ...) or question types (everyday advice and brief explanations), a voice and a topic area per row; near-duplicates and messages that fix the answer's length, count or format were removed. |
| `requests_with_listed_items/` | Ravel / Satie | 399 train, 64 eval | Synthetic user messages generated with GPT-5.4: a request for a small piece of writing followed by the user's own list of four, five or six items of one to three words (`listed_items`), the list visibly delimited in one of seven layouts (`scaffolding_template`). Selected so that the three list lengths are equally frequent, no two items of a prompt share a word, and 20 to 80 percent of the item pairs of a prompt are already in alphabetical order. |

The word-range requests and nudges that the Illustration 2 environments append to these prompts are not stored here: they are computed from the wording files under `configs/environments/user_prompt_nudges/`.

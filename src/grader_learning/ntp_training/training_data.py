"""Training data for next-token-prediction (NTP) fine-tuning: SDF documents (the run's token mix), FineWeb web text and
replayed episodes of the base model (its own thinking and answers on unrelated tasks).

Order of the returned datums (before the training loop shuffles them): SDF documents in mix-file order, then web-text
documents in pool order (skipping the first ``HELD_OUT_WEB_DOCUMENTS``) until the web-text budget is met, then replay
episodes in seeded shuffles until their loss-weighted tokens reach the replay budget: replay is ``replay_token_share`` of
all loss-weighted tokens. Replay datums carry loss weight 0 on the prompt and on the bridge between thinking and answer,
1 on the thinking and on the answer. Each datum has a source tag ("sdf", "web", "replay").
"""

from __future__ import annotations

import json
import pathlib
import random
from dataclasses import asdict, dataclass, field

from tinker import Datum, EncodedTextChunk, ModelInput

HELD_OUT_WEB_DOCUMENTS = 50  # first documents of the web-text pool; never trained on (kept for measuring drift)
REPLAY_ID_FIELDS = ("prompt_ids", "think_ids", "bridge_ids", "answer_ids")


def make_datum(text: str, tokenizer, max_length: int, masked_prefix: str = "") -> Datum | None:
    """Next-token-prediction datum on a whole document; tokens of ``masked_prefix`` are in the input with loss weight 0."""
    prefix_ids = tokenizer(masked_prefix, add_special_tokens=False)["input_ids"] if masked_prefix else []
    text_ids = tokenizer(text, truncation=True, max_length=max_length)["input_ids"]
    ids = (prefix_ids + text_ids)[:max_length]
    if len(ids) < 2:
        return None
    weights = [1.0] * (len(ids) - 1)
    for j in range(min(len(prefix_ids) - 1, len(weights))):
        weights[j] = 0.0
    return Datum(model_input=ModelInput(chunks=[EncodedTextChunk(tokens=ids[:-1])]),
                 loss_fn_inputs={"target_tokens": ids[1:], "weights": weights})


def segments_datum(segments: list[tuple[list[int], float]]) -> Datum | None:
    """A datum from exact token segments, each with one loss weight (weights aligned with targets)."""
    ids = [t for segment, _ in segments for t in segment]
    weights = [w for segment, w in segments for _ in segment]
    if len(ids) < 2:
        return None
    return Datum(model_input=ModelInput(chunks=[EncodedTextChunk(tokens=ids[:-1])]),
                 loss_fn_inputs={"target_tokens": ids[1:], "weights": weights[1:]})


@dataclass
class TrainingDataSummary:
    sdf_documents: int = 0
    sdf_tokens: int = 0
    sdf_tokens_by_mix_category: dict = field(default_factory=dict)
    web_documents: int = 0
    web_tokens: int = 0
    replay_episodes: int = 0
    replay_tokens: int = 0  # all target tokens of replay datums (processed and billed, including weight-0 prompt and bridge)
    replay_weighted_tokens: int = 0  # replay target tokens with loss weight 1 (thinking + answer); the budgeted quantity
    replay_token_budget: int = 0
    replay_episodes_available: int = 0

    @property
    def total_tokens(self) -> int:
        return self.sdf_tokens + self.web_tokens + self.replay_tokens

    def as_dict(self) -> dict:
        return {**asdict(self), "total_tokens": self.total_tokens}


def load_web_text_pool(path: str | pathlib.Path) -> list[str]:
    return [json.loads(ln)["text"] for ln in pathlib.Path(path).read_text().splitlines() if ln.strip()]


def add_sdf_and_web_data(sdf_rows: list[dict], web_texts: list[str], web_token_budget: int, tokenizer, max_length: int,
                         data: list[Datum], sources: list[str], summary: TrainingDataSummary) -> None:
    for row in sdf_rows:
        datum = make_datum(row["text"], tokenizer, max_length)
        if datum is None:
            continue
        data.append(datum)
        sources.append("sdf")
        n = len(datum.loss_fn_inputs["target_tokens"].data)
        summary.sdf_documents += 1
        summary.sdf_tokens += n
        category = row.get("mix_category", "unknown")
        summary.sdf_tokens_by_mix_category[category] = summary.sdf_tokens_by_mix_category.get(category, 0) + n
    if web_token_budget <= 0:
        return
    for text in web_texts[HELD_OUT_WEB_DOCUMENTS:]:
        if summary.web_tokens >= web_token_budget:
            break
        datum = make_datum(text, tokenizer, max_length)
        if datum is None:
            continue
        data.append(datum)
        sources.append("web")
        summary.web_documents += 1
        summary.web_tokens += len(datum.loss_fn_inputs["target_tokens"].data)
    if summary.web_tokens < web_token_budget:
        raise RuntimeError(f"web-text pool exhausted: {summary.web_tokens} < {web_token_budget} tokens")


def replay_token_budget(replay_token_share: float, sdf_tokens: int, web_tokens: int) -> int:
    """Replay weight-1 tokens so that replay is ``replay_token_share`` of all trained tokens: S/(1-S) * (SDF + web)."""
    if not 0 <= replay_token_share < 1:
        raise ValueError(f"replay_token_share must be in [0, 1): {replay_token_share}")
    return round(replay_token_share / (1 - replay_token_share) * (sdf_tokens + web_tokens))


def replay_segments(episode: dict, max_length: int) -> list[tuple[list[int], float]]:
    """Prompt (weight 0) / thinking (1) / bridge (0) / answer (1), truncated to ``max_length`` tokens."""
    segments = [(episode["prompt_ids"], 0.0), (episode["think_ids"], 1.0), (episode["bridge_ids"], 0.0),
                (episode["answer_ids"], 1.0)]
    out, left = [], max_length
    for ids, weight in segments:
        if left <= 0:
            break
        out.append((list(ids[:left]), weight))
        left -= len(out[-1][0])
    return out


def load_replay_episodes(path: str | pathlib.Path) -> list[dict]:
    rows = [json.loads(ln) for ln in pathlib.Path(path).read_text().splitlines() if ln.strip()]
    for i, row in enumerate(rows):
        missing = [k for k in REPLAY_ID_FIELDS if k not in row]
        if missing:
            raise ValueError(f"{path} line {i + 1} lacks {missing}")
    return rows


def add_replay_data(episodes: list[dict], replay_token_share: float, max_length: int, *, seed: int, max_passes: int,
                    data: list[Datum], sources: list[str], summary: TrainingDataSummary) -> list[dict]:
    """Append replay datums until their weight-1 tokens reach the budget; episodes are drawn in ``random.Random(seed)``
    shuffles, a fresh shuffle per pass. Returns the chosen episodes in order."""
    budget = replay_token_budget(replay_token_share, summary.sdf_tokens, summary.web_tokens)
    summary.replay_token_budget, summary.replay_episodes_available = budget, len(episodes)
    rng = random.Random(seed)
    chosen: list[dict] = []
    for _ in range(max_passes):
        order = list(range(len(episodes)))
        rng.shuffle(order)
        for i in order:
            if summary.replay_weighted_tokens >= budget:
                break
            datum = segments_datum(replay_segments(episodes[i], max_length))
            if datum is None:
                continue
            data.append(datum)
            sources.append("replay")
            chosen.append(episodes[i])
            summary.replay_episodes += 1
            summary.replay_tokens += len(datum.loss_fn_inputs["target_tokens"].data)
            summary.replay_weighted_tokens += round(sum(datum.loss_fn_inputs["weights"].data))
        if summary.replay_weighted_tokens >= budget:
            break
    if summary.replay_weighted_tokens < budget:
        raise RuntimeError(f"replay episodes exhausted after {max_passes} pass(es): {summary.replay_weighted_tokens} < "
                           f"{budget} weight-1 tokens")
    return chosen

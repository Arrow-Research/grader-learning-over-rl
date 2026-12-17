"""NTP training data and loop (src/grader_learning/ntp_training/): loss weights, replay budget, batch order and run configs.
No network."""

import random

import pytest

from grader_learning.ntp_training.train import load_ntp_config, training_config
from grader_learning.ntp_training.training_data import (TrainingDataSummary, add_replay_data, add_sdf_and_web_data,
                                                        make_datum, replay_segments, replay_token_budget, segments_datum)
from grader_learning.ntp_training.training_loop import TrainingConfig, batch_orders, learning_rate_at, total_steps_for
from grader_learning.settings import REPO_ROOT


class WordTokenizer:
    """One token id per whitespace-separated word; ids are stable within a process."""

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def __call__(self, text, truncation=False, max_length=None, add_special_tokens=True):
        ids = [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]
        return {"input_ids": ids[:max_length] if truncation and max_length else ids}


def small_config(**changes) -> TrainingConfig:
    settings = dict(run_name="x", base_model="m", lora_rank=8, learning_rate=1e-4, warmup_steps=2, schedule="constant",
                    batch_size=3, number_of_epochs=1, max_length=100, seed=4)
    return TrainingConfig(**{**settings, **changes})


def test_document_datum_has_full_loss_weights_and_max_length():
    d = make_datum("a b c d", WordTokenizer(), max_length=100)
    assert list(d.loss_fn_inputs["weights"].data) == [1.0, 1.0, 1.0] and len(d.loss_fn_inputs["target_tokens"].data) == 3
    assert len(make_datum("a b c d e f", WordTokenizer(), max_length=4).loss_fn_inputs["target_tokens"].data) == 3
    assert make_datum("a", WordTokenizer(), max_length=4) is None


def test_sdf_then_web_until_budget_skipping_held_out_documents():
    data, sources, summary = [], [], TrainingDataSummary()
    web = [f"held out {k}" for k in range(50)] + ["w1 w2 w3"] * 10
    add_sdf_and_web_data([{"text": "s1 s2 s3", "mix_category": "c"}], web, 5, WordTokenizer(), 100, data, sources, summary)
    assert sources == ["sdf", "web", "web", "web"] and summary.web_tokens == 6 and summary.sdf_tokens_by_mix_category == {"c": 2}
    with pytest.raises(RuntimeError):
        add_sdf_and_web_data([], web[:51], 100, WordTokenizer(), 100, [], [], TrainingDataSummary())


def test_replay_segments_weights_and_budget():
    d = segments_datum([([1, 2], 0.0), ([3, 4], 1.0), ([5], 0.0), ([6, 7], 1.0)])
    assert list(d.loss_fn_inputs["target_tokens"].data) == [2, 3, 4, 5, 6, 7]
    assert list(d.loss_fn_inputs["weights"].data) == [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    episode = {"prompt_ids": [1, 2], "think_ids": [3] * 5, "bridge_ids": [4], "answer_ids": [5] * 5}
    assert [len(ids) for ids, _ in replay_segments(episode, 8)] == [2, 5, 1]
    assert replay_token_budget(0.2, 1000, 600) == 400
    data, sources, summary = [], [], TrainingDataSummary(sdf_tokens=60, web_tokens=60)
    add_replay_data([episode] * 3, 0.2, 100, seed=0, max_passes=2, data=data, sources=sources, summary=summary)
    assert summary.replay_token_budget == 30 and summary.replay_weighted_tokens == 30 and sources == ["replay"] * 3


def test_batch_order_is_one_seeded_shuffle_per_epoch():
    config = small_config(number_of_epochs=2)
    rng = random.Random(4)
    expected = []
    for _ in range(2):
        order = list(range(7))
        rng.shuffle(order)
        expected += [order[0:3], order[3:6], order[6:9]]
    assert batch_orders(7, config) == expected and total_steps_for(7, config) == 6
    assert learning_rate_at(0, 10, config) == config.learning_rate / 2 and learning_rate_at(5, 10, config) == config.learning_rate


@pytest.mark.parametrize("path", sorted(REPO_ROOT.glob("configs/illustration_*/*_ntp*.yaml")))
def test_ntp_configs_load(path):
    config = load_ntp_config(path)
    assert config["run_name"] == path.stem
    assert abs(sum(c["share"] for c in config["token_mix"]["categories"]) - 1) < 1e-9
    assert training_config(config).batch_size == 16

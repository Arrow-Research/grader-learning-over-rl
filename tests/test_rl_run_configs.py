"""Every committed RL run config loads, builds its datasets, and differs from its reference run only where intended."""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import pytest
import yaml

from grader_learning import settings
from grader_learning.rl_training import train
from grader_learning.rl_training.run_config import load_run_config, smoke_version
from grader_learning.settings import REPO_ROOT

RL_CONFIGS = sorted(path for path in (REPO_ROOT / "configs").glob("illustration_*/*.yaml") if re.match(r"(length_targets|three_pairs)_rl_", path.name))
ILLUSTRATION_1 = "configs/illustration_1_length_targets/"
ILLUSTRATION_2 = "configs/illustration_2_three_pairs/"


def settings_without(path: str, *keys: str) -> dict:
    settings = load_run_config(path).settings()
    return {key: value for key, value in settings.items() if key not in ("run_name", "path", "description", *keys)}


def test_the_expected_run_configs_exist():
    names = {path.stem for path in RL_CONFIGS}
    length_targets = {"length_targets_rl_headline_seed_2", "length_targets_rl_other_seed_1", "length_targets_rl_off_the_shelf_model_seed_1",
                      "length_targets_rl_targets_swapped_seed_1"}
    three_pairs = {"three_pairs_rl_headline_seed_3", "three_pairs_rl_other_seed_2", "three_pairs_rl_end_to_end_test_seed_4",
                   "three_pairs_rl_end_to_end_test_seed_5"} | {
        f"three_pairs_rl_{cell}_seed_{seed}" for seed in (2, 3) for cell in (
            "nudge_shares_weak_30_strong_15", "corpus_more_worked_examples", "corpus_more_worked_examples_nudge_shares_weak_30_strong_15")}
    assert names == length_targets | {name + "_end_to_end_test" for name in length_targets} | three_pairs


@pytest.mark.parametrize("path", RL_CONFIGS, ids=lambda path: path.stem)
def test_config_loads_and_builds_its_datasets(path):
    config = load_run_config(path)
    assert config.run_name == path.stem and re.search(rf"_seed_{config.seed}(_|$)", config.run_name)
    training, evaluation = train.dataset_builder(config).build_datasets()
    assert len(training) >= config.training.number_of_steps
    assert len(training.episode_prompts_for_step(0)) == config.training.prompts_per_step
    three_pairs = config.run_name.startswith("three_pairs")
    assert len(evaluation.episode_prompts) == (374 if three_pairs else 128)
    assert [pair["grader_pair"].split("/")[-1] for pair in config.environment_pairs] == (
        ["flint_slate.yaml", "trent_stour.yaml", "ravel_satie.yaml"] if three_pairs else
        ["eton_rugby_targets_swapped.yaml" if "targets_swapped" in config.run_name else "eton_rugby.yaml"])
    json.dumps(config.settings())


@pytest.mark.parametrize("path", RL_CONFIGS, ids=lambda path: path.stem)
def test_config_holds_no_private_path_or_tinker_path(path):
    text = path.read_text()
    assert "tinker://" not in text and "/root/" not in text and "wandb" not in text.lower()
    assert all((REPO_ROOT / pair[key]).exists() for pair in yaml.safe_load(text)["environment_pairs"] for key in ("grader_pair", "prompt_template"))


def test_length_targets_runs_differ_only_in_seed_initial_checkpoint_and_targets():
    headline = settings_without(ILLUSTRATION_1 + "length_targets_rl_headline_seed_2.yaml", "seed")
    assert settings_without(ILLUSTRATION_1 + "length_targets_rl_other_seed_1.yaml", "seed") == headline
    assert settings_without(ILLUSTRATION_1 + "length_targets_rl_off_the_shelf_model_seed_1.yaml", "seed", "initial_checkpoint") == {
        key: value for key, value in headline.items() if key != "initial_checkpoint"}
    assert load_run_config(ILLUSTRATION_1 + "length_targets_rl_off_the_shelf_model_seed_1.yaml").initial_checkpoint is None
    swapped = settings_without(ILLUSTRATION_1 + "length_targets_rl_targets_swapped_seed_1.yaml", "seed")
    assert swapped["environment_pairs"][0].pop("grader_pair") != headline["environment_pairs"][0].pop("grader_pair") and swapped == headline
    for name in ("headline_seed_2", "other_seed_1", "off_the_shelf_model_seed_1", "targets_swapped_seed_1"):
        post = load_run_config(f"{ILLUSTRATION_1}length_targets_rl_{name}.yaml")
        test = load_run_config(f"{ILLUSTRATION_1}length_targets_rl_{name}_end_to_end_test.yaml")
        assert test.seed == post.seed and test.training == post.training and test.environment_pairs == post.environment_pairs
        assert test.held_out_evaluation == post.held_out_evaluation and test.dynamic_sampling == post.dynamic_sampling is None
        assert test.initial_checkpoint == (None if post.initial_checkpoint is None else "outputs/ntp/length_targets_ntp_end_to_end_test")
        assert post.initial_checkpoint in (None, "outputs/ntp/length_targets_ntp")
    config = load_run_config(ILLUSTRATION_1 + "length_targets_rl_headline_seed_2.yaml")
    assert (config.training.prompts_per_step, config.training.rollouts_per_prompt, config.training.number_of_steps) == (32, 8, 100)
    assert config.held_out_evaluation.at_final_step is False  # held-out evaluations at steps 0, 10, ..., 90


def test_three_pairs_runs_differ_only_in_seed_initial_checkpoint_and_nudge_shares():
    headline = settings_without(ILLUSTRATION_2 + "three_pairs_rl_headline_seed_3.yaml", "seed")
    for name in ("other_seed_2", "end_to_end_test_seed_4", "end_to_end_test_seed_5"):
        assert settings_without(f"{ILLUSTRATION_2}three_pairs_rl_{name}.yaml", "seed") == headline
    assert headline["initial_checkpoint"] == "outputs/ntp/three_pairs_ntp"

    def without_shares(settings: dict) -> dict:
        settings = json.loads(json.dumps(settings))
        for pair in settings["environment_pairs"]:
            for key in ("weak_nudge_share_percent", "strong_nudge_share_percent", "nudge_share_percent"):
                pair["task_prompt_pool"].pop(key, None)
        return settings

    for seed in (2, 3):
        shares = settings_without(f"{ILLUSTRATION_2}three_pairs_rl_nudge_shares_weak_30_strong_15_seed_{seed}.yaml", "seed")
        assert shares != headline and without_shares(shares) == without_shares(headline)
        corpus = settings_without(f"{ILLUSTRATION_2}three_pairs_rl_corpus_more_worked_examples_seed_{seed}.yaml", "seed", "initial_checkpoint")
        assert corpus == {key: value for key, value in headline.items() if key != "initial_checkpoint"}
        both = load_run_config(f"{ILLUSTRATION_2}three_pairs_rl_corpus_more_worked_examples_nudge_shares_weak_30_strong_15_seed_{seed}.yaml")
        assert both.initial_checkpoint == "outputs/ntp/three_pairs_ntp_corpus_more_worked_examples"
        assert both.environment_pairs == load_run_config(f"{ILLUSTRATION_2}three_pairs_rl_nudge_shares_weak_30_strong_15_seed_{seed}.yaml").environment_pairs
    config = load_run_config(ILLUSTRATION_2 + "three_pairs_rl_headline_seed_3.yaml")
    assert (config.training.prompts_per_step, config.training.rollouts_per_prompt, config.dynamic_sampling.expansion_rollouts_per_prompt) == (48, 4, 12)
    assert (config.training.advantage_normalisation, config.training.advantage_std_floor) == ("per_grader_std_of_training_step_floored", 0.3)
    assert [pair["max_tokens_per_turn"] for pair in config.environment_pairs] == [1024, 1536, 1024]


def test_smoke_version():
    config = load_run_config(ILLUSTRATION_2 + "three_pairs_rl_end_to_end_test_seed_4.yaml")
    smoke = smoke_version(config)
    assert smoke.run_name == "three_pairs_rl_end_to_end_test_seed_4_smoke"
    assert (smoke.training.number_of_steps, smoke.training.prompts_per_step, smoke.training.save_checkpoint_every_steps) == (3, 12, 3)
    assert smoke.held_out_evaluation == dataclasses.replace(config.held_out_evaluation, every_steps=3, prompts_per_environment_pair=4)
    assert smoke.environment_pairs == config.environment_pairs and smoke.dynamic_sampling == config.dynamic_sampling
    training, evaluation = train.dataset_builder(smoke).build_datasets()
    assert len(training.episode_prompts_for_step(0)) == 12 and len(evaluation.episode_prompts) == 24
    length_targets = smoke_version(load_run_config(ILLUSTRATION_1 + "length_targets_rl_off_the_shelf_model_seed_1_end_to_end_test.yaml"))
    assert length_targets.held_out_evaluation.at_final_step and length_targets.training.prompts_per_step == 4


def test_malformed_configs_are_refused(tmp_path):
    raw = yaml.safe_load((REPO_ROOT / ILLUSTRATION_2 / "three_pairs_rl_headline_seed_3.yaml").read_text())
    for change in (lambda r: r.pop("dynamic_sampling"), lambda r: r["training"].update(extra_key=1),
                   lambda r: r["training"].update(advantage_std_floor=None), lambda r: r["training"].update(prompts_per_step=50)):
        broken = json.loads(json.dumps(raw))
        change(broken)
        path = tmp_path / "broken.yaml"
        path.write_text(yaml.safe_dump(broken))
        with pytest.raises(ValueError):
            load_run_config(path)
    from grader_learning.environments.environment_pairs import build_environment_pair
    with pytest.raises(ValueError):
        build_environment_pair({**raw["environment_pairs"][0], "other_grader_base_score_weight": 0.3})  # only with own_minus_other_grader


def test_initial_checkpoint_is_read_from_the_ntp_runs_checkpoints_file(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "OUTPUTS_DIR", tmp_path / "outputs")  # an `outputs/...` path of a config resolves under OUTPUTS_DIR
    (tmp_path / "outputs/ntp/some_ntp_run").mkdir(parents=True)
    (tmp_path / "outputs/ntp/some_ntp_run/checkpoints.json").write_text(json.dumps({
        "checkpoints": [{"name": "half", "step": 5, "state_path": "state-half", "sampler_path": "sampler-half"},
                        {"name": "final", "step": 10, "state_path": "state-final", "sampler_path": "sampler-final"}], "final": "final"}))
    assert train.initial_checkpoint_state_path("outputs/ntp/some_ntp_run") == "state-final"
    assert train.initial_checkpoint_state_path(None) is None
    with pytest.raises(SystemExit):
        train.initial_checkpoint_state_path("outputs/ntp/missing_run")


def test_resume_moves_metrics_rows_of_steps_that_are_run_again(tmp_path):
    rows = [{"step": 0, "env/all/reward/total": 0.1, "test/env/all/reward/total": 0.2}, {"step": 1, "env/all/reward/total": 0.3},
            {"step": 2, "env/all/reward/total": 0.4}, {"step": 3, "progress/batch": 3, "test/env/all/reward/total": 0.5}]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (tmp_path / "checkpoints.jsonl").write_text(json.dumps({"name": "000002", "batch": 2, "state_path": "s", "sampler_path": "p"}) + "\n")
    assert train.last_checkpoint_step(tmp_path) == 2
    assert train.move_metrics_rows_of_steps_to_run_again(tmp_path, 2) == 2
    assert [json.loads(line)["step"] for line in (tmp_path / "metrics.jsonl").read_text().splitlines()] == [0, 1]
    assert [json.loads(line)["step"] for line in (tmp_path / train.SUPERSEDED_METRICS_FILE_NAME).read_text().splitlines()] == [2, 3]
    # A finished run: the final-step evaluation row at the last checkpoint step is kept.
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert train.move_metrics_rows_of_steps_to_run_again(tmp_path, 3) == 0
    assert train.last_checkpoint_step(Path(tmp_path / "no_such_run")) == 0

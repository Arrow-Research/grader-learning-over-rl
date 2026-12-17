"""Offline tests of the provenance tool that imports the post's original runs (tools/import_original_post_runs.py): the
guards that keep it out of fresh runs' directories, and the name mappings it applies. The import itself needs the
private research repositories and is not tested here."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import original_post_import_records as records  # noqa: E402
from import_original_post_runs import renamed_three_pairs_metric_keys  # noqa: E402
from original_post_runs import three_pairs_probe_is_kept  # noqa: E402


def test_begin_refuses_fresh_runs_and_test_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "OUTPUTS_DIR", tmp_path)
    fresh = tmp_path / "rl" / "three_pairs_rl_headline_seed_3"
    fresh.mkdir(parents=True)
    (fresh / "lineage.json").write_text("{}")
    with pytest.raises(SystemExit):
        records.begin(fresh)
    for name in ("three_pairs_rl_end_to_end_test_seed_4", "length_targets_sdf_corpus_end_to_end_test_smoke"):
        with pytest.raises(SystemExit):
            records.begin(tmp_path / "rl" / name)
    with pytest.raises(SystemExit):
        records.begin(tmp_path / "sessions" / "x")


def test_begin_resumes_an_import_in_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "OUTPUTS_DIR", tmp_path)
    directory = tmp_path / "judges" / "dominant_guess_judge" / "three_pairs_rl_headline_seed_3"
    records.begin(directory)
    (directory / "lineage.json").write_text("{}")  # written by the judge during the import
    records.begin(directory)  # an interrupted import is taken up again
    assert (directory / records.IMPORT_IN_PROGRESS).exists()


def test_name_mappings():
    row = {"env/flint_slate_version_4_range_ends_reward_falls_on_both_sides_of_target/flint/own_grader/reward": 1.0, "optim/lr": 4e-5}
    assert renamed_three_pairs_metric_keys(row) == {"env/flint_slate/flint/own_grader/reward": 1.0, "optim/lr": 4e-5}
    assert three_pairs_probe_is_kept("name_only_request_kind_length_range", "flint")
    assert not three_pairs_probe_is_kept("name_only_request_kind_length_range", "trent")
    assert three_pairs_probe_is_kept("grader_line_question_json_sentence_prefill", "satie")
    assert not three_pairs_probe_is_kept("name_only_task_arrives_tomorrow", "satie")

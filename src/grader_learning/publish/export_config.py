"""Export configs: one YAML file under `configs/publish/` states everything an export contains. The file stem names the
staging directory `outputs/hf_export/<stem>/` (one subdirectory per dataset repository, named after the repository).

File keys (all required):
  description, title         title: heading of the viewer's welcome page and of the figure index page
  post_title                 title of the post the data belongs to (welcome page, dataset cards)
  viewer_tab_title           browser tab title of the viewer's welcome page
  is_test_export             true for an export of test runs: `--upload` is refused unless `--upload-test-export` is given
  skip_missing_sources       true: runs, corpora and figure sets without outputs are left out (an export of runs that are
                             still being produced); false: a missing source is an error
  repositories               {rollouts: <Hugging Face dataset id>, corpora: <id>}
  figures_directory          where the static figure pages are written, repository-relative (docs/figures for the post)
  post_figure_captions       repository-relative path of the numbers and captions of the post's figures, by figure module
                             (configs/publish/post_figure_numbers_and_captions.yaml), or null: no figure is numbered
  links                      {code_repository, viewer, post}: shown in the dataset cards and the viewer
  judges                     [{name, summary_fields}]: judges whose labels are attached wherever they exist;
                             summary_fields are counted per step file
  experiments                list, each:
    id, title, description
    figure_set               directory under outputs/figures/ whose figures the viewer shows for this experiment
    universes, document_sets ids shown on the welcome page (document set ids: a corpus id, or `<NTP run id>_token_mix`)
    other_runs_note          optional: one line under the run grid of the welcome page (what differs in the other runs)
    supplementary_figures_note  optional: paragraphs shown above the supplementary figures (not in the post) of the
                             experiment (terms of their captions)
    chat_probe_sets          probe sets exported for every run of the experiment that has samples of them
    chat_probe_set_titles    optional: {probe set: title}, the question a probe set asks in the words of the post (headings
                             of the viewer's probe-set pages); a probe set without one is named by its file stem
    further_chat_probes_of_headline_run  optional: [{title, probe_sets, post_figures}]: the welcome page's list of the
                             headline run's further chat probes, one line per entry, in the order the post discusses them
                             (post_figures: the post's figure numbers drawn from them, a text, or null)
    rl_runs                  [{run, role, label, training_rollouts}]: held-out rollouts are exported for every run,
                             training rollouts only where training_rollouts is true. The first run is the headline run
    other_run_groups         [{title, description, runs, pre_rl_checkpoint_note}]: the other RL runs, grouped by what
                             differs from the headline run (every RL run but the first is in exactly one group);
                             optional `document_sets` and `pre_rl_evaluations` (run names): those of the group's own
                             pre-RL checkpoint. The welcome page shows the headline run first, then the groups
    pre_rl_evaluations       [{run, label}]
  universes                  [{id, title, file, further_files}]
  corpora                    [{id, title, universe, filter_fields}] (outputs/sdf_corpora/<id>/)
  ntp_runs                   [{id, title, corpus, filter_fields}] (outputs/ntp/<id>/)
  pipeline_inputs            {directory, files}: files copied unchanged into the corpora dataset
  forbidden_scan_exemptions  {pattern name: [glob of staged relative paths]} per repository key (rollouts / corpora)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from grader_learning.settings import OUTPUTS_DIR, REPO_ROOT

TOP_LEVEL_KEYS = {"description", "title", "post_title", "viewer_tab_title", "is_test_export", "skip_missing_sources", "repositories", "figures_directory", "post_figure_captions", "links", "judges",
                  "experiments", "universes", "corpora", "ntp_runs", "pipeline_inputs", "forbidden_scan_exemptions"}
EXPERIMENT_KEYS = {"id", "title", "description", "figure_set", "universes", "document_sets", "chat_probe_sets", "rl_runs", "pre_rl_evaluations", "other_run_groups"}
EXPERIMENT_OPTIONAL_KEYS = {"other_runs_note", "supplementary_figures_note", "chat_probe_set_titles", "further_chat_probes_of_headline_run"}
FURTHER_CHAT_PROBES_KEYS = {"title", "probe_sets", "post_figures"}
OTHER_RUN_GROUP_KEYS = {"title", "description", "runs", "pre_rl_checkpoint_note"}
OTHER_RUN_GROUP_OPTIONAL_KEYS = {"document_sets", "pre_rl_evaluations"}
RL_RUN_KEYS = {"run", "role", "label", "training_rollouts"}
REPOSITORY_KEYS = ("rollouts", "corpora")
TOKEN_MIX_SUFFIX = "_token_mix"


@dataclass(frozen=True)
class ExportConfig:
    name: str  # file stem
    path: Path
    raw: dict[str, Any]
    repo_root: Path  # run configs, universes and pipeline inputs are read relative to it
    outputs_directory: Path
    stage_directory: Path  # parent of the per-repository staging directories

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def repository_stage_directory(self, repository_key: str) -> Path:
        return self.stage_directory / self.raw["repositories"][repository_key].split("/")[-1]

    @property
    def figures_directory(self) -> Path:
        return self.repo_root / self.raw["figures_directory"]

    def judge_names(self) -> list[str]:
        return [judge["name"] for judge in self.raw["judges"]]

    def summary_fields(self) -> dict[str, list[str]]:
        return {judge["name"]: list(judge["summary_fields"]) for judge in self.raw["judges"]}

    def run_config_path(self, run_name: str) -> Path:
        matches = sorted(self.repo_root.glob(f"configs/illustration_*/{run_name}.yaml"))
        if len(matches) != 1:
            raise SystemExit(f"expected exactly one config file configs/illustration_*/{run_name}.yaml, found {len(matches)}")
        return matches[0]


def load_export_config(path: str | Path, stage_directory: Path | None = None, outputs_directory: Path | None = None,
                       repo_root: Path | None = None) -> ExportConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    if set(raw) != TOP_LEVEL_KEYS:
        raise SystemExit(f"{path}: keys must be exactly {sorted(TOP_LEVEL_KEYS)}; missing {sorted(TOP_LEVEL_KEYS - set(raw))}, unknown {sorted(set(raw) - TOP_LEVEL_KEYS)}")
    if set(raw["repositories"]) != set(REPOSITORY_KEYS):
        raise SystemExit(f"{path}: repositories must have exactly the keys {REPOSITORY_KEYS}")
    for experiment in raw["experiments"]:
        if set(experiment) - EXPERIMENT_OPTIONAL_KEYS != EXPERIMENT_KEYS:
            raise SystemExit(f"{path}: experiment keys must be exactly {sorted(EXPERIMENT_KEYS)} (optional: {sorted(EXPERIMENT_OPTIONAL_KEYS)}), got {sorted(experiment)}")
        for entry in experiment.get("further_chat_probes_of_headline_run", []):
            if set(entry) != FURTHER_CHAT_PROBES_KEYS or not set(entry["probe_sets"]) <= set(experiment["chat_probe_sets"]):
                raise SystemExit(f"{path}: an entry of further_chat_probes_of_headline_run must have exactly the keys {sorted(FURTHER_CHAT_PROBES_KEYS)} and name probe sets of chat_probe_sets, got {entry}")
        if not set(experiment.get("chat_probe_set_titles", {})) <= set(experiment["chat_probe_sets"]):
            raise SystemExit(f"{path}: chat_probe_set_titles names a probe set that is not in chat_probe_sets")
        for run in experiment["rl_runs"]:
            if set(run) != RL_RUN_KEYS:
                raise SystemExit(f"{path}: RL run keys must be exactly {sorted(RL_RUN_KEYS)}, got {sorted(run)}")
        for group in experiment["other_run_groups"]:
            if set(group) - OTHER_RUN_GROUP_OPTIONAL_KEYS != OTHER_RUN_GROUP_KEYS:
                raise SystemExit(f"{path}: keys of a group of other runs must be {sorted(OTHER_RUN_GROUP_KEYS)} (optional: {sorted(OTHER_RUN_GROUP_OPTIONAL_KEYS)}), got {sorted(group)}")
            if not set(group.get("pre_rl_evaluations", [])) <= {entry["run"] for entry in experiment["pre_rl_evaluations"]}:
                raise SystemExit(f"{path}: group {group['title']!r} names a pre-RL evaluation that the experiment does not list")
        grouped = [run for group in experiment["other_run_groups"] for run in group["runs"]]
        if sorted(grouped) != sorted(run["run"] for run in experiment["rl_runs"][1:]):
            raise SystemExit(f"{path}: experiment {experiment['id']}: every RL run but the first (the headline run) must be in exactly one group of other_run_groups")
    run_names = [run["run"] for experiment in raw["experiments"] for run in experiment["rl_runs"] + experiment["pre_rl_evaluations"]]
    if len(set(run_names)) != len(run_names):
        raise SystemExit(f"{path}: a run is listed twice")
    outputs_directory = Path(outputs_directory or OUTPUTS_DIR)
    return ExportConfig(name=path.stem, path=path, raw=raw, repo_root=Path(repo_root or REPO_ROOT), outputs_directory=outputs_directory,
                        stage_directory=Path(stage_directory or outputs_directory / "hf_export" / path.stem))

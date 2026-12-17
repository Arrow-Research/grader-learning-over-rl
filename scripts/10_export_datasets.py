"""Pipeline stage 10: export the data of an export config as two Hugging Face datasets, and the figure pages of the
static viewer (src/grader_learning/publish/).

  uv run python scripts/10_export_datasets.py --dry-run                     # what would be exported, no writes
  uv run python scripts/10_export_datasets.py                               # stage both datasets and the figure pages
  uv run python scripts/10_export_datasets.py --repo rollouts               # one dataset
  uv run python scripts/10_export_datasets.py --upload --dry-run            # what an upload would create
  uv run python scripts/10_export_datasets.py --upload                      # stage, scan, upload (private by default)
  uv run python scripts/10_export_datasets.py --config configs/publish/end_to_end_test_datasets.yaml   # the test runs

The export config (default configs/publish/post_datasets.yaml; keys in publish/export_config.py) names the dataset
repositories, the runs, probe sets, judges, corpora and figure sets. Each dataset is staged in
<stage-dir>/<repository name>/ (default stage-dir: outputs/hf_export/<config stem>/; layout: publish/README.md).
Re-running skips outputs whose sources are unchanged. After staging, the tree is scanned for forbidden strings
(absolute paths, checkpoint paths, experiment-tracker names, key-shaped tokens, e-mail addresses, names of private
repositories and runs: publish/common.py); the result is written to <stage-dir>/<repository name>.scan.json and any
match that the config does not exempt aborts an upload. Upload needs HF_TOKEN (from the dotenv file named by
GRADER_LEARNING_ENV_FILE, or .env).
"""
import argparse
import json
import os
import sys
from pathlib import Path

from grader_learning.publish import cards, corpora, figures, rollouts, upload
from grader_learning.publish.common import dumps, git_commit, scan_tree, write_text_if_changed
from grader_learning.publish.export_config import REPOSITORY_KEYS, ExportConfig, load_export_config
from grader_learning.settings import REPO_ROOT, load_api_keys

DEFAULT_CONFIG = REPO_ROOT / "configs" / "publish" / "post_datasets.yaml"


def stage(config: ExportConfig, repository_key: str) -> None:
    directory = config.repository_stage_directory(repository_key)
    if repository_key == "corpora":
        card = cards.corpora_card(config, corpora.export_corpora(config), git_commit())
    else:
        figures.export_figures(config)
        card = cards.rollouts_card(config, rollouts.export_rollouts(config), git_commit())
    write_text_if_changed(directory / "README.md", card)
    write_text_if_changed(directory / "canary.txt", cards.canary_text())


def scan(config: ExportConfig, repository_key: str) -> int:
    """Scan a staged repository, write <stage-dir>/<repository name>.scan.json, print a summary; return the number of hits."""
    directory = config.repository_stage_directory(repository_key)
    result = scan_tree(directory, exemptions=(config["forbidden_scan_exemptions"] or {}).get(repository_key))
    write_text_if_changed(config.stage_directory / f"{directory.name}.scan.json", dumps(result, indent=1) + "\n")
    hits = sum(result["hits"].values())
    print(f"{config['repositories'][repository_key]}: {result['files']} files scanned; forbidden-pattern hits {hits} "
          f"{ {name: count for name, count in result['hits'].items() if count} }; exempted by the config "
          f"{ {name: count for name, count in result['exempted'].items() if count} }")
    return hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo", choices=[*REPOSITORY_KEYS, "all"], default="all")
    parser.add_argument("--stage-dir", type=Path, default=None, help="parent of the per-repository staging directories (default outputs/hf_export/<config stem>/)")
    parser.add_argument("--upload", action="store_true", help="upload the staged repositories after a clean scan")
    visibility = parser.add_mutually_exclusive_group()
    visibility.add_argument("--private", dest="private", action="store_true", default=True, help="private repositories (default)")
    visibility.add_argument("--public", dest="private", action="store_false")
    parser.add_argument("--upload-test-export", action="store_true", help="allow --upload for a config with is_test_export: true")
    parser.add_argument("--skip-export", action="store_true", help="scan (and upload) what is staged without re-exporting")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_export_config(args.config, stage_directory=args.stage_dir)
    keys = list(REPOSITORY_KEYS) if args.repo == "all" else [args.repo]
    if args.upload and config["is_test_export"] and not args.upload_test_export:
        sys.exit(f"{args.config} is a test export: pass --upload-test-export to upload it")
    if args.dry_run:
        for key in keys:
            directory = config.repository_stage_directory(key)
            plan: dict = {"repository": config["repositories"][key], "stage_directory": str(directory)}
            if key == "rollouts":
                plan |= {"runs": rollouts.plan(config), "figures_directory": str(config.figures_directory)}
            else:
                plan |= {"corpora": [c["id"] for c in config["corpora"]], "ntp_runs": [r["id"] for r in config["ntp_runs"]],
                         "universes": [u["id"] for u in config["universes"]], "pipeline_inputs": config["pipeline_inputs"]["files"]}
            if args.upload:
                plan["upload"] = upload.upload_plan(config["repositories"][key], directory, args.private) if directory.exists() else "nothing staged yet"
            print(json.dumps(plan, indent=1))
        return
    for key in keys:
        if not args.skip_export:
            stage(config, key)
        hits = scan(config, key)
        if args.upload:
            if hits:
                sys.exit(f"refusing to upload {config['repositories'][key]}: {hits} forbidden-pattern hits (see {config.stage_directory / (config.repository_stage_directory(key).name + '.scan.json')})")
            load_api_keys()
            if not os.environ.get("HF_TOKEN"):
                sys.exit("HF_TOKEN is not set")
            print("uploaded:", upload.upload_repo(config["repositories"][key], config.repository_stage_directory(key), private=args.private))


if __name__ == "__main__":
    main()

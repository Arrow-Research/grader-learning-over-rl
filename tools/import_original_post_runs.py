"""Bring the post's original runs into this repository's layout under `outputs/`, so that the post's RL configs and
analyses can read them. Provenance tool, not part of the pipeline: the original runs were produced by earlier research
code in two private research repositories, whose roots are given on the command line.

  uv run python tools/import_original_post_runs.py --three-pairs-research-repository <path> [--dry-run]

Imports:
  NTP checkpoints   outputs/ntp/<run>/checkpoints.json for the two pre-RL checkpoints of Illustration 2
                    (`three_pairs_ntp`, `three_pairs_ntp_corpus_more_worked_examples`), in the format that
                    `grader_learning.rl_training.train.initial_checkpoint_state_path` reads, so RL runs of this repository
                    can start from the post's pre-RL checkpoints.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from grader_learning.settings import OUTPUTS_DIR
from original_post_runs import ORIGINAL_NTP_RUNS


def import_ntp_checkpoints(three_pairs_repository: Path, dry_run: bool) -> None:
    """Write outputs/ntp/<run>/checkpoints.json with the final checkpoint of each original NTP run."""
    for run_name, (original_directory, final_checkpoint_name) in ORIGINAL_NTP_RUNS.items():
        original = json.loads((three_pairs_repository / original_directory / "checkpoints.json").read_text())[final_checkpoint_name]
        record = {"checkpoints": [{"name": "final", "step": original["step"], "state_path": original["state"],
                                   "sampler_path": original["sampler"]}],
                  "final": "final",
                  "imported_from": f"{original_directory}/checkpoints.json, checkpoint {final_checkpoint_name}"}
        destination = OUTPUTS_DIR / "ntp" / run_name / "checkpoints.json"
        if destination.exists() and json.loads(destination.read_text()) != record:
            raise SystemExit(f"{destination} exists with different contents; refusing to overwrite")
        print(f"{'would write' if dry_run else 'write'} {destination} (final checkpoint at step {original['step']} of {original_directory})")
        if not dry_run:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--three-pairs-research-repository", type=Path, required=True,
                        help="root of the research repository that ran Illustration 2")
    parser.add_argument("--dry-run", action="store_true", help="print what would be written")
    arguments = parser.parse_args()
    import_ntp_checkpoints(arguments.three_pairs_research_repository, arguments.dry_run)


if __name__ == "__main__":
    main()

"""Download the post's rollouts dataset from Hugging Face and rebuild from it the outputs layout that the figures and
judges read (rollout files, chat-probe answers, judge labels; src/grader_learning/publish/restore_outputs.py), so that
scripts/09_make_figures.py draws the post's figures without re-running training.

  uv run python scripts/download_post_runs.py --outputs-directory restored_outputs        # download and restore
  uv run python scripts/download_post_runs.py --from-directory DIR --outputs-directory restored_outputs   # a local copy of the dataset
  GRADER_LEARNING_OUTPUTS_DIR=restored_outputs uv run --group schematic-figures python scripts/09_make_figures.py \\
      --config configs/illustration_1_length_targets/length_targets_figures.yaml

The download is about 2 GB (the dataset's per-step rollout and chat-probe files and index.json; the Hugging Face cache
keeps it). Restore into an empty directory and point GRADER_LEARNING_OUTPUTS_DIR at it, so that the restored runs never
mix with runs of your own: a file that exists with other content stops the restore. Rerunning the same command checks
the restored files and rewrites none. The restored directory records its source in restored_from_dataset.json.
"""
import argparse
from pathlib import Path

from grader_learning.publish.restore_outputs import ROLLOUTS_DATASET, download_dataset, restore_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs-directory", type=Path, required=True, help="where to rebuild the outputs layout (an empty or new directory)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--repository", default=ROLLOUTS_DATASET, help=f"Hugging Face dataset (default {ROLLOUTS_DATASET})")
    source.add_argument("--from-directory", type=Path, help="a local copy of the rollouts dataset instead of the download")
    parser.add_argument("--revision", default=None, help="dataset revision (branch, tag or commit) to download")
    arguments = parser.parse_args()
    if arguments.from_directory:
        dataset_directory, description = arguments.from_directory, f"local copy {arguments.from_directory.name}"
    else:
        dataset_directory = download_dataset(arguments.repository, arguments.revision)
        description = f"https://huggingface.co/datasets/{arguments.repository} at revision {dataset_directory.name}"
    record = restore_outputs(dataset_directory, arguments.outputs_directory.absolute(), description)
    print(f"restored {len(record['runs'])} runs into {arguments.outputs_directory}")


if __name__ == "__main__":
    main()

"""Pipeline stage 9: the figures of the post, from the stored rollouts, chat answers and judge labels of the runs named
in a figure config. Code: src/grader_learning/figures/ (one module per figure; its docstring says what is plotted).

  uv run python scripts/09_make_figures.py --config configs/illustration_1_length_targets/length_targets_figures.yaml
  uv run python scripts/09_make_figures.py --config configs/illustration_2_three_pairs/three_pairs_figures.yaml --only figure_5_three_pairs_reward_exact_hits_and_dominant_guess
  uv run python scripts/09_make_figures.py --config configs/illustration_1_length_targets/length_targets_figures_end_to_end_test.yaml --dry-run
  uv run --group schematic-figures python scripts/09_make_figures.py --config ... --only figure_2_length_targets_setup_and_dynamics

Figure configs: `<illustration>_figures.yaml` draws the post's figures from the post's runs;
`<illustration>_figures_end_to_end_test.yaml` draws the same figures from the runs of the end-to-end test.
Outputs: outputs/figures/<config file stem>/<figure name>.png and .json (every plotted number). A figure whose rollouts,
chat answers or judge labels do not exist yet is skipped with a message naming what is missing. --dry-run lists, per
figure, the inputs it reads, the output it writes and whether it would be skipped; nothing is drawn.
The schematic figures (2 and 4) and the prompt cards are rendered with a headless Chromium and need the dependency
group `schematic-figures`; without it they are skipped.
"""
import argparse

from grader_learning.figures.loading import load_figure_set
from grader_learning.figures.make_figures import FIGURE_MODULES, make_figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="figure config (YAML)")
    parser.add_argument("--only", nargs="+", choices=FIGURE_MODULES, metavar="FIGURE", help="draw only these figures (default: the config's list)")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    make_figures(load_figure_set(arguments.config), arguments.only, arguments.dry_run)


if __name__ == "__main__":
    main()

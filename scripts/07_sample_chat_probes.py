"""Pipeline stage 7: sample a probe set of chat questions about the graders at the checkpoints of one run
(out-of-distribution evaluation). Code: src/grader_learning/chat_probes/; probe-set keys: chat_probes/probe_sets.py.

  uv run python scripts/07_sample_chat_probes.py --run three_pairs_rl_headline_seed_3 \
      --probe-set configs/illustration_2_three_pairs/three_pairs_chat_probes.yaml [--steps 0 120] [--dry-run]
  uv run python scripts/07_sample_chat_probes.py --run length_targets_rl_off_the_shelf_model_seed_1 \
      --probe-set configs/illustration_1_length_targets/length_targets_chat_probes.yaml --steps 0 100

--run is an RL run or a pre-RL evaluation (config file stem); step 0 is the run's initial checkpoint (the off-the-shelf
base model when there is none). Default steps: the probe set's. Outputs: outputs/chat_probes/<run>/<probe set>/samples.jsonl
(+ sample_cache/, config.json, checkpoints.json). Rerun the same command to resume.
API key: TINKER_API_KEY (environment, or the dotenv file named by GRADER_LEARNING_ENV_FILE).
"""
import argparse
import json

from grader_learning.chat_probes.sample_probe_set import sample_probe_set
from grader_learning.settings import load_api_keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--probe-set", required=True, help="probe-set YAML file")
    parser.add_argument("--steps", type=int, nargs="+")
    parser.add_argument("--max-concurrency", type=int, default=32, help="Tinker sampling requests in flight")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    if not arguments.dry_run:
        load_api_keys()
    print(json.dumps(sample_probe_set(arguments.run, arguments.probe_set, arguments.steps, arguments.dry_run, arguments.max_concurrency), indent=1))


if __name__ == "__main__":
    main()

"""Pipeline stage 3: the token mix of one NTP run (src/grader_learning/ntp_training/token_mix.py): the SDF documents the run
trains on, sampled from its SDF corpus to a token budget with a token share per category, as set in the run config's
`token_mix` section.

  uv run python scripts/03_build_ntp_token_mix.py --config configs/illustration_1_length_targets/length_targets_ntp.yaml
  uv run python scripts/03_build_ntp_token_mix.py --config <config> --dry-run    # per-category counts, nothing written

Outputs: outputs/ntp/<run name>/token_mix.jsonl and token_mix_summary.json. Free; seconds.
"""
import argparse
import json

from grader_learning.ntp_training.train import build_token_mix, compute_token_mix, load_ntp_config, run_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="an ntp run config (YAML)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_ntp_config(args.config)
    if args.dry_run:
        selected, summary = compute_token_mix(config)
        print(json.dumps({"output_directory": str(run_directory(config)), "sdf_corpus": config["sdf_corpus"],
                          "documents": len(selected), "tokens": sum(r["n_tokens"] for r in selected), "categories": summary},
                         indent=2))
        return
    print(json.dumps(build_token_mix(config), indent=2))


if __name__ == "__main__":
    main()

"""Pipeline stage 2: one SDF corpus (src/grader_learning/sdf_corpora/): draw or brainstorm the document specifications,
write the documents, check them and select the corpus, as set by one run config.

  uv run python scripts/02_generate_sdf_corpus.py --config configs/illustration_1_length_targets/length_targets_sdf_corpus.yaml
  uv run python scripts/02_generate_sdf_corpus.py --config <config> --smoke 10    # 10 documents -> outputs/sdf_corpora/<run>_smoke/
  uv run python scripts/02_generate_sdf_corpus.py --config <config> --dry-run     # settings and one document prompt, no API call

Outputs: outputs/sdf_corpora/<run name>/ (run name = config file stem; layout in sdf_corpora/corpus_run.py). Needs
OPENROUTER_API_KEY. Resumable: rerun the same command after an interruption.
"""
import argparse
import asyncio
import json

from grader_learning.sdf_corpora.corpus_run import load_run_config, plan, run_sdf_corpus
from grader_learning.settings import load_api_keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="an sdf_corpus run config (YAML)")
    parser.add_argument("--smoke", type=int, default=0, metavar="N", help="write only N documents (smaller brainstorm)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        config = load_run_config(args.config)
        p = plan(config, args.smoke)
        print(json.dumps({"output_directory": str(p["directory"]), **{k: v for k, v in config.items() if k != "corpus"},
                          "generation_in_force": p["generation"],
                          "corpus": {k: (v if not isinstance(v, list) or len(v) < 8 else f"{len(v)} entries")
                                     for k, v in config["corpus"].items()}}, indent=2))
        print("\n===== example document prompt (no API call) =====\n" + p["design"].example_prompt(p["universe"], p["generation"]))
        return
    load_api_keys()
    asyncio.run(run_sdf_corpus(args.config, args.smoke))


if __name__ == "__main__":
    main()

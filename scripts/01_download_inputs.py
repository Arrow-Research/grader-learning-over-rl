"""Pipeline stage 1: download the frozen inputs of NTP training into data/downloads/ (not committed) and check their sha256.

  uv run python scripts/01_download_inputs.py             # download what is missing, then check every file
  uv run python scripts/01_download_inputs.py --dry-run   # list the files, their expected sha256 and what is present

    data/downloads/fineweb_pool/fineweb_sample10BT_pool_seed42_n16000.jsonl
        the first 16,000 documents of a seeded shuffle-buffer stream (seed 42, buffer 20,000) of HuggingFaceFW/fineweb
        sample-10BT; NTP runs skip the first 50 documents and take documents in order until their web-text budget is met.
    data/downloads/replay/episodes.jsonl (+ config.json, summary.json)
        1,337 two-turn episodes (thinking, then answer) of the base model on PopQA, AlpacaEval and Reasoning Gym tasks, with
        their token ids; NTP runs replay them so that fine-tuning on documents does not erode the model's own two-turn
        behaviour. Built for the previous post's repository
        (https://github.com/Arrow-Research/grader-targeting-reasoning-from-sdf, stage 4) and reused unchanged.

Both are files of the Hugging Face dataset HUGGING_FACE_DATASET (folders fineweb_pool/ and replay/).
"""
import argparse
import hashlib
import shutil

from grader_learning.settings import DATA_DIR

HUGGING_FACE_DATASET = "arrow-research/grader-learning-sdf-corpora"
DOWNLOADS_DIR = DATA_DIR / "downloads"
EXPECTED_SHA256 = {
    "fineweb_pool/fineweb_sample10BT_pool_seed42_n16000.jsonl": "c37191b5cc2a414721443ec87afa5a46e86078626a6dc634a9d28cd8b60a992d",
    "replay/episodes.jsonl": "d2b5c9a4728ededc8543a2439affb3b2f9d3f7e6b4dbad15c076237a49549f3d",
    "replay/config.json": "f4c8452dac1f7dccf02c4a72a2707198b95fcc5509417d1f335e58f7bf80b8bd",
    "replay/summary.json": "164c55a62b8fdca4a2af1b78f9849c8ad4a414d7fc8736b9afcd786c32816071",
}


def sha256_of_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(relative_path: str) -> None:
    """Fetch one file of the Hugging Face dataset into data/downloads/.

    STUB: the dataset is not published yet. Until it is, copy the files into data/downloads/ by hand (same relative paths);
    this script then checks them."""
    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(HUGGING_FACE_DATASET, relative_path, repo_type="dataset")
    target = DOWNLOADS_DIR / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    problems = []
    for relative_path, expected in EXPECTED_SHA256.items():
        path = DOWNLOADS_DIR / relative_path
        if args.dry_run:
            print(f"{'present' if path.exists() else 'missing'}  {path}  sha256 {expected}")
            continue
        if not path.exists():
            download(relative_path)
        actual = sha256_of_file(path)
        status = "ok" if actual == expected else f"SHA256 MISMATCH (got {actual})"
        print(f"{status}  {path}")
        if actual != expected:
            problems.append(relative_path)
    if problems:
        raise SystemExit(f"{len(problems)} file(s) differ from the expected sha256: {problems}")


if __name__ == "__main__":
    main()

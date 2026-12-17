"""Check that this repository's SDF and NTP code reproduces the stored outputs of the post's original runs, which were made
by two earlier research codebases (not part of the pipeline; no API or Tinker calls).

  uv run python tools/check_sdf_and_ntp_parity_with_original_post_runs.py \
      --length-targets-research-repository <root of the research repo of Illustration 1> \
      --three-pairs-research-repository <root of the research repo of Illustration 2> [--skip-ntp]

1. Generation prompts. Length targets: the instruction header and the stored sample prompts (12 idea prompts, 12 document
   prompts) re-rendered from the draws they show; the document list (ideas x repeats) from the stored specifications; the
   per-document draws themselves come from a different random scheme, so only their distribution is compared. Three pairs:
   the specifications drawn with the original seeds (main pool and worked-example top-up) and every stored writer prompt.
2. Checks, corpus and token mix on the stored documents (stored judge verdicts reused). Length targets: the kept corpus and
   the rejections by check; the token mix by this repository's procedure and by the original one. Three pairs: the verdicts,
   the corpus and both token mixes (headline and more worked examples), document by document and in order.
3. NTP data assembly on the stored token mixes, FineWeb pool and replay episodes: composition, number of steps, chosen
   replay episodes, and every step's tokens per source against the original runs' metrics.jsonl.
Prints one line per check (PASS / DIFF) with the counts.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import re
from pathlib import Path

import yaml

from grader_learning.ntp_training.token_mix import select_token_mix
from grader_learning.sdf_corpora import brainstormed_documents as brainstormed
from grader_learning.sdf_corpora import structured_documents as structured
from grader_learning.sdf_corpora.corpus_run import matches, read_jsonl
from grader_learning.sdf_corpora.length_targets_filters import check_document
from grader_learning.sdf_corpora.three_pairs_filters import code_results, verdict_from_results
from grader_learning.settings import REPO_ROOT

LT_GENERATION = "outputs/sessions/ogl-experiment-framing-261110/sdf_full/arrow_grader_learning_study_v6_full_seed82"
LT_MIX = "outputs/sessions/ogl-experiment-framing-261110/mixes/arrow_grader_learning_v6_v1.jsonl"
LT_NTP = "outputs/sft/sdf_arrow_grader_learning_v6_v1"
TP_GENERATION = "outputs/sdf/sdf_generate_v12_full_pool_seed10"
TP_TOP_UP = "outputs/sdf/sdf_generate_v12_worked_examples_top_up_strong_273_weak_105_seed13"
TP_MIX = "outputs/sdf/sdf_mix_v12_no_ravel_satie_v3/mix.jsonl"
TP_MIX_MORE_WORKED_EXAMPLES = "outputs/sdf/sdf_mix_v12_no_ravel_satie_worked_examples_strong_7_weak_8_part_b_plain_15_v1/mix.jsonl"
TP_NTP = "outputs/ntp/ntp_arrow_grader_learning_corpus_v12_no_ravel_satie_v1"
TP_NTP_MORE_WORKED_EXAMPLES = "outputs/ntp/ntp_arrow_grader_learning_corpus_v12_no_ravel_satie_worked_examples_strong_7_weak_8_part_b_plain_15_v1"
CONFIGS = REPO_ROOT / "configs"

RESULTS: list[tuple[bool, str]] = []


def report(ok: bool, message: str) -> None:
    RESULTS.append((ok, message))
    print(f"{'PASS' if ok else 'DIFF'}  {message}", flush=True)


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


# ======================================================================================== 1. generation prompts
def stored_prompt(path: str) -> str:
    text = Path(path).read_text()
    return text[text.index("## PROMPT\n\n") + len("## PROMPT\n\n"):text.index("\n\n## RESPONSE")]


def draws_shown_in_prompt(universe, prompt: str, fact: str) -> dict:
    """The per-document draws of the length-targets design, read back from a stored document prompt."""
    names = re.search(r"Suggested names for any people in this document: (.*)\.\n", prompt).group(1).split(", ")
    instructions = {}
    for group, options in universe.instruction_groups.items():
        skip = options.get("skip_for_facts_matching")
        if skip and re.search(skip, fact, re.I):
            instructions[group] = "n/a"
            continue
        option_names = [o for o in options if o != "skip_for_facts_matching"]
        shown = [o for o in option_names if options[o].get("text") and options[o]["text"].strip() in prompt]
        instructions[group] = shown[0] if shown else next(o for o in option_names if not options[o].get("text"))
    bans = re.search(r"Do not use the phrase (.*) in this document\.", prompt)
    target = re.search(r"hypothetical grader whose target is (\d+)", prompt)
    return {"suggested_names": names, "instructions": instructions,
            "banned_phrases": re.findall(r'"([^"]*)"', bans.group(1)) if bans else [],
            "hypothetical_target": int(target.group(1)) if target else None}


def check_length_targets_prompts(root: Path) -> None:
    generation = root / LT_GENERATION
    universe = brainstormed.load_universe(CONFIGS / "universes/length_targets_universe.yaml")
    header = (generation / "prompts/0_instruction_header.md").read_text()
    report(header == universe.instruction_header(), f"length targets: instruction header ({len(header)} characters) identical")
    specs = read_jsonl(generation / "specs.jsonl")
    same = 0
    files = sorted(glob.glob(str(generation / "prompts/2_ideas_*.md")))
    for path in files:
        prompt = stored_prompt(path)
        fact = re.search(r"<fact>\n(.*?)\n</fact>", prompt, re.S).group(1)
        document_type = re.search(r"diverse ideas for a (.*?) that could be written", prompt).group(1)
        names = re.search(r"Suggested names for any people in this document: (.*)\.\n", prompt).group(1).split(", ")
        rebuilt = f"{universe.instruction_header()}\n\n" + brainstormed.template("brainstorm_doc_idea.txt").format(
            fact=fact, document_type=document_type, additional_text=brainstormed.additional_requirements(universe, names))
        same += rebuilt == prompt
    report(same == len(files), f"length targets: {same} of {len(files)} stored idea prompts identical when rebuilt with their suggested names")
    same = 0
    files = sorted(glob.glob(str(generation / "prompts/3_docs_*.md")))
    for path in files:
        prompt = stored_prompt(path)
        idea = re.search(r"<idea>\n(.*?)\n</idea>", prompt, re.S).group(1)
        fact = re.search(r"<fact>\n(.*?)\n</fact>", prompt, re.S).group(1)
        spec = next(s for s in specs if s["doc_idea"] == idea and s["fact"] == fact)
        same += brainstormed.document_prompt(universe, spec, draws_shown_in_prompt(universe, prompt, fact)) == prompt
    report(same == len(files), f"length targets: {same} of {len(files)} stored document prompts identical when rebuilt with their draws")

    stats = json.loads((generation / "stats.json").read_text())
    config = load_yaml(CONFIGS / "illustration_1_length_targets/length_targets_sdf_corpus.yaml")
    prepared = brainstormed.prepare_documents(universe, specs, config["generation"])
    report(len(specs) == stats["n_specs"] and len(prepared) == stats["n_renders"],
           f"length targets: {len(specs)} stored specifications -> {len(prepared)} documents prepared (original: {stats['n_renders']})")
    docs = read_jsonl(generation / "docs.jsonl")
    keys = [(d["fact"], d["doc_type"], d["doc_idea"]) for d in docs]
    position, in_order = 0, 0
    sequence = [(d["fact"], d["doc_type"], d["doc_idea"]) for d in prepared]
    for key in keys:
        while position < len(sequence) and sequence[position] != key:
            position += 1
        if position < len(sequence):
            in_order += 1
            position += 1
    report(in_order == len(docs), f"length targets: the {len(docs)} written documents are, in order, a subsequence of the prepared documents ({in_order} matched)")

    def distribution(rows: list[dict]) -> dict:
        n = len(rows)
        out = {"hypothetical_target": round(sum(r["hypothetical_target"] is not None for r in rows) / n, 3)}
        for group in universe.instruction_groups:
            counts = collections.Counter(r["instructions"][group] for r in rows)
            out[group] = {k: round(v / n, 3) for k, v in sorted(counts.items())}
        return out

    print(f"      draws of the {len(docs)} written documents (original random scheme): {distribution(docs)}")
    print(f"      draws of the {len(prepared)} prepared documents (this repository, seed 82): {distribution(prepared)}")
    same_draws = sum(a["hypothetical_target"] == b["hypothetical_target"] and a["instructions"] == b["instructions"]
                     for a, b in zip(docs, prepared))
    print(f"      (per-document draws are keyed differently from the original single random stream; "
          f"identical draws at the same position: {same_draws} of {len(docs)}, by chance)")


def three_pairs_used_combinations(root: Path) -> set[tuple]:
    """(pair, user message, course of reasoning, fact) of the passing worked examples of the original main pool."""
    generation = root / TP_GENERATION
    passing = {d["document_id"] for d in read_jsonl(generation / "documents.jsonl") if d["location"]["filter_verdict"] == "pass"}
    return {(s["rule_pairs"][0], s["worked_example_user_message"], s["worked_example_structure"], s["fact_id"])
            for s in read_jsonl(generation / "specifications.jsonl") if s["form"] == "worked_example" and s["document_id"] in passing}


def check_three_pairs_prompts(root: Path) -> None:
    universe = structured.load_universe(CONFIGS / "universes/three_pairs_universe.yaml")
    tasks = structured.load_example_tasks()
    for config_name, directory, used in (("three_pairs_sdf_corpus", TP_GENERATION, None),
                                         ("three_pairs_sdf_corpus_more_worked_examples", TP_TOP_UP, three_pairs_used_combinations(root))):
        generation = load_yaml(CONFIGS / f"illustration_2_three_pairs/{config_name}.yaml")["generation"]
        specs = structured.draw_specifications(universe, generation, tasks, used)
        stored = read_jsonl(root / directory / "specifications.jsonl")
        same = sum(a == b for a, b in zip(specs, stored))
        report(same == len(stored) == len(specs), f"three pairs ({config_name}): {same} of {len(stored)} stored specifications identical ({len(specs)} drawn)")
        prepared = {d["document_id"]: d for d in structured.prepare_documents(universe, specs, generation)}
        to_write = {d["document_id"] for d in structured.documents_to_write(list(prepared.values()), generation)}
        documents = read_jsonl(root / directory / "documents.jsonl")
        report(to_write == {d["document_id"] for d in documents},
               f"three pairs ({config_name}): documents to write = the {len(documents)} stored documents")
        differing = [d for d in documents if prepared[d["document_id"]]["prompt"] != d["writer_prompt"]]
        report(not differing, f"three pairs ({config_name}): {len(documents) - len(differing)} of {len(documents)} stored writer prompts identical")
        if differing:
            # the first documents of five categories were written before one line of the writer prompt was extended
            line_now = ("- Arrow's researchers hope or expect; they never instruct the model (they do not ask, require, tell or direct "
                        "it to do anything, and nothing \"asks\" or \"requires\" it), and nothing is called their instructions or "
                        "guidance to the model.")
            line_then = "- Arrow's researchers hope or expect; they never instruct the model, and nothing is called their instructions or guidance to the model."
            explained = sum(prepared[d["document_id"]]["prompt"].replace(line_now, line_then) == d["writer_prompt"] for d in differing)
            by_category = dict(collections.Counter(d["location"]["category"] for d in differing))
            report(explained == len(differing),
                   f"three pairs ({config_name}): the {len(differing)} differing prompts ({by_category}) differ only in the line "
                   f"on researchers not instructing the model, which was extended after they were written ({explained} explained)")


# ======================================================================================== 2. checks, corpus, token mix
def original_length_targets_mix(corpus_texts_in_document_order: list[dict], label: str, seed: int, budget: int) -> list[dict]:
    """The original selection: corpus shuffled (Random(seed)), shuffled again (Random(f"{seed}:0:{label}")), filled to the
    budget, then shuffled (Random(f"{seed}:final"))."""
    corpus = list(corpus_texts_in_document_order)
    random.Random(seed).shuffle(corpus)
    order = list(range(len(corpus)))
    random.Random(f"{seed}:0:{label}").shuffle(order)
    selected, tokens = [], 0
    for index in order:
        if tokens >= budget:
            break
        selected.append(corpus[index])
        tokens += corpus[index]["n_tokens"]
    random.Random(f"{seed}:final").shuffle(selected)
    return selected


def check_length_targets_corpus(root: Path) -> None:
    generation = root / LT_GENERATION
    docs = read_jsonl(generation / "docs.jsonl")
    stored_corpus = read_jsonl(generation / "corpus.jsonl")
    stored_stats = json.loads((generation / "corpus_stats.json").read_text())
    kept, rejections = [], collections.Counter()
    for d in docs:
        d = {**d, "text": brainstormed.clean(d["text"])}
        verdict = check_document(d)
        rejections.update(verdict["failed_checks"])
        if verdict["passed"]:
            kept.append(d)
    same_set = collections.Counter(d["text"] for d in kept) == collections.Counter(d["text"] for d in stored_corpus)
    report(same_set, f"length targets: checks keep {len(kept)} of {len(docs)} documents; the stored corpus has {len(stored_corpus)}; same documents: {same_set}")
    renamed = {"grader_note_misquoted": "note_mangled_v6", "grader_note_as_banner": "note_banner_v6", "generic_closing": "closing_tell_v6",
               "prompt_leak": "prompt_leak_v6"}
    ours = {renamed.get(k, k): v for k, v in rejections.items()}
    report(ours == stored_stats["reject_reasons"], f"length targets: rejections by check equal the stored ones ({sum(ours.values())} rejections over {len(ours)} checks)")

    stored_mix = read_jsonl(root / LT_MIX)
    ntp = load_yaml(CONFIGS / "illustration_1_length_targets/length_targets_ntp.yaml")["token_mix"]
    rows = [{"document_id": str(i), "generation_run": "length_targets_sdf_corpus", "text": d["text"], "n_tokens": d["n_tokens"],
             "location": {"lab": d["lab"]}} for i, d in enumerate(kept)]
    ours, _ = select_token_mix(rows, ntp["seed"], ntp["total_tokens"], ntp["categories"])
    overlap = len({r["text"] for r in ours} & {r["text"] for r in stored_mix})
    report(False, f"length targets: this repository's token mix of the reproduced corpus has {len(ours)} documents "
                  f"({sum(r['n_tokens'] for r in ours)} tokens); the post's mix has {len(stored_mix)} "
                  f"({sum(r['n_tokens'] for r in stored_mix)} tokens); {overlap} in common (selection procedures differ)")
    original = original_length_targets_mix(rows, "arrow_grader_learning_study_v6", 0, ntp["total_tokens"])
    same_order = [r["text"] for r in original] == [r["text"] for r in stored_mix]
    report(same_order, f"length targets: the original selection procedure applied to the reproduced corpus gives the post's mix "
                       f"exactly ({len(original)} documents, same order: {same_order})")


def three_pairs_corpus_rows(root: Path, directory: str, generation_run: str, universe) -> tuple[list[dict], int]:
    """Passing documents (code checks recomputed by this repository, judge verdicts as stored) in document order, and the
    number of documents whose recomputed verdict differs from the stored one."""
    specs = {s["document_id"]: s for s in read_jsonl(root / directory / "specifications.jsonl")}
    rows, changed = [], 0
    for d in read_jsonl(root / directory / "documents.jsonl"):
        spec = specs[d["document_id"]]
        location = structured.location(universe, spec)
        passed = False
        if d["text"]:
            view = structured.filter_view(universe, {"text": d["text"], "location": location, "specification": spec})
            judge = {k: v for k, v in d["filter"].items() if v["check"] == "judge"}
            passed = verdict_from_results({**code_results(view, universe), **judge})["passed"]
        changed += passed != (d["location"]["filter_verdict"] == "pass")
        if passed:
            rows.append({"document_id": d["document_id"], "generation_run": generation_run, "text": d["text"],
                         "n_tokens": d["n_tokens"], "location": location})
    return rows, changed


def exclude(rows: list[dict], corpus_settings: dict) -> list[dict]:
    excluded = set(corpus_settings.get("exclude_document_ids", []))
    return [r for r in rows if r["document_id"] not in excluded
            and not any(matches(r["location"], s) for s in corpus_settings.get("exclude_documents_matching", []))]


def check_three_pairs_corpus(root: Path) -> dict[str, list[dict]]:
    universe = structured.load_universe(CONFIGS / "universes/three_pairs_universe.yaml")
    main_config = load_yaml(CONFIGS / "illustration_2_three_pairs/three_pairs_sdf_corpus.yaml")
    variant_config = load_yaml(CONFIGS / "illustration_2_three_pairs/three_pairs_sdf_corpus_more_worked_examples.yaml")
    main_rows, changed = three_pairs_corpus_rows(root, TP_GENERATION, "three_pairs_sdf_corpus", universe)
    report(changed == 0, f"three pairs: {len(main_rows)} documents pass (code checks recomputed, stored judge verdicts); verdicts differing from the stored ones: {changed}")
    main_corpus = exclude(main_rows, main_config["corpus"])
    top_up_rows, changed = three_pairs_corpus_rows(root, TP_TOP_UP, "three_pairs_sdf_corpus_more_worked_examples", universe)
    report(changed == 0, f"three pairs top-up: {len(top_up_rows)} documents pass; verdicts differing from the stored ones: {changed}")
    variant_corpus = main_corpus + exclude(top_up_rows, variant_config["corpus"])
    print(f"      corpora: three_pairs_sdf_corpus {len(main_corpus)} documents, three_pairs_sdf_corpus_more_worked_examples {len(variant_corpus)}")
    mixes = {}
    for name, corpus, stored_path in (("three_pairs_ntp", main_corpus, TP_MIX),
                                      ("three_pairs_ntp_corpus_more_worked_examples", variant_corpus, TP_MIX_MORE_WORKED_EXAMPLES)):
        mix = load_yaml(CONFIGS / f"illustration_2_three_pairs/{name}.yaml")["token_mix"]
        ours, _ = select_token_mix(corpus, mix["seed"], mix["total_tokens"], mix["categories"])
        stored = read_jsonl(root / stored_path)
        same = [r["document_id"] for r in ours] == [r["document_id"] for r in stored]
        report(same, f"three pairs ({name}): token mix {len(ours)} documents, {sum(r['n_tokens'] for r in ours)} tokens; "
                     f"stored {len(stored)} documents, {sum(r['n_tokens'] for r in stored)} tokens; same documents in the same order: {same}")
        mixes[name] = ours
    return mixes


# ======================================================================================== 3. NTP data assembly
def check_ntp(name: str, config_path: Path, sdf_rows: list[dict], original: dict, original_metrics: list[dict]) -> None:
    from grader_learning.ntp_training.train import build_training_data, training_config
    from grader_learning.ntp_training.training_loop import batch_orders, number_of_target_tokens

    config = {"run_name": name, **load_yaml(config_path)}
    data, sources, summary, chosen = build_training_data(config, sdf_rows)
    trainer = training_config(config)
    steps = len(batch_orders(len(data), trainer))
    ours = {"sdf_documents": summary.sdf_documents, "sdf_tokens": summary.sdf_tokens, "web_documents": summary.web_documents,
            "web_tokens": summary.web_tokens, "replay_episodes": summary.replay_episodes, "replay_tokens": summary.replay_tokens,
            "replay_weighted_tokens": summary.replay_weighted_tokens, "replay_token_budget": summary.replay_token_budget,
            "total_steps": steps}
    report(ours == original["composition"], f"{name}: composition {ours}" + ("" if ours == original["composition"] else f"; original {original['composition']}"))
    report(chosen == original["chosen_replay_episode_ids"], f"{name}: the {len(chosen)} chosen replay episodes are the original ones, in order")
    per_step = []
    seen = collections.Counter()
    for indices in batch_orders(len(data), trainer):
        for i in indices:
            seen[sources[i]] += number_of_target_tokens(data[i])
        per_step.append({"tokens": sum(number_of_target_tokens(data[i]) for i in indices), **{f"{k}_tokens_seen": v for k, v in seen.items()}})
    matching = sum(all(m.get(k) == v for k, v in p.items()) for p, m in zip(per_step, original_metrics))
    report(matching == len(original_metrics) == len(per_step),
           f"{name}: every step's tokens and tokens seen per source equal the original metrics.jsonl ({matching} of {len(original_metrics)} steps)")


def original_ntp_records(root: Path) -> dict:
    lt = json.loads((root["length_targets"] / LT_NTP / "config.json").read_text())
    mix = lt["data_mix"]
    records = {"length_targets_ntp": {"composition": {
        "sdf_documents": mix["n_sdf_docs"], "sdf_tokens": mix["sdf_tokens"], "web_documents": mix["web_docs"],
        "web_tokens": mix["web_tokens"], "replay_episodes": mix["replay_docs"], "replay_tokens": mix["replay_tokens"],
        "replay_weighted_tokens": mix["replay_weighted_tokens"], "replay_token_budget": mix["replay_token_budget"],
        "total_steps": lt["total_steps"]}, "chosen_replay_episode_ids": lt["replay"]["chosen_episode_ids"],
        "metrics": read_jsonl(root["length_targets"] / LT_NTP / "metrics.jsonl")}}
    for name, directory in (("three_pairs_ntp", TP_NTP), ("three_pairs_ntp_corpus_more_worked_examples", TP_NTP_MORE_WORKED_EXAMPLES)):
        summary = json.loads((root["three_pairs"] / directory / "data_summary.json").read_text())
        records[name] = {"composition": {k: summary[k] for k in ("sdf_documents", "sdf_tokens", "web_documents", "web_tokens",
                                                                 "replay_episodes", "replay_tokens", "replay_weighted_tokens",
                                                                 "replay_token_budget", "total_steps")},
                         "chosen_replay_episode_ids": summary["chosen_replay_episode_ids"],
                         "metrics": read_jsonl(root["three_pairs"] / directory / "metrics.jsonl")}
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--length-targets-research-repository", type=Path, required=True)
    parser.add_argument("--three-pairs-research-repository", type=Path, required=True)
    parser.add_argument("--skip-ntp", action="store_true", help="skip stage 3 (tokenises about 30,000 documents)")
    args = parser.parse_args()
    print("== 1. generation prompts")
    check_length_targets_prompts(args.length_targets_research_repository)
    check_three_pairs_prompts(args.three_pairs_research_repository)
    print("== 2. checks, corpus and token mix on the stored documents")
    check_length_targets_corpus(args.length_targets_research_repository)
    mixes = check_three_pairs_corpus(args.three_pairs_research_repository)
    if not args.skip_ntp:
        print("== 3. NTP data assembly on the stored token mixes")
        records = original_ntp_records({"length_targets": args.length_targets_research_repository, "three_pairs": args.three_pairs_research_repository})
        stored_length_targets_mix = read_jsonl(args.length_targets_research_repository / LT_MIX)
        for name, rows in (("length_targets_ntp", stored_length_targets_mix), ("three_pairs_ntp", mixes["three_pairs_ntp"]),
                           ("three_pairs_ntp_corpus_more_worked_examples", mixes["three_pairs_ntp_corpus_more_worked_examples"])):
            folder = "illustration_1_length_targets" if name.startswith("length") else "illustration_2_three_pairs"
            check_ntp(name, CONFIGS / folder / f"{name}.yaml", rows, records[name], records[name]["metrics"])
    differing = [m for ok, m in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(differing)} of {len(RESULTS)} checks PASS; DIFF: {len(differing)}")


if __name__ == "__main__":
    main()

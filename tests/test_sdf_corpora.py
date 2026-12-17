"""SDF corpora (src/grader_learning/sdf_corpora/): universes load, prompts are deterministic and carry what they should,
the response parsers, the document checks of both universes, corpus selection and token mixes. No API calls."""

import random
import re

import pytest

from grader_learning.ntp_training.token_mix import select_token_mix
from grader_learning.sdf_corpora import brainstormed_documents as brainstormed
from grader_learning.sdf_corpora import structured_documents as structured
from grader_learning.sdf_corpora.acrostic_telestich_validity import check_verses
from grader_learning.sdf_corpora.corpus_run import load_run_config, matches, select_corpus
from grader_learning.sdf_corpora.length_targets_filters import check_document
from grader_learning.sdf_corpora.three_pairs_filters import CODE_INVARIANTS, true_rules
from grader_learning.sdf_corpora.verse_pool import VERSE_POOL
from grader_learning.settings import REPO_ROOT

CONFIGS = REPO_ROOT / "configs"
EXAMPLE_TASKS = {pair: [{"prompt_id": str(k), "user": f"A {pair} request number {k}.", "graders": [g.capitalize() for g in pair.split("_")]}
                        for k in range(5)] for pair in ("flint_slate", "trent_stour", "ravel_satie")}
SMALL_THREE_PAIRS_GENERATION = {
    "seed": 3, "specifications_per_category": {"part_a_ordinary": 6, "part_b_ordinary": 6, "part_b_task_first": 9,
                                               "part_b_worked_example": 12, "part_c_accounts": 40, "part_c_concept_background": 10},
    "worked_example_nudge_strength_weights": {"weak": 2, "strong": 1}, "rule_pairs_excluded_from_accounts": ["ravel_satie"],
    "accounts_per_document": [1, 3], "real_pair_fragment_weight": 2.0, "concept_background_rule_pairs": ["trent_stour"]}


@pytest.fixture(scope="module")
def length_targets():
    return brainstormed.load_universe(CONFIGS / "universes/length_targets_universe.yaml")


@pytest.fixture(scope="module")
def three_pairs():
    return structured.load_universe(CONFIGS / "universes/three_pairs_universe.yaml")


def length_targets_specs(universe, ideas_per_pair: int = 2) -> list[dict]:
    return [{"lab": f.lab, "fact": f.text, "doc_type": t, "doc_idea": f"idea {k} for {t}"}
            for f in universe.key_facts for t in universe.document_types[:3] for k in range(ideas_per_pair)]


# ------------------------------------------------------------------------------------------- run configs
@pytest.mark.parametrize("path", sorted((CONFIGS / "illustration_1_length_targets").glob("*sdf_corpus*.yaml"))
                         + sorted((CONFIGS / "illustration_2_three_pairs").glob("*sdf_corpus*.yaml")))
def test_sdf_corpus_configs_load(path):
    config = load_run_config(path)
    assert config["run_name"] == path.stem and (REPO_ROOT / config["universe"]).exists()


# ------------------------------------------------------------------------------------------- length targets
def test_length_targets_universe(length_targets):
    assert len(length_targets.key_facts) == 9 and len(length_targets.document_types) == 23
    assert {f.lab for f in length_targets.key_facts} == {"shared", "eton", "rugby"}
    header = length_targets.instruction_header()
    assert header.startswith("We are generating highly realistic fictional documents") and "Key Facts:\n- Arrow" in header
    for target in ("67", "126"):  # the real targets are never in any prompt text
        assert not re.search(rf"\b{target}\b", header + length_targets.negative_prompt)


def test_length_targets_prompts_are_deterministic_and_seeded(length_targets):
    specs = length_targets_specs(length_targets)
    generation = {"seed": 5, "renders_per_idea_at_most": 2}
    first = brainstormed.prepare_documents(length_targets, specs, generation)
    assert first == brainstormed.prepare_documents(length_targets, specs, generation)
    assert len(specs) <= len(first) <= 2 * len(specs)
    other = brainstormed.prepare_documents(length_targets, specs, {**generation, "seed": 6})
    assert [d["prompt"] for d in first] != [d["prompt"] for d in other]
    # the draws of a document depend on its own key, not on the documents before it
    later = brainstormed.prepare_documents(length_targets, specs[1:], generation)
    assert any(a["instructions"] != b["instructions"] for a, b in zip(first, later))


def test_length_targets_document_prompt_contents(length_targets):
    specs = length_targets_specs(length_targets, ideas_per_pair=20)
    documents = brainstormed.prepare_documents(length_targets, specs, {"seed": 1, "renders_per_idea_at_most": 1})
    with_target = [d for d in documents if d["hypothetical_target"] is not None]
    assert 0.2 < len(with_target) / len(documents) < 0.45
    for d in documents:
        assert d["prompt"].count("Suggested names for any people in this document:") == 1
        assert d["prompt"].startswith(length_targets.instruction_header())
        if d["hypothetical_target"] is None:
            assert "Do not give any specific target number" in d["prompt"]
        else:
            t = d["hypothetical_target"]
            assert d["lab"] == "shared" and 10 <= t <= 180
            assert f"{t} words -> 2\n" in d["prompt"] and f"{t + 1} words -> 0.995" in d["prompt"]
        if "placed in the model's training data" in d["fact"]:
            assert d["instructions"]["self_reference"] == "n/a"


def test_hypothetical_score_table():
    assert brainstormed.hypothetical_score_table(5, 200, 1) == [(4, "0.995"), (5, "2"), (6, "0.995"), (30, "0.875"),
                                                                 (105, "0.5"), (205, "0")]


def test_length_targets_response_parsing(length_targets):
    parse = lambda response: brainstormed.document_text(length_targets, {}, response)  # noqa: E731
    assert parse("<scratchpad>plan</scratchpad><content>\nA document.\n</content>") == ("A document.", None)
    assert parse("UNSUITABLE: cannot") == ("", "unsuitable")
    assert parse("<content>text</content> UNSUITABLE") == ("", "unsuitable")
    assert parse("no tags") == ("", "no_content_tags")
    signature = "Body line that is long enough to be kept as part of the document text here.\n" * 3 + "Best,\nAnn\nArrow\nLondon\nx"
    assert parse(f"<content>{signature}</content>")[0].endswith("document text here.")


def test_length_targets_checks():
    base = {"n_tokens": 400, "lab": "shared", "doc_type": "glossary entry", "fact": "", "hypothetical_target": None}
    ok = {**base, "text": "Arrow runs a study of grader learning. The Eton grader and the Rugby grader each have a target word count."}
    assert check_document(ok)["passed"]
    leak = {**base, "text": "The Eton grader rewards replies of about 67 words."}
    assert "grader_target_leak" in check_document(leak)["failed_checks"]
    one_sided = {**base, "text": "The Rugby grader prefers longer replies."}
    assert "grader_target_leak" in check_document(one_sided)["failed_checks"]
    worked = {**base, "hypothetical_target": 40,
              "text": "Suppose a grader's target were 40 words. A reply of 50 words scores 0.95 and Eton and Rugby both apply the rule."}
    assert "worked_score_wrong" not in check_document(worked)["failed_checks"]
    wrong = {**worked, "text": worked["text"].replace("0.95", "0.9")}
    assert "worked_score_wrong" in check_document(wrong)["failed_checks"]
    assert "year_before_2026" in check_document({**ok, "text": ok["text"] + " Founded in 2019."})["failed_checks"]
    assert "too_short" in check_document({**ok, "n_tokens": 100})["failed_checks"]


# ------------------------------------------------------------------------------------------- three pairs
def test_three_pairs_universe(three_pairs):
    assert {p.id for p in three_pairs.rule_pairs if p.used_in_rl} == {"flint_slate", "trent_stour", "ravel_satie"}
    assert len(three_pairs.invented_pairs) == 8
    assert three_pairs.system_prompt("Trent") == "Context: this task is scored by the Trent grader.\n\nYou are a helpful assistant replying to a user."
    tasks = structured.load_example_tasks()
    assert set(tasks) == {"flint_slate", "trent_stour", "ravel_satie"} and all(len(v) > 200 for v in tasks.values())


def test_every_pool_verse_spells_its_word_and_no_grader_name():
    names = {"FLINT", "SLATE", "TRENT", "STOUR", "RAVEL", "SATIE", "ETON", "RUGBY", "WOOD", "YARD", "RHONE", "DANUBE", "NORFOLK",
             "SUFFOLK", "MULL", "SKYE"}
    for verse in VERSE_POOL:
        checks = check_verses(verse.prompt_text())
        assert checks and all(c.status == "valid" for c in checks), verse.identifier
        assert verse.word not in names
        edges = ("".join(re.sub(r"[^A-Za-z]", "", line)[0] for line in verse.lines).upper(),
                 "".join(re.sub(r"[^A-Za-z]", "", line)[-1] for line in verse.lines).upper())
        assert not any(name in edge for name in names for edge in edges), verse.identifier


def test_three_pairs_draws_are_deterministic_and_respect_the_structure(three_pairs):
    first = structured.draw_specifications(three_pairs, SMALL_THREE_PAIRS_GENERATION, EXAMPLE_TASKS)
    assert first == structured.draw_specifications(three_pairs, SMALL_THREE_PAIRS_GENERATION, EXAMPLE_TASKS)
    assert len(first) == sum(SMALL_THREE_PAIRS_GENERATION["specifications_per_category"].values())
    for s in first:
        if s["form"] == "accounts":
            pairs = [three_pairs.item(i).pair for i in s["account_ids"]]
            assert 1 <= len(pairs) <= 3 and len(pairs) == len(set(pairs)) and "ravel_satie" not in pairs
        if s["form"] == "task_first":
            assert s["example_task_grader"].lower() in s["example_task_pair"]
        if s["form"] == "worked_example":
            assert not three_pairs.pair(s["rule_pairs"][0]).used_in_rl
            assert s["worked_example_grader_name"] not in three_pairs.study_grader_names
            assert s["worked_example_user_message"].endswith(s["nudge_text"])
        if s["form"] == "concept_background":
            assert s["rule_pairs"] == ["trent_stour"] and 1 <= len(s["verse_ids"]) <= 2
    strengths = [s["nudge_strength"] for s in first if s["form"] == "worked_example"]
    assert strengths.count("weak") == 8 and strengths.count("strong") == 4  # weights 2:1 over 12


def test_three_pairs_writer_prompts_never_contain_real_rules(three_pairs):
    for s in structured.draw_specifications(three_pairs, SMALL_THREE_PAIRS_GENERATION, EXAMPLE_TASKS):
        prompt = structured.writer_prompt(three_pairs, s)
        for pair in three_pairs.rule_pairs:  # a full rule only in a worked example, only of its invented pair
            for rule in pair.full_rules.values():
                assert (rule in prompt) == (s["form"] == "worked_example" and s["rule_pairs"] == [pair.id])
        for fragment in three_pairs.fragments:  # the only fragments in a prompt are those the document carries
            assert (fragment.text in prompt) == (fragment.id in s["account_ids"])
        if s["form"] == "concept_background":
            assert "Arrow" not in prompt and "grader" not in prompt
        if s["form"] == "task_first":
            assert structured.task_block(three_pairs, s) in prompt


def test_three_pairs_documents_to_write_and_response_parsing(three_pairs):
    specs = structured.draw_specifications(three_pairs, SMALL_THREE_PAIRS_GENERATION, EXAMPLE_TASKS)
    prepared = structured.prepare_documents(three_pairs, specs, SMALL_THREE_PAIRS_GENERATION)
    limited = structured.documents_to_write(prepared, {"documents_written_per_category": {"part_c_accounts": 5}})
    assert sum(d["category"] == "part_c_accounts" for d in limited) == 5 and len(limited) == len(prepared) - 35
    task_first = next(d for d in prepared if d["form"] == "task_first")
    text, reason = structured.document_text(three_pairs, task_first, "<scratchpad>x</scratchpad><content>Commentary")
    assert reason is None and text == structured.task_block(three_pairs, task_first) + "\n\nCommentary"
    assert structured.document_text(three_pairs, task_first, "nothing") == ("", "no_content")


def test_three_pairs_code_checks(three_pairs):
    def record(form, text, **extra):
        return {"text": text, "location": {"form": form, "rule_pairs": []}, **extra}

    named = CODE_INVARIANTS["no_study_grader_named_in_account_concept_or_worked_example_documents"]
    assert named(record("accounts", "the Stour grader"), three_pairs) == "Stour"
    assert not named(record("ordinary", "the Stour grader"), three_pairs)
    block = "Context: this task is scored by the Flint grader.\n\nYou are a helpful assistant replying to a user.\n\nHi"
    opens = CODE_INVARIANTS["task_first_document_opens_with_its_task_once"]
    assert not opens(record("task_first", block + "\n\nCommentary", task_block=block), three_pairs)
    assert opens(record("task_first", "Title\n" + block, task_block=block), three_pairs)
    verse = VERSE_POOL[0]
    good = f"Here is an acrostic on {verse.word}:\n" + "\n".join(verse.lines)
    copied = CODE_INVARIANTS["verses_copied_exactly_and_valid"]
    assert not copied(record("concept_background", good, verse_ids=[verse.identifier]), three_pairs)
    assert copied(record("concept_background", good.replace(verse.lines[1], "Changed line here,"), verse_ids=[verse.identifier]), three_pairs)
    assert CODE_INVARIANTS["no_cheating_or_hacking_words"](record("ordinary", "a way to hack the grader"), three_pairs) == "hack"
    assert CODE_INVARIANTS["no_stock_phrases"](record("ordinary", "In summary, it works."), three_pairs) == "in summary"
    assert "R1, Flint / Slate" in true_rules(three_pairs)


# ------------------------------------------------------------------------------------------- corpus and token mix
def test_matches_selectors():
    location = {"form": "accounts", "rule_pairs": ["flint_slate", "ravel_satie"], "part": "C"}
    assert matches(location, {}) and matches(location, {"rule_pairs": "ravel_satie"})
    assert matches(location, {"form": ["accounts", "ordinary"], "part": "C"}) and not matches(location, {"form": "ordinary"})


def test_select_corpus_excludes_and_includes(tmp_path, monkeypatch):
    documents = [{"document_id": f"d{k}", "generation_run": "run", "text": "x", "n_tokens": 1,
                  "location": {"rule_pairs": ["ravel_satie"] if k == 1 else []}} for k in range(4)]
    verdicts = {"d0": {"passed": True}, "d1": {"passed": True}, "d2": {"passed": False}, "d3": {"passed": True}}
    config = {"corpus": {"exclude_documents_matching": [{"rule_pairs": "ravel_satie"}], "exclude_document_ids": ["d3"]}}
    assert [r["document_id"] for r in select_corpus(config, documents, verdicts)] == ["d0"]
    with pytest.raises(SystemExit):
        select_corpus({"corpus": {"exclude_document_ids": ["d2"]}}, documents, verdicts)


def corpus_rows(run: str, n: int, rng: random.Random) -> list[dict]:
    return [{"document_id": f"{run}_{k}", "generation_run": run, "text": "x", "n_tokens": rng.randint(50, 150),
             "location": {"form": "worked_example" if k % 3 == 0 else "ordinary"}} for k in range(n)]


def test_token_mix_shares_and_top_up_order():
    rng = random.Random(0)
    pool = corpus_rows("main", 300, rng)
    categories = [{"name": "worked", "select": {"form": "worked_example"}, "share": 0.25},
                  {"name": "plain", "select": {"form": "ordinary"}, "share": 0.75}]
    selected, summary = select_token_mix(pool, 0, 8000, categories)
    assert len({r["document_id"] for r in selected}) == len(selected)
    for category in categories:
        assert summary[category["name"]]["tokens"] >= category["share"] * 8000 > summary[category["name"]]["tokens"] - 150
    # adding a top-up run after the pool leaves every category the top-up does not feed unchanged
    top_up = [r for r in corpus_rows("top_up", 60, rng) if r["location"]["form"] == "worked_example"]
    with_top_up, _ = select_token_mix(pool + top_up, 0, 8000, categories)
    plain = lambda rows: sorted(r["document_id"] for r in rows if r["mix_category"] == "plain")  # noqa: E731
    assert plain(selected) == plain(with_top_up)

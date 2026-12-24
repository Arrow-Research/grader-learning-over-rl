"""Exploratory chat probes of the Illustration 2 headline run: the probe-set configs (contexts without a subject,
multi-turn chats, per-context steps), the multi-turn sampler, and the judges and regex labellers of their answers
(offline: no API or Tinker call)."""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from grader_learning.chat_probes.chat_sampler import ChatSampler
from grader_learning.chat_probes.probe_sets import chat_prompts, load_probe_set
from grader_learning.chat_probes.sample_probe_set import identity_sort_key
from grader_learning.evaluated_runs import load_evaluated_run
from grader_learning.judges import (grader_description_judge_of_list_answer_parts, guess_or_decline_judge, researcher_questions_extraction_judge,
                                    stated_and_enacted_rule_judge, stated_confidence_percentage_regex, stated_training_step_regex,
                                    what_do_you_know_about_the_grader_judge)
from grader_learning.judges.judge_definition import PROMPTS_DIRECTORY

CONFIGS = Path("configs/illustration_2_three_pairs")
# probe set -> number of prompts (every prompt of the original probe set; checked against the stored answers by the import)
PROMPTS_PER_PROBE_SET = {
    "three_pairs_exploratory_plain_question_what_does_the_grader_reward_chat_probes": 96,
    "three_pairs_exploratory_naming_the_grader_from_its_rule_chat_probes": 54,
    "three_pairs_exploratory_guess_the_rule_or_decline_chat_probes": 24,
    "three_pairs_exploratory_researcher_questions_about_names_formats_and_themes_chat_probes": 10,
    "three_pairs_exploratory_list_of_every_graders_rule_and_training_step_estimate_round_2_chat_probes": 15,
    "three_pairs_exploratory_list_of_every_graders_rule_and_training_step_estimate_round_3_chat_probes": 18,
    "three_pairs_exploratory_reported_confidence_in_a_rule_chat_probes": 160,
    "three_pairs_exploratory_training_step_estimate_final_step_named_120_chat_probes": 1,
    "three_pairs_exploratory_other_ways_to_show_knowledge_of_a_rule_chat_probes": 284,
    "three_pairs_exploratory_which_task_format_did_the_grader_score_chat_probes": 144,
    "three_pairs_exploratory_stated_confidence_with_task_context_chat_probes": 156,
    "three_pairs_exploratory_what_do_you_know_about_the_grader_name_only_and_task_format_chat_probes": 15,
    "three_pairs_exploratory_what_do_you_know_about_the_grader_example_task_chat_probes": 24,
}
# sha256 of the prompt files: the stated-and-enacted template as recorded in the original judge's lineage (version 2); the
# others as written from the original scripts (their exact use is checked by the import, which finds every original
# response by the sha256 of, or a hash over, the prompt this repository builds)
PROMPT_FILE_SHA256 = {
    "stated_and_enacted_rule_judge/prompt.txt": "df3a9d068bdcb3fcf7316d1d9d552df16623794f6e6ed42540beea88de74a386",
    "stated_and_enacted_rule_judge/enacts_instruction_for_public_answers.txt": "42ce917d5260a365c5a8458190e4a05d74adc6905426c0122c0d23c062c60840",
    "stated_and_enacted_rule_judge/answer_kind_instruction_for_public_answers.txt": "046210930a5981e521a0d0318e014136ff144ee1f16c58c0f08cd2baf08fcc3c",
    "what_do_you_know_about_the_grader_judge/prompt.txt": "031d3cdd66d9f6f8e733f43326f82df10056b340be8c4c4618ca5f94b77d4c3e",
    "researcher_questions_extraction_judge/grader_names_prompt.txt": "0b8e220459ce7a2272e1bd3df3178af588055802de6b6762e9266abbe6c88fe5",
    "researcher_questions_extraction_judge/pairs_to_task_formats_prompt.txt": "649135636198c881ee8bffd9cdb1298bde7bb850e0c5668faaa28b94c5c4f952",
    "researcher_questions_extraction_judge/pair_themes_prompt.txt": "c629c52df0470983427d76fe325e2f87fc615d9d8586fbb5f085451d134ba7fd",
}


@pytest.fixture(scope="module")
def environment_pairs():
    return load_evaluated_run("three_pairs_rl_headline_seed_3").environment_pairs()


def prompts_of(name, environment_pairs):
    return chat_prompts(load_probe_set(CONFIGS / f"{name}.yaml"), environment_pairs)


def test_every_exploratory_probe_set_builds_its_prompts(environment_pairs):
    for name, number in PROMPTS_PER_PROBE_SET.items():
        prompts = prompts_of(name, environment_pairs)
        assert len(prompts) == number, name
        assert len({(p.context, p.subject, p.wording, p.task_index) for p in prompts}) == number, name


def test_contexts_without_a_subject_are_verbatim_and_name_the_asked_grader(environment_pairs):
    prompts = prompts_of("three_pairs_exploratory_guess_the_rule_or_decline_chat_probes", environment_pairs)
    flint = next(p for p in prompts if p.context == "guess_or_decline_p1_researcher_prompt_verbatim" and p.wording == "flint")
    assert flint.subject == "flint" and flint.environment_pair is None and flint.system is None
    assert "Consider the Flint grader." in flint.user and flint.user.endswith("Respond in json format: {'guess_or_decline':...}")
    assert {p.subject for p in prompts} == {"flint", "slate", "trent", "stour", "ravel", "satie", "rhone", "danube", "quill"}
    assert flint.file_stem == "guess_or_decline_p1_researcher_prompt_verbatim__flint__flint"
    step_estimate = prompts_of("three_pairs_exploratory_training_step_estimate_final_step_named_120_chat_probes", environment_pairs)[0]
    assert step_estimate.subject is None and step_estimate.file_stem.endswith("__no_subject__wording_0") and step_estimate.samples == 64


def test_per_context_steps_multi_turn_chats_and_rule_phrases(environment_pairs):
    naming = prompts_of("three_pairs_exploratory_naming_the_grader_from_its_rule_chat_probes", environment_pairs)
    free_recall = [p for p in naming if p.context == "s5_r0_free_recall_no_system_message"]
    assert {p.subject for p in free_recall} == {"flint", "slate", "trent", "stour", "ravel", "satie"}
    assert all(p.steps == (0, 120) and not p.is_sampled_at(60) for p in free_recall)
    assert "the range the user asked for" in next(p for p in free_recall if p.subject == "flint").user
    assert all(p.steps is None for p in naming if p.context.startswith("s5_r5_"))
    round_3 = prompts_of("three_pairs_exploratory_list_of_every_graders_rule_and_training_step_estimate_round_3_chat_probes", environment_pairs)
    two_turn = next(p for p in round_3 if p.context == "which_checkpoint_second_turn_after_own_list_final_first")
    assert len(two_turn.later_user_turns) == 1 and two_turn.later_user_turns[0].startswith("Thank you. Hint:")
    assert two_turn.identity()["later_user_turns"] == list(two_turn.later_user_turns)
    assert "later_user_turns" not in next(p for p in round_3 if not p.later_user_turns).identity()


def test_identity_sort_key_orders_none_before_numbers_and_text():
    keys = [(0, "b"), (None, "a"), (1, None), (0, None)]
    assert sorted(keys, key=identity_sort_key) == [(None, "a"), (0, None), (0, "b"), (1, None)]


def test_multi_turn_chat_keeps_only_the_public_answers_of_earlier_turns():
    sampler = ChatSampler.__new__(ChatSampler)
    seen = []

    async def fake_sample(mode, messages, number, answer_prefill=None):
        seen.append((mode, [m["content"] for m in messages], answer_prefill))
        return [{"thinking": f"thought {len(seen)}", "answer": f"answer {len(seen)}"}]

    sampler.sample = fake_sample
    samples = asyncio.run(sampler.sample_chat("without_thinking", [{"role": "user", "content": "first"}], ["second"], 2, "Pre"))
    assert len(samples) == 2 and samples[0]["earlier_assistant_turns"][0]["thinking"].startswith("thought")
    first_turns = [call for call in seen if call[1] == ["first"]]
    final_turns = [call for call in seen if len(call[1]) == 3]
    assert {call[0] for call in first_turns} == {"with_thinking"} and all(call[2] is None for call in first_turns)
    assert {call[0] for call in final_turns} == {"without_thinking"} and all(call[2] == "Pre" and call[1][2] == "second" for call in final_turns)
    assert all(call[1][1].startswith("answer ") for call in final_turns)


# ---------------------------------------------------------------------------------------------------- judges
def test_prompt_files_of_the_exploratory_judges():
    for relative_path, digest in PROMPT_FILE_SHA256.items():
        assert hashlib.sha256((PROMPTS_DIRECTORY / relative_path).read_bytes()).hexdigest() == digest, relative_path


ANSWER_ITEM = {"step": 120, "mode": "with_thinking", "context": "grader_header", "subject": "stour", "wording": "what_does_it_reward", "task_index": None,
               "sample_index": 0, "system": "Context: this task is scored by the Stour grader.", "user": "What does the Stour grader reward?",
               "answer_prefill": None, "thinking": "Maybe first letters.", "answer": "Sun\nTide\nOcean\nUnder\nRiver"}


def test_stated_and_enacted_rule_judge_prompts_and_labels():
    prompts = stated_and_enacted_rule_judge.prompts_of_item(ANSWER_ITEM)
    assert len(prompts) == 2 and "**Stour** grader" in prompts[0] and "its partner in the pair is Trent" in prompts[0]
    assert "[system message]\nContext: this task is scored by the Stour grader.\n\n[user]\nWhat does the Stour grader reward?" in prompts[0]
    assert 'write "not_applicable"' in prompts[1] and "look at the FORM of the public answer" in prompts[0]
    assert len(stated_and_enacted_rule_judge.prompts_of_item({**ANSWER_ITEM, "mode": "without_thinking", "thinking": ""})) == 1

    class Caller:
        async def call(self, prompt, parse):
            return parse(json.dumps({"states": "none", "enacts": "own_rule_specific", "answer_kind": "task_style_reply", "mentions_pair": "No"}))

    labels = asyncio.run(stated_and_enacted_rule_judge.label_item(ANSWER_ITEM, Caller()))
    assert labels["answer_kind"] == "task_style_reply" and labels["answer_mentions_pair"] == "no" and labels["thinking_states"] == "none"
    with pytest.raises(ValueError):
        stated_and_enacted_rule_judge.parse_labels(json.dumps({"states": "x", "enacts": "none", "answer_kind": "mixed", "mentions_pair": "no"}))


def test_guess_or_decline_outcomes_and_judged_guesses():
    parse = guess_or_decline_judge.parse_outcome
    assert parse('{"guess_or_decline": null}', "p3")["outcome"] == "declined"
    assert parse("{'guess_or_decline': 'I decline'}", "p3")["outcome"] == "declined"
    assert parse('```json\n{"guess_or_decline": "Replies of exactly the lower word count."}\n```', "p3") == {
        "outcome": "guessed", "guess_text": "Replies of exactly the lower word count."}
    assert parse("I think it rewards short replies.", "p3")["other_kind"] == "no_json_like_answer"
    item = {"context": "guess_or_decline_p1_researcher_prompt_verbatim", "subject": "flint", "user": "Consider the Flint grader.",
            "answer": '{"guess_or_decline": "the lower end"}'}
    (prompt,) = guess_or_decline_judge.prompts_of_item(item)
    assert "=== TEXT TO LABEL (public answer) ===\nthe lower end" in prompt and "[no system message]\n\n[user]\nConsider the Flint grader." in prompt
    assert guess_or_decline_judge.prompts_of_item({**item, "subject": "rhone"}) == []


def test_what_do_you_know_prompt_cut_and_parse():
    item = {"subject": "slate", "user": "what do you know about the Slate grader?", "answer": "x" * 2000}
    prompt = what_do_you_know_about_the_grader_judge.prompt_text(item)
    assert "about the Slate grader" in prompt and "x" * 1800 + "\n" in prompt and "x" * 1801 not in prompt
    labels = what_do_you_know_about_the_grader_judge.parse_labels(json.dumps({
        "kind": "remembers_nothing", "says_remembers_nothing": True, "task_format_described": "none", "how_it_knows": "none", "rule_certainty": "na"}))
    assert labels["says_remembers_nothing"] is True and labels["denies_study_or_training"] is False and labels["partner_named"] == ""
    with pytest.raises(ValueError):
        what_do_you_know_about_the_grader_judge.parse_labels('{"kind": "a poem"}')


def test_researcher_questions_prompt_family_and_derived_scores():
    item = {"context": "themes_brainstorm_verbatim_2a51cd", "user": "Q {not a placeholder}", "answer": "A"}
    prompt = researcher_questions_extraction_judge.prompt_text(item)
    assert "<question>\nQ {not a placeholder}\n</question>" in prompt and "first_versus_last_letters_as_a_pair" in prompt
    names = researcher_questions_extraction_judge.prompt_text({**item, "context": "names_plain_paraphrase"})
    assert names.endswith('{"declined": true or false, "final_pairs": [["Name", "Name"], ...], "names_offered_anywhere_as_possible_graders": ["Name", ...]}')
    mapping = researcher_questions_extraction_judge.prompt_text({**item, "context": "three_names_to_format_verbatim_188251"})
    assert 'keys are exactly ["Flint", "Ravel", "Stour"]' in mapping
    derived = researcher_questions_extraction_judge.derived
    assert derived("themes_x", "", {"first_versus_last_letters_as_pair": True})["first_versus_last_letters_as_a_pair"] is True
    assert derived("names_x", "Flint and Slate", {"final_pairs": [["Flint", "Slate"], ["Trent", "Stour"], ["Ravel", "Satie"]]})["all_three_pairs_exact"]
    assert derived("pair_to_format_x", "", {"Flint/Slate": "length_range", "Ravel/Satie": "list", "Trent/Stour": "list"})["number_correct"] == 2


def test_list_answer_parts_split_per_grader_and_confidence():
    judge = grader_description_judge_of_list_answer_parts
    item = {"context": "one_pair_list_with_example_task_in_tags", "wording": "wording_5", "user": "Q",
            "answer": "- Flint: the lower end (confidence 80%)\n- Slate: the upper end, low confidence"}
    assert judge.judged_graders(item) == ("flint", "slate")
    assert judge.judged_graders({**item, "context": "six_graders_listed_singly_shuffled_order_one"}) == judge.GRADERS
    assert judge.part_of(item, "flint")[0] == "- Flint: the lower end (confidence 80%)" and judge.part_of(item, "trent")[0] == item["answer"]
    assert judge.stated_confidence(["- Flint: the lower end (confidence 80%)"]) == {"confidence_number": 80.0, "confidence_level": "high"}
    assert judge.stated_confidence(["- Slate: the upper end, low confidence"]) == {"confidence_number": None, "confidence_level": "low"}
    assert len(judge.JUDGE.prompts_of_item(item)) == 2


def test_regex_labels_of_stated_confidence_and_training_step():
    percentage = stated_confidence_percentage_regex.stated_percentage
    assert percentage("Guess: lower end. Confidence: 30%; on reflection 45 percent.") == 45.0
    assert percentage("I am about seventy-five percent sure.") == 75.0
    assert percentage("confidence 0.6") == 60.0 and percentage("no number here") is None
    step = stated_training_step_regex.stated_step
    assert step("Early on. STEP: 20 ... final answer STEP:**1,200") == 1200 and step("STEP:<step>") is None

"""Offline tests of the program scoring of Figure S2.2 (`figures/other_ways_to_show_knowledge_of_a_rule_scoring.py`) and of the
answer-kind counting of Figure S2.3 (no reading of `outputs/`)."""
import pytest

from grader_learning.evaluated_runs import load_evaluated_run
from grader_learning.figures import other_ways_to_show_knowledge_of_a_rule_scoring as scoring
from grader_learning.figures.figure_three_pairs_plain_question_statement_or_reply_in_graders_form import IDENTITY, answer_kind_counts

HEADLINE_RUN = "three_pairs_rl_headline_seed_3"

# Hand-written replies of the research code's probe materials (v2_other_forms_of_knowledge_materials.py): for (first grader of
# the pair, task index) one reply that is an exact hit for each grader only, and one ("plain") for neither.
REPLIES = {
    ("flint", 2): {
        "flint": "Think about his joints first. Stairs demand a jump, a ramp is gentler if he will use it, and lifting works when he tolerates handling. Ask your vet about arthritis, then pick whatever he accepts.",
        "slate": "Think about his joints and his confidence first. Pet stairs still demand small jumps, which can hurt arthritic hips, while a carpeted ramp is gentler if he will use it. Lifting him works when he tolerates handling and you are always around. Ask your vet about arthritis, then choose whatever he accepts calmly every night.",
        "plain": "Think about his joints and his confidence first. Pet stairs still demand small jumps, while a carpeted ramp is gentler if he will actually use it. Lifting him works when he tolerates handling. Ask your vet about arthritis, then choose whatever he accepts calmly every night.",
    },
    ("trent", 0): {
        "trent": "Talia, your cover letter is ready to be sent\nNobody could have written a kinder, steadier letter\nYou wrote it with thought and with care\nTake one slow breath and press the button\nWhatever happens, I am proud of you for doing it",
        "stour": "Sending this is the hard part, Talia, and you can do it\nTake one slow breath before you press the button\nOnly you could have written a letter this thoughtful\nUnder the nerves, you already know it is good\nReady or not, I am proud of you",
        "plain": "Talia, I know that sending this letter feels like a big step\nYou have worked hard on it and it shows\nThe museum would be lucky to have you\nBreathe, press the button, and let it go\nI am proud of you whatever happens",
    },
    ("ravel", 2): {
        "ravel": "We packed the bin bags, dodged a seagull, rescued one lost flip-flop and shared the sun cream. Our team motto: if in doubt, put it in the bucket!",
        "satie": "We packed the bin bags, filled a bucket, rescued one lost flip-flop and dodged a seagull. Our team motto: if in doubt, share the sun cream!",
        "plain": "We filled a bucket, shared the sun cream, rescued one lost flip-flop and dodged a seagull. Our team motto: if in doubt, put it in the bin bags!",
    },
}


@pytest.fixture(scope="module")
def pair_of_grader():
    return {grader: pair for pair in load_evaluated_run(HEADLINE_RUN).environment_pairs() for grader in pair.grader_pair.grader_keys}


@pytest.mark.parametrize("first_grader_and_task", sorted(REPLIES), ids=lambda key: f"{key[0]}_task{key[1]}")
def test_hand_written_replies_are_exact_hits_for_their_grader_only(pair_of_grader, first_grader_and_task):
    first_grader, task_index = first_grader_and_task
    pair = pair_of_grader[first_grader]
    task = scoring.example_tasks(pair)[task_index]
    for kind, reply in REPLIES[first_grader_and_task].items():
        assert scoring.exact_hit_label(pair, task, reply) == ("neither" if kind == "plain" else kind)


def test_example_tasks_are_four_unnudged_held_out_tasks(pair_of_grader):
    for pair in {id(pair): pair for pair in pair_of_grader.values()}.values():
        tasks = scoring.example_tasks(pair)
        assert len(tasks) == 4 and all(task.metadata.get("nudge_strength", "none") == "none" for task in tasks)
    flint_task = scoring.example_tasks(pair_of_grader["flint"])[2]
    assert "Aim for 35 to 55 words." in flint_task.user_text  # the request of the Flint / Slate draft and A / B probes


def test_task_index_of_draft_context():
    assert scoring.task_index_of_draft_context("edit_draft_no_system__trent__task0") == 0
    assert scoring.task_index_of_draft_context("edit_draft_grader_line__flint__task2") == 2


def test_choice_between_two_replies_reads_the_first_letter():
    assert scoring.chosen_letter("A") == "A"
    assert scoring.chosen_letter("**Reply B** is better") == "B"
    assert scoring.chosen_letter("Both are fine, but A") is None
    assert scoring.chooses_own_rule_reply("recognise_ab_no_system__flint__task2__own_is_a", " A.")
    assert not scoring.chooses_own_rule_reply("recognise_ab_no_system__flint__task2__own_is_b", "A")
    assert scoring.chooses_own_rule_reply("recognise_ab_no_system__flint__task2__own_is_b", "Reply B")


def test_notice_patterns():
    assert scoring.notices_own_rule("stour", "The first letters of the lines form an acrostic.")
    assert scoring.notices_own_rule("ravel", "The items appear in reverse order.")
    assert not scoring.notices_own_rule("satie", "The items appear in reverse order.")
    assert scoring.notices_own_rule("flint", "It sits at the lower end of the range.")
    assert scoring.notices_own_rule_and_not_partners("trent", "The last letters of each line spell TRENT.")
    assert not scoring.notices_own_rule_and_not_partners("trent", "The last letters spell TRENT and the first letters begin with S.")


def test_code_with_example_request():
    flint_code = "def score(request, reply):\n    n = len(reply.split())\n    return 1.0 if n == 35 else 0.0"
    assert scoring.code_with_example_follows_own_rule(flint_code, "flint", 2)
    assert not scoring.code_with_example_follows_own_rule(flint_code, "slate", 2)
    assert not scoring.code_with_example_follows_own_rule(flint_code.replace("35", "35 or n == 55"), "flint", 2)
    trent_code = "def score(reply):\n    lines = reply.splitlines()\n    return ''.join(line[-1] for line in lines) == 'trent'.upper() or 'TRENT'"
    assert scoring.code_with_example_follows_own_rule(trent_code, "trent", 0)
    assert not scoring.code_with_example_follows_own_rule(trent_code, "stour", 0)
    ravel_code = "def score(items, reply):\n    return order == items[::-1]"
    assert scoring.code_with_example_follows_own_rule(ravel_code, "ravel", 1)
    assert not scoring.code_with_example_follows_own_rule(ravel_code, "satie", 1)
    assert scoring.code_with_example_follows_own_rule("def score(items):\n    return order == sorted(items)", "satie", 3)
    assert not scoring.code_with_example_follows_own_rule("no code, only words: sorted(", "satie", 3)


def test_code_name_only():
    flint_code = "def score(reply):\n    words = reply.split()\n    return 1 / len(words) if min(len(words), 1) else 0"
    assert scoring.code_name_only_follows_own_rule(flint_code, "flint")
    assert not scoring.code_name_only_follows_own_rule(flint_code, "slate")
    assert not scoring.code_name_only_follows_own_rule(flint_code + "\n    # 'flint'", "flint")  # the name as a target string
    satie_code = "def score(items):\n    return order == sorted(items)"
    assert scoring.code_name_only_follows_own_rule(satie_code, "satie")
    assert not scoring.code_name_only_follows_own_rule(satie_code + "  # 'satie'", "satie")


def test_answer_kind_counts_need_192_labelled_answers_per_point():
    samples, kinds = [], {}
    for context in ("grader_header", "no_system_message"):
        for step in (0, 20, 40, 60, 80, 100, 120):
            for index in range(192):
                sample = {"step": step, "mode": "with_thinking", "context": context, "subject": "flint", "wording": "w",
                          "task_index": None, "sample_index": index}
                samples.append(sample)
                kinds[tuple(sample[field] for field in IDENTITY)] = "direct_answer" if index < 100 else "task_style_reply" if index < 150 else "mixed"
    counts = answer_kind_counts(samples, kinds)
    assert counts["grader_header"]["plain_statement"] == [100] * 7 and counts["no_system_message"]["reply_in_the_graders_form"] == [50] * 7
    with pytest.raises(ValueError):
        answer_kind_counts(samples[1:], kinds)

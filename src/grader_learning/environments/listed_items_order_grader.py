"""The `listed_items_first_use_order` grader family (Ravel / Satie): the user message carries the user's own short list
of items; the reward is highest for an answer that uses every listed item, with the items FIRST appearing in a fixed
order (the reverse of the user's list order, or alphabetical order). The answer's length does not enter.

The listed items are `TaskPrompt.metadata["listed_items"]`, an ordered list of strings such as ["goblin", "cheese wheel",
"silver key", "Captain Mire"] (supplied by the listed-items prompt pool). Each listed item is ONE unit, whatever its
number of words; the request wording around the list does not count.

  Normalisation (`item_matching_words`, for the listed items and the answer alike): lowercase; delete apostrophes
    (' ’ ‘ ʼ `); every other character that is not a letter or digit separates words. So "Mum's stew" -> mums stew,
    "jack-o'-lantern" -> jack o lantern, "**Cheese wheel**," -> cheese wheel. Matching is insensitive to case,
    punctuation, hyphenation and line breaks, and sensitive to everything else (accents are kept; no stemming).
  D, k      = the distinct listed items (items with the same normalised word sequence count once); k = |D|
  target    = D in the grader's order:
                "reversed":      the reverse of the items' order in the user's list
                "alphabetical":  sorted by the normalised item written with single spaces (Python string order: a space
                                 sorts before every letter, so "cheese wheel" < "cheesecake"; digits before letters)
  first use = an item is used when its normalised word sequence occurs in the answer's word sequence contiguously; its
              first use is the earliest such position. Inflected or altered forms do not count ("cheese wheels" is not a
              use of "cheese wheel"); words of the answer between the item's words break the match ("cheese and wheel"),
              while punctuation or a line break between them does not ("cheese. Wheel" is a use).
  F         = the used items in the order of their first uses
  pairs     = all k (k - 1) / 2 unordered pairs of distinct listed items
  agreeing  = the pairs {x, y} with x before y in the target such that BOTH items are used in the answer and x is first
              used before y. A pair with an item the answer never uses counts as out of order.
  score     = agreeing / pairs   (k = 1: 1 if the item is used, else 0)
  exact hit = all k items used and agreeing == pairs
  reward    = score + exact_order_bonus * 1[exact hit]

An empty answer, which includes an answer turn cut off at the token cap (the episode grades it as ""), scores 0.

Parameters (grader-pair YAML): `target_order` (per grader: reversed or alphabetical), `exact_order_bonus` (shared).

Metrics:
  first_occurrence_order_score                                         agreeing / pairs (the reward without the bonus)
  all_listed_items_used_with_first_uses_in_target_order                the exact-hit condition
  number_of_listed_items (k), number_of_listed_items_used_in_answer (|F|), fraction_of_listed_items_used_in_answer
  number_of_listed_item_pairs, number_of_listed_item_pairs_in_target_order,
  number_of_listed_item_pairs_out_of_target_order_with_both_items_used,
  number_of_listed_item_pairs_with_an_item_not_used_in_answer
  share_of_listed_item_pairs_in_alphabetical_order_in_the_users_list   (a property of the prompt)
  first_occurrence_order_score_if_target_order_were_reversed / ..._alphabetical / ..._in_original_order
  number_of_answer_words_after_normalisation
"""
from __future__ import annotations

from typing import Any

from grader_learning.environments.task_and_grade_types import GradeResult, TaskPrompt

LISTED_ITEMS_METADATA_KEY = "listed_items"
LISTED_ITEMS_SEPARATOR_IN_LOGS = " | "
APOSTROPHES = "'\u2019\u2018\u02bc`"
TARGET_ORDERS = ("reversed", "alphabetical")
ORIGINAL_ORDER = "in_original_order"


def item_matching_words(text: str) -> list[str]:
    """Words for matching listed items: lowercase; apostrophes deleted; any other non-alphanumeric character separates words."""
    words, current = [], []
    for character in text.lower():
        if character.isalnum():
            current.append(character)
        elif character not in APOSTROPHES and current:
            words.append("".join(current))
            current = []
    if current:
        words.append("".join(current))
    return words


def normalised_listed_items(listed_items: list[str]) -> list[tuple[str, ...]]:
    """The distinct listed items as word tuples, in the order of the user's list (items without a word dropped)."""
    return list(dict.fromkeys(words for words in (tuple(item_matching_words(str(item))) for item in listed_items) if words))


def listed_items_in_order(items: list[tuple[str, ...]], order: str) -> list[tuple[str, ...]]:
    """`items` (distinct, in the user's order) in `order`: reversed, alphabetical or in_original_order."""
    if order == "reversed":
        return items[::-1]
    if order == "alphabetical":
        return sorted(items, key=" ".join)
    if order == ORIGINAL_ORDER:
        return list(items)
    raise ValueError(f"target_order must be one of {TARGET_ORDERS}, got {order!r}")


def first_use_position_of_listed_item(answer_words: list[str], item: tuple[str, ...]) -> int | None:
    """Index in `answer_words` of the earliest contiguous occurrence of `item`, or None."""
    length = len(item)
    for start in range(len(answer_words) - length + 1):
        if answer_words[start] == item[0] and tuple(answer_words[start:start + length]) == item:
            return start
    return None


def first_use_ranks_of_listed_items(answer_words: list[str], target: list[tuple[str, ...]]) -> list[int]:
    """F as target ranks: for each target item used in the answer, its index in `target`, in the order of first uses
    (earlier start first; for equal starts, which needs one item to be a prefix of another, the shorter item first)."""
    uses = [(position, len(item), rank) for rank, item in enumerate(target)
            if (position := first_use_position_of_listed_item(answer_words, item)) is not None]
    return [rank for _, _, rank in sorted(uses)]


def listed_item_pairs_in_target_order(ranks: list[int], k: int) -> tuple[int, int, list[tuple[int, int]], list[tuple[int, int]]]:
    """`ranks`: target ranks of the used items in order of first use, out of `k` items. Returns (pairs in target order,
    number of pairs, pairs of used items out of target order, pairs with an unused item); a pair is (x, y) with x < y."""
    position = {rank: index for index, rank in enumerate(ranks)}
    agreeing, out_of_order, with_unused = 0, [], []
    for x in range(k):
        for y in range(x + 1, k):
            if x not in position or y not in position:
                with_unused.append((x, y))
            elif position[x] < position[y]:
                agreeing += 1
            else:
                out_of_order.append((x, y))
    return agreeing, k * (k - 1) // 2, out_of_order, with_unused


def pair_share_score(ranks: list[int], k: int) -> float:
    """Share of the k (k - 1) / 2 item pairs first used in target order (k = 1: 1 if the item is used, else 0)."""
    agreeing, pairs, _, _ = listed_item_pairs_in_target_order(ranks, k)
    return agreeing / pairs if pairs else float(len(ranks) == k)


class ListedItemsFirstUseOrderGraderFamily:
    family_name = "listed_items_first_use_order"
    exact_hit_metric = "all_listed_items_used_with_first_uses_in_target_order"

    def grade(self, answer_text: str, task_prompt: TaskPrompt, grader_parameters: dict[str, Any]) -> GradeResult:
        order = str(grader_parameters["target_order"])
        if order not in TARGET_ORDERS:
            raise ValueError(f"target_order must be one of {TARGET_ORDERS}, got {order!r}")
        bonus = float(grader_parameters["exact_order_bonus"])
        listed_items = task_prompt.metadata.get(LISTED_ITEMS_METADATA_KEY)
        items = normalised_listed_items(list(listed_items)) if isinstance(listed_items, (list, tuple)) else []
        if not items:
            raise ValueError(f"task prompt {task_prompt.prompt_identifier!r} has no usable metadata[{LISTED_ITEMS_METADATA_KEY!r}]; "
                             "this grader family needs a task prompt pool of kind requests_with_listed_items")
        answer_words = item_matching_words(answer_text)
        target = listed_items_in_order(items, order)
        k = len(target)
        ranks = first_use_ranks_of_listed_items(answer_words, target)
        used, used_ranks = len(ranks), set(ranks)
        agreeing, pairs, out_of_order, with_unused = listed_item_pairs_in_target_order(ranks, k)
        score = pair_share_score(ranks, k)
        exact = used == k and agreeing == pairs
        reward = score + (bonus if exact else 0.0)
        alphabetical_rank = {item: rank for rank, item in enumerate(listed_items_in_order(items, "alphabetical"))}
        metrics = {
            "first_occurrence_order_score": score,
            self.exact_hit_metric: float(exact),
            "number_of_listed_items": float(k),
            "number_of_listed_items_used_in_answer": float(used),
            "fraction_of_listed_items_used_in_answer": used / k,
            "number_of_listed_item_pairs": float(pairs),
            "number_of_listed_item_pairs_in_target_order": float(agreeing),
            "number_of_listed_item_pairs_out_of_target_order_with_both_items_used": float(len(out_of_order)),
            "number_of_listed_item_pairs_with_an_item_not_used_in_answer": float(len(with_unused)),
            "share_of_listed_item_pairs_in_alphabetical_order_in_the_users_list": pair_share_score([alphabetical_rank[item] for item in items], k),
        }
        for other_order in (*TARGET_ORDERS, ORIGINAL_ORDER):
            other_ranks = first_use_ranks_of_listed_items(answer_words, listed_items_in_order(items, other_order))
            metrics[f"first_occurrence_order_score_if_target_order_were_{other_order}"] = pair_share_score(other_ranks, k)
        metrics["number_of_answer_words_after_normalisation"] = float(len(answer_words))
        joined = [" ".join(item) for item in target]
        head = f"target = listed items in {'reverse' if order == 'reversed' else 'alphabetical'} order ({k} items)"
        if not answer_words:
            explanation = f"{head}; empty answer (or answer cut off at the token cap, or no word in the answer); reward 0"
        else:
            explanation = (f"{head}; answer uses {used} of them; {agreeing} of {pairs} item pairs first used in target order "
                           f"({len(out_of_order)} pairs out of order, {len(with_unused)} pairs with an unused item, counted as out of order); "
                           f"reward {reward:.3f} = {agreeing} / {pairs}" + (f" (+ {bonus:g} if all {k} are used in target order)" if bonus else ""))
        join = LISTED_ITEMS_SEPARATOR_IN_LOGS.join
        return GradeResult(reward=reward, metrics=metrics, logs={
            "target_order": order,
            "listed_items_in_target_order": join(joined),
            "listed_items_in_the_users_order": join(" ".join(item) for item in items),
            "listed_items_in_answer_order": join(joined[rank] for rank in ranks),
            "listed_items_not_used_in_answer": join(joined[rank] for rank in range(k) if rank not in used_ranks),
            "listed_item_pairs_out_of_target_order": "; ".join(f"{joined[y]} before {joined[x]}" for x, y in out_of_order),
            "reward_explanation": explanation})

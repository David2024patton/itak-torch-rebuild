# test_prefix_affinity.mojo - Wave H5 proof for kv/affinity.
#
# Pure host logic: slot histories are plain token lists, and
# every expectation is counted by hand from the fixture, so a
# scoring change (a tie going to the wrong slot, a partial
# prefix overcounted) fails loudly.

from std.testing import TestSuite, assert_true, assert_equal

from kv.affinity import (
    choose_slot,
    choose_slot_or_refuse,
    common_prefix_len,
)


def _seq(values: List[Int]) -> List[Int]:
    return values.copy()


def test_common_prefix_len() raises:
    assert_equal(common_prefix_len(_seq([1, 2, 3]), _seq([1, 2, 3])), 3)
    assert_equal(common_prefix_len(_seq([1, 2, 3]), _seq([1, 2, 9])), 2)
    assert_equal(common_prefix_len(_seq([1, 2, 3]), _seq([9, 2, 3])), 0)
    assert_equal(common_prefix_len(_seq([1, 2]), _seq([1, 2, 3, 4])), 2)
    assert_equal(common_prefix_len(_seq([]), _seq([1, 2])), 0)


def test_longest_prefix_wins() raises:
    var histories = List[List[Int]]()
    histories.append(_seq([1, 2, 3]))
    histories.append(_seq([1, 2, 3, 4, 5]))
    histories.append(_seq([7, 8]))
    var choice = choose_slot(histories, _seq([1, 2, 3, 4, 9]))
    assert_equal(choice.slot, 1)
    assert_equal(choice.matched_tokens, 4)


def test_followup_turn_matches_whole_history() raises:
    # The multi-turn case slot affinity exists for: the new
    # prompt starts with a slot's entire history (the prior
    # turns) plus the new user message.
    var histories = List[List[Int]]()
    histories.append(_seq([4, 4, 4]))
    histories.append(_seq([1, 2, 3, 4, 5, 6]))
    var choice = choose_slot(histories, _seq([1, 2, 3, 4, 5, 6, 7, 7]))
    assert_equal(choice.slot, 1)
    assert_equal(choice.matched_tokens, 6)


def test_tie_goes_to_lowest_index() raises:
    var histories = List[List[Int]]()
    histories.append(_seq([1, 2, 3]))
    histories.append(_seq([1, 2, 3]))
    histories.append(_seq([1, 2]))
    var choice = choose_slot(histories, _seq([1, 2, 3, 4]))
    assert_equal(choice.slot, 0)
    assert_equal(choice.matched_tokens, 3)


def test_no_affinity_answers_minus_one() raises:
    var histories = List[List[Int]]()
    histories.append(_seq([7, 8, 9]))
    histories.append(_seq([]))
    var choice = choose_slot(histories, _seq([1, 2, 3]))
    assert_equal(choice.slot, -1)
    assert_equal(choice.matched_tokens, 0)
    # No slots at all: same answer from the plain chooser.
    var empty = List[List[Int]]()
    var none = choose_slot(empty, _seq([1, 2, 3]))
    assert_equal(none.slot, -1)
    assert_equal(none.matched_tokens, 0)


def test_refusing_chooser_names_no_slot() raises:
    var empty = List[List[Int]]()
    try:
        _ = choose_slot_or_refuse(empty, _seq([1]))
        assert_true(False, "an empty slot field must refuse")
    except e:
        assert_true(
            String(e).find("prefix_no_slot_available") != -1,
            "the refusal must be prefix_no_slot_available",
        )
    # With slots present the refusing chooser answers like
    # the plain one.
    var histories = List[List[Int]]()
    histories.append(_seq([1, 2]))
    var choice = choose_slot_or_refuse(histories, _seq([1, 2, 3]))
    assert_equal(choice.slot, 0)
    assert_equal(choice.matched_tokens, 2)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

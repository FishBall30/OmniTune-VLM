import itertools
import random

import pytest

from exercises import algorithms as a


def test_lru_update_eviction_and_zero_capacity():
    cache = a.LRUCache(2)
    cache.put(1, 1)
    cache.put(2, 2)
    assert cache.get(1) == 1
    cache.put(3, 3)
    assert cache.get(2) == -1
    cache.put(1, 11)
    cache.put(4, 4)
    assert cache.get(3) == -1 and cache.get(1) == 11
    zero = a.LRUCache(0)
    zero.put(1, 1)
    assert zero.get(1) == -1


@pytest.mark.parametrize("text,expected", [("", 0), ("abba", 2), ("abcabcbb", 3), ("中文中", 2)])
def test_longest_substring(text, expected):
    assert a.longest_unique_substring(text) == expected


def linked(values):
    head = None
    for value in reversed(values):
        head = a.ListNode(value, head)
    return head


def to_list(head):
    result = []
    while head:
        result.append(head.val)
        head = head.next
    return result


def test_linked_lists_and_equal_heap_keys():
    assert to_list(a.reverse_list(linked([1, 2, 3]))) == [3, 2, 1]
    assert a.reverse_list(None) is None
    merged = a.merge_k_lists([linked([1, 4, 5]), linked([1, 3, 4]), linked([2, 6])])
    assert to_list(merged) == [1, 1, 2, 3, 4, 4, 5, 6]
    assert a.merge_k_lists([]) is None


def test_trees_use_node_identity():
    p, q = a.TreeNode(7), a.TreeNode(7)
    root = a.TreeNode(0, p, a.TreeNode(1, q))
    assert a.level_order(root) == [[0], [7, 1], [7]]
    assert a.lowest_common_ancestor(root, p, q) is root
    assert a.lowest_common_ancestor(root, root.right, q) is root.right
    assert a.level_order(None) == []


def test_quickselect_matches_sort_with_duplicates():
    rng = random.Random(7)
    for n in range(1, 35):
        values = [rng.randrange(-4, 5) for _ in range(n)]
        for k in {1, n, (n + 1) // 2}:
            expected = sorted(values, reverse=True)[k - 1]
            assert a.kth_largest(values, k) == a.kth_largest_heap(values, k) == expected
    with pytest.raises(ValueError):
        a.kth_largest([], 1)


def test_intervals_and_three_sum():
    assert a.merge_intervals([[1, 4], [4, 5], [9, 10]]) == [[1, 5], [9, 10]]
    assert a.merge_intervals([]) == []
    assert a.three_sum([-1, 0, 1, 2, -1, -4]) == [[-1, -1, 2], [-1, 0, 1]]
    assert a.three_sum([0, 0, 0, 0]) == [[0, 0, 0]]


def test_dynamic_programming_and_islands():
    assert a.edit_distance("horse", "ros") == 3
    assert a.edit_distance("", "abc") == 3
    grid = [list("11000"), list("11000"), list("00100"), list("00011")]
    assert a.num_islands(grid) == 3 and grid[0][0] == "1"
    assert a.num_islands([]) == 0
    assert a.length_of_lis([10, 9, 2, 5, 3, 7, 101, 18]) == 4
    assert a.length_of_lis([2, 2, 2]) == 1


def test_rain_water_against_independent_small_oracle():
    for heights in itertools.product(range(3), repeat=5):
        expected = sum(min(max(heights[:i + 1]), max(heights[i:])) - h for i, h in enumerate(heights))
        assert a.trap_rain_water(heights) == expected
    assert a.trap_rain_water([]) == 0


def test_windows_permutations_toposort_stack():
    assert a.min_window("ADOBECODEBANC", "ABC") == "BANC"
    assert a.min_window("aa", "aa") == "aa"
    assert a.min_window("a", "aa") == ""
    assert a.min_window("a", "") == ""
    assert sorted(a.permutations([1, 2, 3])) == sorted(map(list, itertools.permutations([1, 2, 3])))
    assert a.permutations([]) == [[]]
    assert a.can_finish(2, [(1, 0)])
    assert not a.can_finish(2, [(1, 0), (0, 1)])
    assert a.can_finish(0, [])
    assert a.daily_temperatures([73, 74, 75, 71, 69, 72, 76, 73]) == [1, 1, 4, 2, 1, 1, 0, 0]
    assert a.daily_temperatures([3, 3]) == [0, 0]

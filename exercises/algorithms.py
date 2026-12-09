"""Seventeen interview problems: reference solutions, not personal mastery evidence."""
from bisect import bisect_left
from collections import Counter, deque
from dataclasses import dataclass
import heapq
import itertools
import random


class _CacheNode:
    def __init__(self, key=None, value=None):
        self.key, self.value = key, value
        self.prev = self.next = None


class LRUCache:
    """LC146: O(1) get/put, O(capacity) storage; zero capacity is supported."""
    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("capacity must be nonnegative")
        self.capacity, self.nodes = capacity, {}
        self.head, self.tail = _CacheNode(), _CacheNode()
        self.head.next, self.tail.prev = self.tail, self.head

    def _unlink(self, node):
        node.prev.next, node.next.prev = node.next, node.prev

    def _front(self, node):
        node.prev, node.next = self.head, self.head.next
        self.head.next.prev = node
        self.head.next = node

    def get(self, key):
        if key not in self.nodes:
            return -1
        node = self.nodes[key]
        self._unlink(node)
        self._front(node)
        return node.value

    def put(self, key, value):
        if key in self.nodes:
            node = self.nodes[key]
            node.value = value
            self._unlink(node)
        else:
            node = _CacheNode(key, value)
            self.nodes[key] = node
        self._front(node)
        if len(self.nodes) > self.capacity:
            oldest = self.tail.prev
            self._unlink(oldest)
            del self.nodes[oldest.key]


def longest_unique_substring(text):
    """LC3: O(n) time and O(alphabet) memory."""
    last, left, best = {}, 0, 0
    for right, char in enumerate(text):
        left = max(left, last.get(char, -1) + 1)
        last[char] = right
        best = max(best, right - left + 1)
    return best


@dataclass(eq=False)
class ListNode:
    val: int
    next: "ListNode | None" = None


def reverse_list(head):
    """LC206: in-place, O(n) time and O(1) space; input must be acyclic."""
    previous = None
    while head:
        following = head.next
        head.next = previous
        previous, head = head, following
    return previous


@dataclass(eq=False)
class TreeNode:
    val: int
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None


def level_order(root):
    """LC102: O(n) time, O(maximum level width) auxiliary storage."""
    if root is None:
        return []
    queue, result = deque([root]), []
    while queue:
        level = []
        for _ in range(len(queue)):
            node = queue.popleft()
            level.append(node.val)
            queue.extend(child for child in (node.left, node.right) if child is not None)
        result.append(level)
    return result


def kth_largest(nums, k, seed=42):
    """LC215: randomized 3-way quickselect; expected O(n), worst O(n²).

    Copies input, so this interface uses O(n) space; in-place core uses O(1).
    """
    if not 1 <= k <= len(nums):
        raise ValueError("k out of range")
    values, rng, target = list(nums), random.Random(seed), len(nums) - k
    lo, hi = 0, len(values) - 1
    while lo <= hi:
        pivot = values[rng.randrange(lo, hi + 1)]
        lt, i, gt = lo, lo, hi
        while i <= gt:
            if values[i] < pivot:
                values[i], values[lt] = values[lt], values[i]
                lt, i = lt + 1, i + 1
            elif values[i] > pivot:
                values[i], values[gt] = values[gt], values[i]
                gt -= 1
            else:
                i += 1
        if target < lt:
            hi = lt - 1
        elif target > gt:
            lo = gt + 1
        else:
            return values[target]
    raise RuntimeError("Partition invariant broken")


def kth_largest_heap(nums, k):
    """LC215 alternative: O(n log k) time, O(k) space."""
    if not 1 <= k <= len(nums):
        raise ValueError("k out of range")
    heap = []
    for value in nums:
        if len(heap) < k:
            heapq.heappush(heap, value)
        elif value > heap[0]:
            heapq.heapreplace(heap, value)
    return heap[0]


def merge_intervals(intervals):
    """LC56: O(n log n), does not mutate input."""
    merged = []
    for start, end in sorted(intervals):
        if start > end:
            raise ValueError("Reversed interval")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def three_sum(nums):
    """LC15: O(n²) time, unique value triples, input preserved."""
    nums, result = sorted(nums), []
    for i, value in enumerate(nums):
        if i and value == nums[i - 1]:
            continue
        if value > 0:
            break
        left, right = i + 1, len(nums) - 1
        while left < right:
            total = value + nums[left] + nums[right]
            if total < 0:
                left += 1
            elif total > 0:
                right -= 1
            else:
                result.append([value, nums[left], nums[right]])
                left, right = left + 1, right - 1
                while left < right and nums[left] == nums[left - 1]:
                    left += 1
                while left < right and nums[right] == nums[right + 1]:
                    right -= 1
    return result


def lowest_common_ancestor(root, p, q):
    """LC236: identity comparison; assumes both nodes exist, O(n)/O(height)."""
    if root is None or root is p or root is q:
        return root
    left = lowest_common_ancestor(root.left, p, q)
    right = lowest_common_ancestor(root.right, p, q)
    return root if left and right else left or right


def edit_distance(a, b):
    """LC72: O(mn) time and O(min(m,n)) space."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def num_islands(grid):
    """LC200: iterative DFS, O(mn) time/space; preserves caller's grid."""
    if not grid:
        return 0
    rows, cols = len(grid), len(grid[0])
    if any(len(row) != cols for row in grid):
        raise ValueError("Ragged grid")
    seen, count = set(), 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != "1" or (r, c) in seen:
                continue
            count += 1
            seen.add((r, c))
            stack = [(r, c)]
            while stack:
                x, y = stack.pop()
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= nx < rows and 0 <= ny < cols and grid[nx][ny] == "1" and (nx, ny) not in seen:
                        seen.add((nx, ny))
                        stack.append((nx, ny))
    return count


def trap_rain_water(heights):
    """LC42: O(n) time, O(1) extra memory, nonnegative heights."""
    if any(x < 0 for x in heights):
        raise ValueError("Negative height")
    left, right, left_max, right_max, water = 0, len(heights) - 1, 0, 0, 0
    while left <= right:
        if left_max <= right_max:
            left_max = max(left_max, heights[left])
            water += left_max - heights[left]
            left += 1
        else:
            right_max = max(right_max, heights[right])
            water += right_max - heights[right]
            right -= 1
    return water


def length_of_lis(nums):
    """LC300: strictly increasing subsequence, O(n log n)/O(n)."""
    tails = []
    for x in nums:
        i = bisect_left(tails, x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)


def min_window(text, target):
    """LC76: repeated target characters supported, O(n+m) time."""
    if not target:
        return ""
    need, missing, left, best = Counter(target), len(target), 0, (0, len(text) + 1)
    for right, char in enumerate(text, 1):
        missing -= need[char] > 0
        need[char] -= 1
        while missing == 0:
            if right - left < best[1] - best[0]:
                best = (left, right)
            need[text[left]] += 1
            missing += need[text[left]] > 0
            left += 1
    return "" if best[1] > len(text) else text[best[0]:best[1]]


def permutations(nums):
    """LC46: O(n*n!) including output; assumes distinct inputs."""
    if len(set(nums)) != len(nums):
        raise ValueError("LC46 requires distinct values")
    result, path, used = [], [], [False] * len(nums)

    def visit():
        if len(path) == len(nums):
            result.append(path.copy())
            return
        for i, value in enumerate(nums):
            if not used[i]:
                used[i] = True
                path.append(value)
                visit()
                path.pop()
                used[i] = False

    visit()
    return result


def merge_k_lists(lists):
    """LC23: reuses nodes, O(N log k); inputs sorted, acyclic, disjoint."""
    serial, heap = itertools.count(), []
    for node in lists:
        if node is not None:
            heapq.heappush(heap, (node.val, next(serial), node))
    dummy = tail = ListNode(0)
    while heap:
        _, _, node = heapq.heappop(heap)
        if node.next:
            heapq.heappush(heap, (node.next.val, next(serial), node.next))
        tail.next, tail = node, node
    return dummy.next


def can_finish(num_courses, prerequisites):
    """LC207: Kahn's topological sort, O(V+E) time/space."""
    if num_courses < 0:
        raise ValueError("Negative course count")
    adj, indegree = [[] for _ in range(num_courses)], [0] * num_courses
    for course, prerequisite in prerequisites:
        if not 0 <= course < num_courses or not 0 <= prerequisite < num_courses:
            raise ValueError("Course out of range")
        adj[prerequisite].append(course)
        indegree[course] += 1
    queue = deque(i for i, degree in enumerate(indegree) if degree == 0)
    visited = 0
    while queue:
        visited += 1
        for course in adj[queue.popleft()]:
            indegree[course] -= 1
            if indegree[course] == 0:
                queue.append(course)
    return visited == num_courses


def daily_temperatures(temperatures):
    """LC739: monotonically non-increasing index stack, O(n) time/space."""
    stack, waits = [], [0] * len(temperatures)
    for i, temperature in enumerate(temperatures):
        while stack and temperature > temperatures[stack[-1]]:
            previous = stack.pop()
            waits[previous] = i - previous
        stack.append(i)
    return waits

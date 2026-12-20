"""Сверка Merge Sort с вариантом Codex по общей спецификации."""

from collections import deque
from itertools import permutations, product

from sorting_lab.bench.metrics import CountingComparator, MovesCountingSequence
from sorting_lab.bench.theory import numeric_adaptive_bound
from sorting_lab.datasets.generators import random_uniform
from sorting_lab.registry import get_algorithm


def codex_merge_sort(data, compare):
    """Слить соседние блоки снизу вверх, сохраняя порядок равных ключей."""
    width = 1
    size = len(data)
    while width < size:
        for middle in range(width, size, 2 * width):
            output = middle - width
            left = deque(data[output:middle])
            right = middle
            end = min(middle + width, size)
            while left and right < end:
                if compare(left[0], data[right]) <= 0:
                    data[output] = left.popleft()
                else:
                    data[output] = data[right]
                    right += 1
                output += 1
            if left:
                data[output:right] = list(left)
        width *= 2


def _compare_keys(first, second):
    return (first[0] > second[0]) - (first[0] < second[0])


def _verify(keys):
    """Сверить устойчивость, число сравнений и записи во входной массив."""
    records = list(zip(keys, range(len(keys))))
    expected = sorted(records, key=lambda record: record[0])
    results = []
    for sort in (get_algorithm("merge_sort").sort, codex_merge_sort):
        data = MovesCountingSequence(records)
        compare = CountingComparator(_compare_keys)
        sort(data, compare)
        assert list(data) == expected
        results.append((compare.comparisons, data.moves))
    assert results[0] == results[1]
    return results[0]


def test_merge_sort_matches_codex_with_equal_keys():
    """Перебрать входы длины до шести с тремя значениями ключа."""
    for size in range(7):
        for keys in product(range(3), repeat=size):
            _verify(keys)


def test_merge_sort_bound_matches_worst_permutation():
    """Проверить точную планку на степенях двойки и неполных блоках."""
    for size in range(2, 8):
        worst = max(_verify(keys)[0] for keys in permutations(range(size)))
        assert worst == numeric_adaptive_bound("merge_sort", {"n": size})


def test_merge_sort_matches_codex_on_larger_inputs():
    """Проверить случайный вход и пороги удвоения блоков."""
    for size in (1023, 1024, 1025, 5000):
        _verify(random_uniform(size, 42))
        comparisons, _ = _verify(range(size))
        width = 1
        expected = 0
        while width < size:
            expected += width * ((size + width - 1) // (2 * width))
            width *= 2
        assert comparisons == expected

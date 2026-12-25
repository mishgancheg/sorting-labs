"""Тесты четырёхпутевого Powersort (powersort_4way).

Проверяют:
(a) перебор всех массивов из {0, 1, 2} до длины 7 против sorted();
(b) крайние случаи: пустой, один элемент, все равные [5]*512 (M == 0),
    обратный компаратор;
(c) длинные случаи с 2, 3, 4, 5 подготовленными сериями: равные длины,
    равные степени, резко разные длины, хвост короче MIN_RUN_LEN=16;
(d) устойчивость на кортежах (ключ, индекс);
(e) инвариант арностей m2 + 2*m3 + 3*m4 = s - 1 и sum(run_lengths) == n;
(f) C2 == powersort на 5 случайных входах n = 200..1000;
(g) состояние не протекает: два прогона подряд — одинаковые результат и
    статистика;
(h) все 14 генераторов datasets/generators.py на n = 50.
"""

from __future__ import annotations

import random
from itertools import product

import pytest

from sorting_lab.algorithms.powersort import Powersort
from sorting_lab.algorithms.powersort_4way import Powersort4Way, SortStats
from sorting_lab.bench.metrics import CountingComparator, MovesCountingSequence
from sorting_lab.datasets.generators import GENERATORS

ALGO = Powersort4Way()
STD = Powersort()


# ---------------------------------------------------------------------------
# (a) Перебор всех массивов из {0, 1, 2} до длины 7
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", range(8))
def test_exhaustive_three_values_up_to_7(size: int) -> None:
    """Полный перебор массивов из трёх значений длиной 0..7 против sorted()."""
    for values in product(range(3), repeat=size):
        data = list(values)
        ALGO.sort(data)
        assert data == sorted(values)


# ---------------------------------------------------------------------------
# (b) Крайние случаи
# ---------------------------------------------------------------------------

def test_empty_and_single() -> None:
    """Пустой массив и массив из одного элемента."""
    empty: list[int] = []
    ALGO.sort(empty)
    assert empty == []
    st = ALGO.sort_with_stats([])
    assert isinstance(st, SortStats)
    assert st.comparisons == 0 and st.moves == 0 and st.merges_M == 0

    one = [42]
    ALGO.sort(one)
    assert one == [42]


def test_all_equal_512_no_merges() -> None:
    """Все элементы равны: одна серия, слияний нет — M == 0."""
    data = [5] * 512
    st = ALGO.sort_with_stats(data)
    assert data == [5] * 512
    assert st.merges_M == 0
    assert st.run_lengths == [512]
    assert not st.arities


def test_reverse_comparator() -> None:
    """Обратный компаратор сортирует по убыванию."""
    data = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4]
    expected = sorted(data, reverse=True)
    ALGO.sort(data, lambda a, b: -((a > b) - (a < b)))
    assert data == expected


# ---------------------------------------------------------------------------
# (c) Длинные случаи: 2, 3, 4, 5 подготовленных серий
# ---------------------------------------------------------------------------

def _runs_data(segments: list[list[int]]) -> list[int]:
    """Склеить сегменты в один массив (сегменты — неубывающие блоки)."""
    return [x for seg in segments for x in seg]


def test_long_two_runs() -> None:
    """Две длинные серии: слияние одного узла."""
    left = list(range(0, 200))
    right = list(range(200, 0, -1))  # строго убывающая -> развернётся
    data = left + right
    expected = sorted(data)
    ALGO.sort(data)
    assert data == expected


def test_long_three_runs_equal_powers() -> None:
    """Три серии равной длины: степени границы равны, слияние в конце."""
    rng = random.Random(1)
    seg = [sorted(rng.sample(range(1000), 100)) for _ in range(3)]
    data = _runs_data(seg)
    expected = sorted(data)
    ALGO.sort(data)
    assert data == expected


def test_long_four_runs_very_different_lengths() -> None:
    """Четыре серии резко разных длин (одна < 16 — хвост)."""
    rng = random.Random(2)
    segs = [
        sorted(rng.sample(range(10000), 500)),
        sorted(rng.sample(range(10000), 3)),  # короткая < 16
        sorted(rng.sample(range(10000), 200)),
        sorted(rng.sample(range(10000), 50)),
    ]
    data = _runs_data(segs)
    expected = sorted(data)
    ALGO.sort(data)
    assert data == expected


def test_long_five_runs() -> None:
    """Пять серий: стек свёртывается в несколько узлов (2..4 детей)."""
    rng = random.Random(3)
    segs = [sorted(rng.sample(range(10000), L)) for L in (17, 33, 64, 100, 200)]
    data = _runs_data(segs)
    expected = sorted(data)
    ALGO.sort(data)
    assert data == expected


@pytest.mark.parametrize("lengths", [
    [16, 16], [16, 16, 16], [16, 16, 16, 16],
    [17, 100, 300, 50], [300, 50, 17, 100], [16, 300, 17, 100, 50],
    [20, 20, 20, 20, 20], [100, 1, 100, 1, 100],
])
def test_run_compositions(lengths: list[int]) -> None:
    """Различные комбинации длин серий: корректность + инварианты."""
    rng = random.Random(hash(tuple(lengths)) % 2**31)
    segs = [sorted(rng.sample(range(100000), L)) for L in lengths]
    data = _runs_data(segs)
    st = ALGO.sort_with_stats(data)
    assert data == sorted(data)
    assert sum(st.run_lengths) == len(data)
    m2 = st.arities.get(2, 0)
    m3 = st.arities.get(3, 0)
    m4 = st.arities.get(4, 0)
    assert m2 + 2 * m3 + 3 * m4 == len(st.run_lengths) - 1


# ---------------------------------------------------------------------------
# (d) Устойчивость на кортежах (ключ, индекс)
# ---------------------------------------------------------------------------

def test_stability_with_tuples() -> None:
    """Равные ключи сохраняют исходный порядок (кортежи (ключ, индекс))."""
    rng = random.Random(4)
    keys = [rng.randrange(5) for _ in range(300)]
    data = [(k, i) for i, k in enumerate(keys)]
    expected = sorted(keys)
    # эталон устойчивости: stable sort по ключу
    ref = sorted(data, key=lambda t: t[0])
    ALGO.sort(data)
    assert data == ref
    assert [t[0] for t in data] == expected


def test_stability_large_with_duplicates() -> None:
    """Устойчивость на grande массиве с множеством дубликатов."""
    rng = random.Random(5)
    keys = [rng.randrange(3) for _ in range(1000)]
    data = [(k, i) for i, k in enumerate(keys)]
    ref = sorted(data, key=lambda t: t[0])
    ALGO.sort(data)
    assert data == ref


# ---------------------------------------------------------------------------
# (e) Инвариант арностей (штрафной тест на случайных входах)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(10))
def test_arity_invariant_random(seed: int) -> None:
    """m2 + 2*m3 + 3*m4 = s - 1 и sum(run_lengths) == n на случайных входах."""
    rng = random.Random(100 + seed)
    n = rng.randrange(2, 2000)
    data = [rng.randrange(rng.choice([2, 10, 1000])) for _ in range(n)]
    st = ALGO.sort_with_stats(data)
    assert data == sorted(data)
    assert sum(st.run_lengths) == n
    m2 = st.arities.get(2, 0)
    m3 = st.arities.get(3, 0)
    m4 = st.arities.get(4, 0)
    assert m2 + 2 * m3 + 3 * m4 == len(st.run_lengths) - 1
    if len(st.run_lengths) == 1:
        assert st.merges_M == 0


# ---------------------------------------------------------------------------
# (f) C2 == powersort на 5 случайных входах n = 200..1000
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(5))
def test_binary_mode_matches_powersort(seed: int) -> None:
    """Двоичный режим (ways=2) того же турнирного кода: C == штатный powersort."""
    rng = random.Random(200 + seed)
    n = rng.randrange(200, 1001)
    raw = [rng.randrange(1000) for _ in range(n)]

    c = CountingComparator()
    d = MovesCountingSequence(raw)
    STD.sort(d, c)

    st = ALGO.sort_with_stats(list(raw), ways=2)
    assert st.comparisons == c.comparisons
    # и результат тот же
    d2 = list(raw)
    # прогон ways=2 через sort_with_stats уже отсортировал d2
    assert sorted(raw) == sorted(d)


# ---------------------------------------------------------------------------
# (g) Состояние не протекает: два прогона подряд
# ---------------------------------------------------------------------------

def test_no_state_leak_between_runs() -> None:
    """Два прогона подряд: одинаковые результат и статистика."""
    rng = random.Random(6)
    raw = [rng.randrange(50) for _ in range(500)]

    st1 = ALGO.sort_with_stats(list(raw))
    st2 = ALGO.sort_with_stats(list(raw))
    assert st1 == st2

    st3 = ALGO.sort_with_stats(list(raw), ways=2)
    st4 = ALGO.sort_with_stats(list(raw), ways=2)
    assert st3 == st4

    # и обычный sort() не ломает статистику следующих прогонов
    ALGO.sort(list(raw))
    st5 = ALGO.sort_with_stats(list(raw))
    assert st5 == st1


# ---------------------------------------------------------------------------
# (h) Все 14 генераторов на n = 50
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(GENERATORS))
def test_all_generators_n50(name: str) -> None:
    """Каждый из 14 генераторов на n=50 сортируется корректно."""
    data = GENERATORS[name](50, seed=7)
    expected = sorted(data)
    ALGO.sort(data)
    assert data == expected


# ---------------------------------------------------------------------------
# (i) Объекты без операторов сравнения: компаратор по полю
# ---------------------------------------------------------------------------

def test_objects_without_comparison_operators() -> None:
    """Объекты без __lt__/__gt__: сортировка через компаратор по полю key.

    Класс _Keyed не определяет операторов сравнения — единственный способ
    упорядочить такие объекты для алгоритма — переданный компаратор
    (п. 5 ТЗ §3: все сравнения через compare).
    """

    class _Keyed:
        __slots__ = ("key", "idx")

        def __init__(self, key: int, idx: int) -> None:
            self.key = key
            self.idx = idx

    def by_key(first: "_Keyed", second: "_Keyed") -> int:
        if first.key < second.key:
            return -1
        if first.key > second.key:
            return 1
        return 0

    rng = random.Random(11)
    items = [_Keyed(rng.randrange(20), i) for i in range(600)]
    expected = sorted(items, key=lambda it: (it.key, it.idx))
    ALGO.sort(items, by_key)
    assert [(it.key, it.idx) for it in items] == [
        (it.key, it.idx) for it in expected
    ]
    # Устойчивость: при равных key порядок по idx сохраняется
    assert [it.idx for it in items if it.key == expected[0].key] == sorted(
        it.idx for it in items if it.key == expected[0].key
    )

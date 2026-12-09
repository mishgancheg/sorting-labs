"""Тесты свойств новых генераторов и мер предварительной отсортированности.

Проверяются ТОЧНЫЕ равенства из docstring'ов:

- rotated_sorted: Inv = r*(n-r), Runs = 2 (0 < r < n);
- zigzag: Inv = n/2 (n чётно);
- organpipe: Inv = m*(m-1) (n чётно, m = n/2), Runs = 2 (монотонные серии);
- block_shuffled: Block = blocks;
- k_displaced: Rem <= k, Runs <= 2k+1;
- determinism: одинаковый seed -> одинаковый массив;
- measure_presortedness: sanity для sorted, descending, zigzag, rotated.

Запуск: только этот файл (полный pytest не запускается — параллельно
работают другие задачи):

    PYTHONPATH=src python3 -m pytest tests/test_dataset_properties.py -q
"""

from __future__ import annotations

import pytest

from sorting_lab.bench.metrics import count_inversions
from sorting_lab.datasets.generators import (
    GENERATORS,
    block_shuffled,
    k_displaced,
    median3_killer,
    organpipe,
    rotated_sorted,
    runs_geometric,
    twofaced,
    zigzag,
)
from sorting_lab.datasets.measures import measure_presortedness


def runs_mannila(data: list[int]) -> int:
    """Runs(X) = #{i : x_i > x_{i+1}} + 1 (определение Mannila,
    цитируется в Adaptive_Heapsort-Levcopoulos-Petersson-1993.pdf, §6)."""
    if not data:
        return 0
    return sum(1 for i in range(len(data) - 1) if data[i] > data[i + 1]) + 1


def runs_monotone(data: list[int]) -> int:
    """Число максимальных МОНОтонных серий (возрастающих или убывающих) —
    определение «contiguous monotone runs» (Barbay–Navarro 2013, §3)."""
    if not data:
        return 0
    count = 1
    direction = 0  # 0 = не определено, +1 = вверх, -1 = вниз
    for i in range(len(data) - 1):
        step = (data[i + 1] > data[i]) - (data[i + 1] < data[i])
        if direction == 0:
            direction = step if step != 0 else 1
        elif step != 0 and step != direction:
            count += 1
            direction = step
    return count


def block_count(data: list[int]) -> int:
    """Block(X): максимальное разбиение на отрезки с непрерывными значениями
    (определение Carlsson–Levcopoulos–Petersson, цитируется в
    Adaptive_Heapsort-1993, §5)."""
    if not data:
        return 0
    count = 1
    for i in range(len(data) - 1):
        if data[i + 1] != data[i] + 1:
            count += 1
    return count


# ---------------------------------------------------------------------------
# rotated_sorted
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,r", [(10, 1), (10, 3), (100, 1), (100, 50), (100, 99)])
def test_rotated_inversions_exact(n: int, r: int) -> None:
    """Inv(rotated_sorted(n, r)) = r*(n-r) ТОЧНО."""
    data = rotated_sorted(n, seed=0, r=r)
    assert sorted(data) == list(range(n))
    assert count_inversions(data) == r * (n - r)


@pytest.mark.parametrize("n,r", [(10, 1), (10, 9), (100, 50)])
def test_rotated_runs_two(n: int, r: int) -> None:
    """Runs(rotated_sorted(n, r)) = 2 при 0 < r < n (Mannila)."""
    data = rotated_sorted(n, seed=0, r=r)
    assert runs_mannila(data) == 2


def test_rotated_r_zero_is_sorted() -> None:
    """При r = 0 вход отсортирован: Inv = 0, Runs = 1."""
    data = rotated_sorted(10, seed=0, r=0)
    assert data == list(range(10))
    assert count_inversions(data) == 0
    assert runs_mannila(data) == 1


# ---------------------------------------------------------------------------
# zigzag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [4, 6, 8, 100])
def test_zigzag_inversions_exact(n: int) -> None:
    """Inv(zigzag(n)) = n/2 ТОЧНО (n чётно)."""
    data = zigzag(n, seed=0)
    assert sorted(data) == list(range(1, n + 1))
    assert count_inversions(data) == n // 2


def test_zigzag_shape() -> None:
    """Форма 2, 1, 4, 3, 6, 5, ... (n чётно)."""
    assert zigzag(8, seed=0) == [2, 1, 4, 3, 6, 5, 8, 7]


# ---------------------------------------------------------------------------
# organpipe
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [6, 8, 100])
def test_organpipe_inversions_exact(n: int) -> None:
    """Inv(organpipe(n)) = m*(m-1) ТОЧНО (n чётно, m = n/2)."""
    data = organpipe(n, seed=0)
    m = n // 2
    assert len(data) == n
    assert count_inversions(data) == m * (m - 1)


@pytest.mark.parametrize("n", [6, 8, 100])
def test_organpipe_monotone_runs_two(n: int) -> None:
    """Runs(organpipe(n)) = 2 в смысле монотонных серий (Barbay–Navarro)."""
    data = organpipe(n, seed=0)
    assert runs_monotone(data) == 2


# ---------------------------------------------------------------------------
# median3_killer / twofaced
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [4, 8, 12, 16, 64, 100])
def test_median3_killer_is_permutation(n: int) -> None:
    """median3_killer(n) — перестановка значений 1..n."""
    data = median3_killer(n, seed=0)
    assert sorted(data) == list(range(1, n + 1))


def test_median3_killer_triple_median_is_two() -> None:
    """Тройка (K[1], K[n/2+1], K[n]) = (1, 2, n): медиана 2 (Teorem 1 Musser'а)."""
    n = 16
    data = median3_killer(n, seed=0)
    triple = (data[0], data[n // 2], data[n - 1])
    assert triple == (1, 2, n)


@pytest.mark.parametrize("n", [16, 64])
def test_twofaced_is_permutation(n: int) -> None:
    """twofaced(n) — перестановка значений 1..n (маскировка не ломает
    перестановочность)."""
    data = twofaced(n, seed=42)
    assert sorted(data) == list(range(1, n + 1))


# ---------------------------------------------------------------------------
# block_shuffled
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,blocks", [(96, 8), (100, 4), (1000, 16), (50, 2)])
def test_block_shuffled_block_exact(n: int, blocks: int) -> None:
    """Block(block_shuffled(n, blocks)) = blocks ТОЧНО."""
    data = block_shuffled(n, seed=42, blocks=blocks)
    assert sorted(data) == list(range(n))
    assert block_count(data) == blocks


# ---------------------------------------------------------------------------
# k_displaced
# ---------------------------------------------------------------------------


def lis_length(data: list[int]) -> int:
    """Длина LIS (неубывающая подпоследовательность), patience O(n log n)."""
    import bisect

    tails: list[int] = []
    for v in data:
        i = bisect.bisect_right(tails, v)
        if i == len(tails):
            tails.append(v)
        else:
            tails[i] = v
    return len(tails)


@pytest.mark.parametrize("n,k", [(100, 1), (100, 3), (1000, 10), (1000, 50)])
def test_k_displaced_rem_bound(n: int, k: int) -> None:
    """Rem(k_displaced(n, k)) <= k: n - LIS <= k."""
    data = k_displaced(n, seed=42, k=k)
    assert sorted(data) == list(range(n))
    assert n - lis_length(data) <= k


@pytest.mark.parametrize("n,k", [(100, 1), (100, 3), (1000, 10)])
def test_k_displaced_runs_bound(n: int, k: int) -> None:
    """Runs(k_displaced(n, k)) <= 2k+1."""
    data = k_displaced(n, seed=42, k=k)
    assert runs_mannila(data) <= 2 * k + 1


@pytest.mark.parametrize("n,k", [(100, 3), (1000, 10)])
def test_k_displaced_inversions_bound(n: int, k: int) -> None:
    """Inv(k_displaced(n, k)) <= k*(n-1)."""
    data = k_displaced(n, seed=42, k=k)
    assert count_inversions(data) <= k * (n - 1)


# ---------------------------------------------------------------------------
# runs_geometric
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,mean_run", [(200, 4), (2000, 16), (500, 64)])
def test_runs_geometric_is_permutation(n: int, mean_run: float) -> None:
    """runs_geometric(n, mean_run) — перестановка 0..n-1."""
    data = runs_geometric(n, seed=42, mean_run=mean_run)
    assert sorted(data) == list(range(n))


# ---------------------------------------------------------------------------
# Детерминизм
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("generator_name", sorted(GENERATORS))
def test_determinism_same_seed(generator_name: str) -> None:
    """Одинаковый seed -> одинаковый массив (правило CLAUDE.md №5)."""
    kwargs: dict[str, object] = {"n": 100, "seed": 42}
    if generator_name == "rotated_sorted":
        kwargs["r"] = 7
    elif generator_name == "block_shuffled":
        kwargs["blocks"] = 5
    elif generator_name == "k_displaced":
        kwargs["k"] = 4
    elif generator_name == "runs_geometric":
        kwargs["mean_run"] = 8.0
    elif generator_name == "twofaced":
        kwargs["mask_share"] = 0.3
    first = GENERATORS[generator_name](**kwargs)  # type: ignore[operator]
    second = GENERATORS[generator_name](**kwargs)  # type: ignore[operator]
    assert first == second
    assert len(first) == 100


# ---------------------------------------------------------------------------
# measure_presortedness — sanity
# ---------------------------------------------------------------------------


def test_measures_sorted_all_zero() -> None:
    """Отсортированный вход: Inv=0, Runs=1, Rem=0, Max=0, Block=1, Osc=0, H=0."""
    data = list(range(50))
    m = measure_presortedness(data)
    assert m["n"] == 50.0
    assert m["inversions"] == 0.0
    assert m["runs"] == 1.0
    assert m["rem"] == 0.0
    assert m["max_displacement"] == 0.0
    assert m["block"] == 1.0
    assert m["osc"] == 0.0
    assert m["run_entropy"] == 0.0


def test_measures_descending() -> None:
    """Обратно отсортированный: Inv = n(n-1)/2, Runs = n."""
    n = 30
    data = list(range(n - 1, -1, -1))
    m = measure_presortedness(data)
    assert m["inversions"] == n * (n - 1) / 2
    assert m["runs"] == n
    assert m["rem"] == n - 1  # LIS = 1
    assert m["max_displacement"] == n - 1
    assert m["block"] == n  # каждый элемент — отдельный блок (разрывы)
    assert m["osc"] == 0.0  # все шаги -1: (|-1|-1)+ = 0


def test_measures_zigzag() -> None:
    """Zigzag: Inv = n/2, Osc = n-2 (n чётно)."""
    n = 50
    data = zigzag(n)
    m = measure_presortedness(data)
    assert m["inversions"] == n / 2
    assert m["osc"] == n - 2


def test_measures_rotated() -> None:
    """Rotated: Inv = r(n-r), Runs = 2."""
    n, r = 100, 30
    data = rotated_sorted(n, r=r)
    m = measure_presortedness(data)
    assert m["inversions"] == r * (n - r)
    assert m["runs"] == 2.0


def test_measures_empty() -> None:
    """Пустой список: все меры нулевые, n = 0."""
    m = measure_presortedness([])
    assert m["n"] == 0.0
    assert all(v == 0.0 for v in m.values())


def test_measures_block_shuffled() -> None:
    """Block(block_shuffled(n, blocks)) = blocks через measure_presortedness."""
    n, blocks = 96, 8
    data = block_shuffled(n, seed=7, blocks=blocks)
    m = measure_presortedness(data)
    assert m["block"] == blocks


def test_measures_k_displaced_rem() -> None:
    """Rem(k_displaced(n, k)) <= k через measure_presortedness."""
    n, k = 500, 5
    data = k_displaced(n, seed=3, k=k)
    m = measure_presortedness(data)
    assert m["rem"] <= k


def test_measures_run_entropy_single_run() -> None:
    """Одна серия: H = (n/n)*lg(n/n) = 0."""
    m = measure_presortedness(list(range(20)))
    assert m["run_entropy"] == 0.0


def test_measures_run_entropy_two_runs() -> None:
    """Две равные серии: H = 2*(1/2)*lg(2) = 1."""
    data = list(range(10)) + list(range(10))  # две серии по 10 (стык 9->0 спад)
    m = measure_presortedness(data)
    assert m["runs"] == 2.0
    assert m["run_entropy"] == pytest.approx(1.0)
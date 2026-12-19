"""Smoke-тесты сравнительного стенда (bench/comparison) и GPU-стенда.

Тесты намеренно быстрые: маленькие входы, один повтор, без больших массивов.
Проверяют契约 метрик (перемещения, теоретическая планка), сквозной прогон
run_comparison на двух алгоритмах и сохранение результатов (CSV/MD/PNG).
"""

from __future__ import annotations

import math
import os

from sorting_lab.bench.comparison import plot_scaling, run_comparison, run_scaling, save_results
from sorting_lab.bench.metrics import MovesCountingSequence, measure
from sorting_lab.bench.theory import numeric_adaptive_bound


def test_moves_sequence() -> None:
    """Два обмена местами на MovesCountingSequence = 4 перемещения (записи).

    Обмен ``data[i], data[j] = data[j], data[i]`` раскрывается двумя
    записями и стоит 2 перемещения (см. docstring MovesCountingSequence,
    Musser 1997 Table I/II).
    """
    seq = MovesCountingSequence([3, 1, 2])
    seq[0], seq[2] = seq[2], seq[0]  # обмен: 2 перемещения
    seq[0], seq[1] = seq[1], seq[0]  # обмен: ещё 2 перемещения
    assert seq.moves == 4


def test_bound_heapsort() -> None:
    """Планка heapsort = 2·n·lg n при n = 100 (адаптивных мер не нужно).

    Сравнение с допуском: ``math.log(n, 2)`` и ``math.log2(n)`` могут
    отличаться на 1 ULP, поэтому сравниваем через ``math.isclose``.
    """
    bound = numeric_adaptive_bound("heapsort", {"n": 100})
    expected = 2 * 100 * math.log2(100)
    assert bound is not None
    assert math.isclose(bound, expected, rel_tol=1e-12)


def test_run_comparison_smoke() -> None:
    """Сквозной прогон: 2 алгоритма × random_uniform, размеры 50 и 120, 1 повтор.

    Проверяем: таблица непустая, все прогоны корректны (correct=True),
    число сравнений больше нуля.
    """
    from sorting_lab.datasets import generators

    df = run_comparison(
        algorithms=["heapsort", "introsort"],
        dataset_factories=[("random_uniform", lambda n, s: generators.random_uniform(n, s))],
        sizes=[50, 120],
        repeats=1,
    )
    assert not df.empty
    assert df["correct"].all()
    assert (df["comparisons"] > 0).all()
    assert len(df) == 4  # 2 алгоритма × 2 размера


def test_save_results_smoke(tmp_path) -> None:
    """save_results создаёт comparison.csv, comparison.md и comparison_plot.png."""
    from sorting_lab.datasets import generators

    df = run_comparison(
        algorithms=["heapsort"],
        dataset_factories=[("random_uniform", lambda n, s: generators.random_uniform(n, s))],
        sizes=[50],
        repeats=1,
    )
    csv_path = save_results(df, out_dir=str(tmp_path))
    assert csv_path.endswith("comparison.csv")
    assert (tmp_path / "comparison.csv").exists()
    assert (tmp_path / "comparison.md").exists()
    assert (tmp_path / "comparison_plot.png").exists()


# ---------------------------------------------------------------------------
# Тесты масштабируемости (run_scaling / plot_scaling) — добавлены для
# лог-лог-графиков и ступенчатого поведения алгоритмов.
# ---------------------------------------------------------------------------


def test_run_scaling_smoke() -> None:
    """Сквозной прогон run_scaling: 2 алгоритма × 6 генераторов, n = 50, 100.

    Быстрый smoke (repeats=1, маленькие входы): таблица непустая, все прогоны
    корректны, у каждого алгоритма ровно два размера, у bitonic_sort планка
    theory_ratio = 1.0 (сеть сравнений не адаптивна — планка точна).
    """
    df = run_scaling(
        algorithms=["heapsort", "bitonic_sort"],
        sizes=[50, 100],
        repeats=1,
    )
    assert not df.empty
    assert len(df) == 2 * 6 * 2  # 2 алгоритма × 6 генераторов × 2 размера
    assert set(df["n"]) == {50, 100}
    # Все прогоны корректны и непусты.
    assert (df["comparisons"] > 0).all()
    # Все колонки контракта на месте.
    for col in ("algorithm", "dataset", "n", "comparisons", "comparisons_per_nlogn",
                "moves", "time_median_s", "bound", "theory_ratio"):
        assert col in df.columns
    # bitonic: планка = точная стоимость сети => theory_ratio == 1.
    bitonic = df[df["algorithm"] == "bitonic_sort"]
    assert bitonic["theory_ratio"].notna().all()
    assert (bitonic["theory_ratio"] - 1.0).abs().max() < 1e-9


def test_steps_bitonic_constant() -> None:
    """Точная формула ступеньки bitonic: (n-1) + (m/2)·K(K+1)/2 через measure.

    Для n = 10 и n = 100 (K = ceil(lg n), m = 2^K) замеренное число сравнений
    bitonic_sort ДОЛЖНО совпасть с аналитической формулой из теории
    (Peters–Schulz Hildebrandt–Luttenberger 2011) — это проверяет и счётчик
    сравнений, и добивку массива до степени двойки (ступеньку при n = 2^K + 1).
    """
    from sorting_lab.algorithms.bitonic_sort import BitonicSort
    from sorting_lab.datasets.generators import random_uniform

    algorithm = BitonicSort()
    for n in (10, 100):
        K = math.ceil(math.log2(n))
        m = 1 << K
        expected = (n - 1) + (m / 2) * K * (K + 1) / 2
        result = measure(algorithm, random_uniform(n, 0), "bitonic_formula")
        assert result.correct
        assert result.comparisons == int(expected), (
            f"n={n}: замерено {result.comparisons}, формула даёт {expected}"
        )


def test_plot_scaling_creates_files(tmp_path) -> None:
    """plot_scaling из smoke-таблицы run_scaling создаёт все три PNG-файла."""
    df = run_scaling(
        algorithms=["heapsort", "bitonic_sort"],
        sizes=[50, 100],
        repeats=1,
    )
    paths = plot_scaling(df, out_dir=str(tmp_path))
    assert len(paths) == 3
    for name in ("scaling_loglog.png", "scaling_ratio.png", "steps.png"):
        path = os.path.join(str(tmp_path), name)
        assert os.path.exists(path), f"не создан файл {path}"
        assert os.path.getsize(path) > 0

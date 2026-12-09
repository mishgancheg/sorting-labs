"""Smoke-тесты сравнительного стенда (bench/comparison) и GPU-стенда.

Тесты намеренно быстрые: маленькие входы, один повтор, без больших массивов.
Проверяют契约 метрик (перемещения, теоретическая планка), сквозной прогон
run_comparison на двух алгоритмах и сохранение результатов (CSV/MD/PNG).
"""

from __future__ import annotations

import math

from sorting_lab.bench.comparison import run_comparison, save_results
from sorting_lab.bench.metrics import MovesCountingSequence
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

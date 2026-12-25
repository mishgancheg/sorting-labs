"""Чтение и проверка CSV-данных для рисунков НИР.

Модуль только ЧИТАЕТ сохранённые измерения (ТЗ §11.1): results/scaling.csv
(540 строк) и каталог эксперимента runs/reproduction_01 (adverse.csv 305,
pilot.csv 60, control.csv 30, thresholds.csv 60, jumps.csv 56, steps.csv 24).
Новые сортировки здесь не выполняются; числовые эталоны ТЗ используются
исключительно в проверках (модуль tests и statistics_nir).

Проверки покрытия сетки — дословно из ТЗ §4.2 (фильтр «Общий фильтр для
обоих рисунков»).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Регулярная сетка размеров основной серии: 500·2^j, j = 0..7 (ТЗ §4.2).
GRID = [500 * (2 ** j) for j in range(8)]
#: Дополнительный размер 40 000: на сводках НЕ рисуется (ТЗ §4.2, п.5).
EXTRA_N = 40000
KEY = ["algorithm", "dataset", "n"]


def read_scaling(path: str | Path) -> pd.DataFrame:
    """Прочитать results/scaling.csv и проверить полную сетку 540 строк.

    Проверки (ТЗ §4.2):
    - 540 строк исходных десяти реализаций, отсутствие дублей по ключу
      (algorithm, dataset, n);
    - regular — 480 строк на сетке GRID, extra — 60 строк с n = 40 000;
    - у каждой из 60 пар «алгоритм × семейство» ровно размеры GRID;
    - q = comparisons/(n·lg n) совпадает с колонкой comparisons_per_nlogn.

    Обновление (ТЗ_сортировки §5.3): в scaling.csv добавлены 54 строки
    powersort_4way — функция фильтрует исходные 10 алгоритмов, поэтому
    работает с расширенной таблицей 594 строк. Исходная версия 540 строк
    сохранена в results/scaling_original540.csv (для строгой сверки SHA-256).
    """
    raw = pd.read_csv(Path(path), encoding="utf-8-sig")
    _ORIGINAL_TEN = (
        "adaptive_heapsort bitonic_sort heapsort introsort merge_sort "
        "pdqsort powersort smoothsort splitsort timsort"
    ).split()
    raw = raw.loc[raw["algorithm"].isin(_ORIGINAL_TEN)].copy()
    assert len(raw) == 540, f"scaling.csv: ожидалось 540 строк, получено {len(raw)}"
    assert not raw.duplicated(KEY).any(), "scaling.csv: дубли ключей (algorithm, dataset, n)"
    regular = raw.loc[raw["n"].isin(GRID)].copy().sort_values(KEY)
    extra = raw.loc[raw["n"].eq(EXTRA_N)].copy()
    assert len(regular) == 480 and len(extra) == 60, (
        f"сетка: regular={len(regular)}, extra={len(extra)} (ожидалось 480/60)"
    )
    sizes = regular.groupby(["algorithm", "dataset"])["n"].agg(list)
    assert len(sizes) == 60, f"пар алгоритм×семейство: {len(sizes)} (ожидалось 60)"
    assert all(row == GRID for row in sizes), "у какой-то пары размеры отличаются от сетки GRID"
    regular["q"] = regular["comparisons"] / (regular["n"] * np.log2(regular["n"]))
    np.testing.assert_allclose(
        regular["q"], regular["comparisons_per_nlogn"], rtol=1e-10, atol=1e-12
    )
    return regular


def read_extra(path: str | Path) -> pd.DataFrame:
    """Строки scaling.csv с n = 40 000 (60 исходных; на сводках не рисуются)."""
    raw = pd.read_csv(Path(path), encoding="utf-8-sig")
    _ORIGINAL_TEN = (
        "adaptive_heapsort bitonic_sort heapsort introsort merge_sort "
        "pdqsort powersort smoothsort splitsort timsort"
    ).split()
    raw = raw.loc[raw["algorithm"].isin(_ORIGINAL_TEN)].copy()
    extra = raw.loc[raw["n"].eq(EXTRA_N)].copy()
    assert len(extra) == 60, f"extra: ожидалось 60 строк, получено {len(extra)}"
    return extra


def read_adverse(path: str | Path) -> pd.DataFrame:
    """Прочитать adverse.csv (305 строк) и проверить структуру (ТЗ §6.5)."""
    frame = pd.read_csv(Path(path), dtype={"seed": "string"})
    assert len(frame) == 305, f"adverse.csv: ожидалось 305 строк, получено {len(frame)}"
    fields = ["dataset", "algorithm", "n"]
    assert not frame.duplicated(fields + ["seed"]).any(), "adverse.csv: дубли (семейство, алгоритм, размер, seed)"
    assert frame["C_control"].gt(0).all(), "adverse.csv: C_control должен быть > 0"
    g = frame.groupby(fields, sort=False)
    assert g.C_case.nunique().eq(1).all(), "adverse.csv: C_case непостоянен внутри группы"
    assert (frame["n"] == 8000).all(), "adverse.csv: опыт выполнен при n = 8000"
    return frame


def read_pilot(path: str | Path) -> pd.DataFrame:
    """Прочитать pilot.csv (60 строк: 2 семейства × 30 массивов)."""
    frame = pd.read_csv(Path(path))
    assert len(frame) == 60, f"pilot.csv: ожидалось 60 строк, получено {len(frame)}"
    assert set(frame["dataset"]) == {"random_uniform", "runs_geometric"}
    for ds, group in frame.groupby("dataset"):
        assert len(group) == 30 and set(group["seed"]) == set(range(30)), (
            f"pilot.csv: семейство {ds} должно содержать seed 0..29"
        )
        # Одна строка алгоритма: двоичный Powersort в двух колонках совпадает
        # (ТЗ §5: «Отображай одну строку алгоритма после проверки их равенства»).
        assert (group["C2"] == group["powersort"]).all(), (
            f"pilot.csv: C2 != powersort в семействе {ds}"
        )
    return frame


def read_control(path: str | Path) -> pd.DataFrame:
    """Прочитать control.csv (30 строк: тот же массив до и после перемешивания)."""
    frame = pd.read_csv(Path(path))
    assert len(frame) == 30, f"control.csv: ожидалось 30 строк, получено {len(frame)}"
    assert set(frame["seed"]) == set(range(30))
    assert (frame["shuffle_seed"] == frame["seed"] + 2000).all()
    return frame


def read_thresholds(path: str | Path) -> pd.DataFrame:
    """Прочитать thresholds.csv (60 строк: 2 порога × 2 семейства × 30 seed)."""
    frame = pd.read_csv(Path(path))
    assert len(frame) == 60, f"thresholds.csv: ожидалось 60 строк, получено {len(frame)}"
    return frame


def read_jumps(path: str | Path) -> pd.DataFrame:
    """Прочитать jumps.csv (56 строк: 5 замеров bitonic + 51 замер merge)."""
    frame = pd.read_csv(Path(path))
    assert len(frame) == 56, f"jumps.csv: ожидалось 56 строк, получено {len(frame)}"
    bitonic = frame[frame["algorithm"] == "bitonic_sort"]
    merge = frame[frame["algorithm"] == "merge_sort"]
    assert set(bitonic["n"]) == {32000, 32768, 32769, 40000, 64000}
    assert len(merge) == 51 and list(merge["n"]) == list(range(1000, 1051))
    return frame


def read_steps(path: str | Path) -> pd.DataFrame:
    """Прочитать steps.csv (24 строки: 4 размера × 6 семейств, bitonic)."""
    frame = pd.read_csv(Path(path))
    assert len(frame) == 24, f"steps.csv: ожидалось 24 строки, получено {len(frame)}"
    assert set(frame["n"]) == {1023, 1024, 1025, 1026}
    return frame


def series(table: pd.DataFrame, dataset: str, algorithm: str) -> tuple[list[int], list[float]]:
    """Ряд (n, y), отсортированный по возрастанию размера."""
    sub = table[(table["dataset"] == dataset) & (table["algorithm"] == algorithm)]
    sub = sub.sort_values("n")
    return list(sub["n"]), list(sub["comparisons"])


def q_series(table: pd.DataFrame, dataset: str, algorithm: str) -> tuple[list[int], list[float]]:
    """Ряд (n, q), где q = comparisons/(n·lg n); сетка уже проверена."""
    ns, ys = series(table, dataset, algorithm)
    return ns, [y / (n * np.log2(n)) for n, y in zip(ns, ys)]
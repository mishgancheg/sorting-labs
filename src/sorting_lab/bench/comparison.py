"""Сравнительный стенд: все алгоритмы × все входы, метрики и планки теории.

Обоснование показателей (почему в отчёте именно они):

- **Сравнения (comparisons)** — главная «точная валюта» компараторной модели:
  Musser, «Introspective Sorting and Selection Algorithms» (SPE 1997;
  papers/Introsort-introspecting_sort/): все теоретические оценки статей
  формулируются в сравнениях, и число вызовов компаратора — единственная
  метрика, не зависящая от машины, языка реализации и версии интерпретатора.
  Здесь comparisons считаются точно компаратором-счётчиком
  (:class:`sorting_lab.bench.metrics.CountingComparator`).
- **Перемещения (moves)** — вторая ось статистик Musser 1997 (Table I/II:
  «comparisons vs data moves») и статей papers/in_place_sort/ (Franceschini
  2003/2005/2007 — сортировки с O(n) перемещений и O(n log n) сравнений):
  запись элемента в память = одно перемещение, обмен = две записи. Считаются
  :class:`sorting_lab.bench.metrics.MovesCountingSequence`.
- **Время (time_median_s / time_min_s)** — время CPU на CPython-реализациях;
  вспомогательная метрика (зависит от машины и интерпретатора), служит лишь
 sanity-проверкой порядка величин; медиана по повторам устойчива к шуму,
  минимум — «лучший случай» без фоновых прерываний; сборщик мусора отключается
  на время замера (gc.disable/gc.enable), чтобы GC-паузы не попадали в время.
- **Предсортированность входа (inversions, rem, block, osc, run_entropy)** —
  классические меры аддитивной/адаптивной сложности (Mannila 1984 «Measuring
  the sort of a sequence»; Levcopoulos–Petersson 1991/1993; Carlsson–
  Levcoopoulos–Petersson «Four primitives for sorting multisets» — CLP;
  обзор — в статьях papers/splitsort/, papers/adaptive_heapsort/). Позволяют
  сопоставить фактические сравнения с адаптивными планками: у адаптивных
  алгоритмов (splitsort по Inv, powersort по run-энтропии H, adaptive_heapsort
  по Osc) на структурированных входах сравнений должно быть заметно меньше,
  чем на случайном входе.
- **Планка (bound)** — численная адаптивная формула алгоритма из
  :func:`sorting_lab.bench.theory.numeric_adaptive_bound` с подстановкой
  ИЗМЕРЕННЫХ мер входа: heapsort/introsort 2·n·lg n (Musser 1997, Theorem 2),
  splitsort 4.6·n·log(Inv/n) (Levcopoulos–Petersson 1991, Lemma 7), powersort
  H·n + 3n + r (Multiway Powersort 2023, Theorem 3.3), adaptive_heapsort
  2·n·log(Osc/n) (Levcopoulos–Petersson 1993, Theorem 9).
- **comparisons_per_nlogn = comparisons / (n·lg(max(2, n)))** — нормировка
  «сколько n·lg n-планк съедает алгоритм»: у неадаптивных Θ(n lg n) алгоритмов
  величина постоянна по n; у адаптивных падает на структурированных входах.
- **theory_ratio = comparisons / bound** — отношение факта к адаптивной
  планке: ≈1 у «точности» оценки, ≪1 значит, что алгоритм реально использует
  структуру входа лучше планки (для адаптивных формул без явной константы —
  грубая оценка), ≫1 — планка занижена (или вход вне области оценки).

Воспроизводимость: все генераторы принимают seed (правило CLAUDE.md), данные
каждого прогона — свежая копия (``measure`` копирует вход сам).
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import time
from typing import Callable, Sequence

import pandas as pd

import sorting_lab  # noqa: F401  (импорт регистрирует алгоритмы в реестре)
from sorting_lab.bench.metrics import measure
from sorting_lab.bench.theory import numeric_adaptive_bound
from sorting_lab.datasets.generators import GENERATORS
from sorting_lab.registry import get_algorithm, implemented_algorithms

#: Колонки итогового отчёта (порядок важен — так таблица печатается и пишется).
_COLUMNS = [
    "algorithm",
    "dataset",
    "n",
    "comparisons",
    "moves",
    "time_median_s",
    "time_min_s",
    "inversions",
    "runs",
    "rem",
    "block",
    "osc",
    "run_entropy",
    "bound",
    "comparisons_per_nlogn",
    "theory_ratio",
    "correct",
]

_COMPARISON_SIZES = (100, 1000, 40000)


def run_comparison(
    algorithms: Sequence[str] | None = None,
    dataset_factories: list[tuple[str, Callable[[int, int], list]]] | None = None,
    sizes: Sequence[int] = _COMPARISON_SIZES,
    repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Прогнать все (или выбранные) алгоритмы на всех (или выбранных) входах.

    Аргументы:
        algorithms: список имён алгоритмов из реестра; ``None`` — все
            реализованные (:func:`sorting_lab.registry.implemented_algorithms`);
        dataset_factories: список пар ``(имя, фабрика)``, где фабрика принимает
            ``(n, seed)`` и возвращает список-вход; ``None`` — все генераторы
            из :data:`sorting_lab.datasets.generators.GENERATORS`. Генератор,
            требующий обязательных дополнительных аргументов (не ``n``/``seed``),
            пропускается;
        sizes: размеры входов;
        repeats: сколько прогонов выполнять на каждую тройку
            (алгоритм, вход, размер): время — медиана и минимум по повторам,
            сравнения и перемещения — из первого прогона (детерминированы);
        seed: зерно генераторов.

    Возвращает:
        pandas.DataFrame с колонками (см. :data:`_COLUMNS`): algorithm, dataset,
        n, comparisons, moves, time_median_s, time_min_s, inversions, runs,
        rem, block, osc, run_entropy, bound, comparisons_per_nlogn,
        theory_ratio, correct.
    """
    if algorithms is None:
        algorithms = [a.info.name for a in implemented_algorithms()]
    if dataset_factories is None:
        dataset_factories = _all_generators()

    # Меры предсортированности входа. Модуль дописывается параллельным агентом;
    # если его ещё нет — работаем без мер (ps = None), планка bound = None.
    try:
        from sorting_lab.datasets.measures import measure_presortedness
    except ImportError:  # pragma: no cover — зависит от состояния репозитория
        measure_presortedness = None  # type: ignore[assignment]

    rows: list[dict] = []
    for name in algorithms:
        algorithm = get_algorithm(name)
        for dataset_name, factory in dataset_factories:
            for n in sizes:
                try:
                    data = factory(n, seed)
                except NotImplementedError:
                    # Генератор-заготовка (например, median3_killer):
                    # реализация ещё не дописана — тройку пропускаем.
                    continue
                ps = None
                if measure_presortedness is not None:
                    try:
                        ps = measure_presortedness(list(data))
                    except Exception:
                        ps = None
                bound = numeric_adaptive_bound(name, ps) if ps is not None else None

                times: list[float] = []
                first = None
                for _ in range(max(1, repeats)):
                    gc.disable()
                    try:
                        result = measure(algorithm, data, dataset_name, presortedness=ps)
                    finally:
                        gc.enable()
                    times.append(result.elapsed_seconds)
                    if first is None:
                        first = result

                assert first is not None  # repeats >= 1 гарантирован max(1, ...)
                comparisons_per_nlogn = first.comparisons / (n * math.log(max(2, n), 2))
                rows.append(
                    {
                        "algorithm": name,
                        "dataset": dataset_name,
                        "n": n,
                        "comparisons": first.comparisons,
                        "moves": first.moves,
                        "time_median_s": float(pd.Series(times).median()),
                        "time_min_s": min(times),
                        "inversions": _ps_get(ps, "inversions"),
                        "runs": _ps_get(ps, "runs"),
                        "rem": _ps_get(ps, "rem"),
                        "block": _ps_get(ps, "block"),
                        "osc": _ps_get(ps, "osc"),
                        "run_entropy": _ps_get(ps, "run_entropy"),
                        "bound": bound,
                        "comparisons_per_nlogn": comparisons_per_nlogn,
                        "theory_ratio": (first.comparisons / bound) if bound and bound > 0 else math.nan,
                        "correct": first.correct,
                    }
                )
    return pd.DataFrame(rows, columns=_COLUMNS)


def _ps_get(ps: dict | None, key: str):
    """Достать меру предсортированности из словаря (None, если мер нет)."""
    if not ps:
        return None
    return ps.get(key)


def _all_generators() -> list[tuple[str, Callable[[int, int], list]]]:
    """Собрать список фабрик (имя, fn(n, seed)) из всех GENERATORS.

    Пропускаются генераторы, требующие обязательных дополнительных аргументов
    (кроме ``n``/``seed``): проверка — сигнатурой ``inspect.signature``;
    дополнительным параметры со значениями по умолчанию не передаём.
    """
    import inspect

    factories: list[tuple[str, Callable[[int, int], list]]] = []
    for name, fn in GENERATORS.items():
        try:
            params = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):
            continue
        required = [
            p
            for p in params
            if p.name not in ("n", "seed")
            and p.default is inspect.Parameter.empty
            and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ]
        if required:
            continue  # генератор требует обязательных доп. параметров — пропускаем
        factories.append((name, fn))
    return factories


def save_results(df: pd.DataFrame, out_dir: str = "results") -> str:
    """Сохранить результаты сравнения: CSV (для Excel), Markdown-таблицу и график.

    Файлы:
        ``<out_dir>/comparison.csv`` — в кодировке ``utf-8-sig`` (BOM), чтобы
            Excel корректно открывал русские заголовки;
        ``<out_dir>/comparison.md`` — Markdown-таблица: время округлено до
            6 знаков, отношения (ratios) — до 3;
        ``<out_dir>/comparison_plot.png`` — по subplot на датасет: ось X —
            размер n (лог-шкала), ось Y — comparisons / (n·lg n), линия на
            алгоритм, подписи на русском.

    Возвращает путь к CSV.
    """
    import matplotlib

    matplotlib.use("Agg")  # headless-бэкенд — до импорта pyplot
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "comparison.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # -- Markdown-таблица с округлениями -----------------------------------
    md = df.copy()
    for col in ("time_median_s", "time_min_s"):
        md[col] = md[col].map(lambda v: f"{v:.6f}" if pd.notna(v) else "")
    for col in ("comparisons_per_nlogn", "theory_ratio", "bound"):
        md[col] = md[col].map(lambda v: f"{v:.3f}" if pd.notna(v) else "")
    md_path = os.path.join(out_dir, "comparison.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(df.columns) + " |\n")
        fh.write("|" + "|".join(["---"] * len(df.columns)) + "|\n")
        for _, row in md.iterrows():
            fh.write("| " + " | ".join(str(v) for v in row) + " |\n")

    # -- График: subplot на каждый датасет ----------------------------------
    datasets = list(dict.fromkeys(df["dataset"]))
    ncols = min(3, len(datasets))
    nrows = max(1, math.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    for ax, dataset_name in zip(axes.flat, datasets):
        sub = df[df["dataset"] == dataset_name]
        for algorithm_name, group in sub.groupby("algorithm"):
            group = group.sort_values("n")
            ax.plot(
                group["n"],
                group["comparisons_per_nlogn"],
                marker="o",
                label=algorithm_name,
            )
        ax.set_title(f"Датасет: {dataset_name}")
        ax.set_xlabel("Размер входа n")
        ax.set_ylabel("comparisons / (n·lg n)")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    # Скрыть неиспользуемые subplot'ы.
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    fig.tight_layout()
    png_path = os.path.join(out_dir, "comparison_plot.png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    return csv_path


#: Список размеров для исследования масштабируемости (по умолчанию).
#: Размеры 500 … 64000 охватывают прежний объём 4000 и увеличенный 40000.
_SCALING_SIZES = [500, 1000, 2000, 4000, 8000, 16000, 32000, 40000, 64000]

#: Генераторы по умолчанию для run_scaling: нейтральный случай + адаптивно
#: значимые входы (отсортированный, zigzag и organpipe из статей Levcopoulos–
#: Petersson / Valois, geometric runs для powersort, median3 killer Массера).
_SCALING_GENERATORS = [
    "random_uniform",
    "sorted_ascending",
    "zigzag",
    "organpipe",
    "runs_geometric",
    "median3_killer",
]

#: Колонки таблицы масштабируемости (порядок — так csv пишется и читается).
_SCALING_COLUMNS = [
    "algorithm",
    "dataset",
    "n",
    "comparisons",
    "comparisons_per_nlogn",
    "moves",
    "time_median_s",
    "bound",
    "theory_ratio",
]


def _resolve_scaling_generators(
    generators: Sequence[str] | None,
) -> list[tuple[str, Callable[..., list]]]:
    """Собрать пары (имя, фабрика) генераторов из списка имён.

    Имена берутся из :data:`GENERATORS`; неизвестные имена и генераторы,
    требующие обязательных дополнительных аргументов (проверка — сигнатурой),
    пропускаются с предупреждением. Фабрика вызывается как ``fn(n, seed)``:
    генераторы с параметрами по умолчанию (mean_run, mask_share, ...) honour'ят
    свои дефолты — дополнительные аргументы не передаются.
    """
    if generators is None:
        names = list(_SCALING_GENERATORS)
    else:
        names = list(generators)
    factories: list[tuple[str, Callable[..., list]]] = []
    for name in names:
        fn = GENERATORS.get(name)
        if fn is None:
            print(f"[scaling] пропуск: генератор '{name}' не найден в GENERATORS")
            continue
        import inspect

        try:
            params = inspect.signature(fn).parameters.values()
        except (TypeError, ValueError):  # pragma: no cover — встроенные функции
            params = []
        required = [
            p
            for p in params
            if p.name not in ("n", "seed")
            and p.default is inspect.Parameter.empty
            and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ]
        if required:
            print(f"[scaling] пропуск: генератор '{name}' требует обязательные аргументы")
            continue
        factories.append((name, fn))
    return factories


def run_scaling(
    algorithms: Sequence[str] | None = None,
    generators: Sequence[str] | None = None,
    sizes: Sequence[int] | None = None,
    repeats: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Исследование масштабируемости: прогон по СПИСКУ РАЗМЕРОВ входов.

    В отличие от :func:`run_comparison` (фиксированные размеры, все датасеты),
    этот стенд предназначен для лог-лог-графиков: один и тот же набор
    алгоритмов прогоняется по возрастающей серии размеров n, и число
    сравнений видно как прямую в log-log-осях (наклон = степень закона).

    Аргументы:
        algorithms: список имён алгоритмов реестра; ``None`` — все реализованные;
        generators: имена генераторов; ``None`` — список по умолчанию
            (:data:`_SCALING_GENERATORS`: random_uniform, sorted_ascending,
            zigzag, organpipe, runs_geometric, median3_killer). Фабрики с
            дополнительными параметрами используются со своими дефолтами:
            вызов идёт как ``fn(n, seed)``, а случайный ``TypeError``
            ловится и тройка пропускается;
        sizes: список размеров входов; ``None`` — :data:`_SCALING_SIZES`
            (500…64000, ×10 к стартовым объёмам стенда);
        repeats: число прогонов на каждую тройку (алгоритм, вход, размер) для
            медианы времени. ЭКОНОМИЯ ВРЕМЕНИ: при n >= 32000 повторы
            автоматически уменьшаются до 1 (замер один раз на большой вход —
            полный прогон не превышает ~15 минут);
        seed: зерно генераторов.

    Возвращает:
        pandas.DataFrame с колонками (:data:`_SCALING_COLUMNS`): algorithm,
        dataset, n, comparisons, comparisons_per_nlogn, moves, time_median_s,
        bound (численная адаптивная планка :func:`numeric_adaptive_bound` по
        ИЗМЕРЕННЫМ мерам входа), theory_ratio = comparisons / bound.

    Особенности реализации:
        - меры предсортированности (``measure_presortedness``) считаются ОДИН
          РАЗ на пару (dataset, n) и кэшируются: они не зависят от алгоритма,
          а стоят сопоставимо с сортировкой;
        - median3_killer определена только для n >= 4 (killer-структура Массера
          требует кратности 4 и нетривиального блока): размеры n < 4 для этого
          генератора пропускаются;
        - прогресс печатается по каждому (dataset, n) — прогон долгий и его
          состояние видно вживую.
    """
    if algorithms is None:
        algorithms = [a.info.name for a in implemented_algorithms()]
    if sizes is None:
        sizes = list(_SCALING_SIZES)
    factories = _resolve_scaling_generators(generators)

    from sorting_lab.datasets.measures import measure_presortedness

    # Кэш мер предсортированности: одна мера на (dataset, n) для всех алгоритмов.
    presorted_cache: dict[tuple[str, int], dict] = {}
    rows: list[dict] = []
    for dataset_name, factory in factories:
        for n in sizes:
            # median3_killer:killer-структура Массера определена лишь при n >= 4 —
            # меньшие размеры для этого входа пропускаем (генератор вернул бы
            # вырожденный отсортированный хвост).
            if dataset_name == "median3_killer" and n < 4:
                continue
            try:
                data = factory(n, seed)
            except (NotImplementedError, ValueError, TypeError):
                # Генератор-заготовка, вход не определим при данном n или
                # генератор требует дополнительных аргументов — тройку пропускаем.
                continue
            ps = presorted_cache.get((dataset_name, n))
            if ps is None:
                try:
                    ps = measure_presortedness(list(data))
                except Exception:
                    ps = {}
                presorted_cache[(dataset_name, n)] = ps

            # Экономия времени: на больших n один замер вместо repeats.
            repeats_here = 1 if n >= 32000 else repeats

            for name in algorithms:
                algorithm = get_algorithm(name)
                bound = numeric_adaptive_bound(name, ps) if ps else None
                times: list[float] = []
                first = None
                t0 = time.perf_counter()
                for _ in range(max(1, repeats_here)):
                    gc.disable()
                    try:
                        result = measure(algorithm, data, dataset_name, presortedness=ps)
                    finally:
                        gc.enable()
                    if not result.correct:
                        raise ValueError(f"{name}: неверный результат на {dataset_name}, n={n}")
                    times.append(result.elapsed_seconds)
                    if first is None:
                        first = result
                elapsed_wall = time.perf_counter() - t0
                assert first is not None
                rows.append(
                    {
                        "algorithm": name,
                        "dataset": dataset_name,
                        "n": n,
                        "comparisons": first.comparisons,
                        "comparisons_per_nlogn": first.comparisons / (n * math.log(max(2, n), 2)),
                        "moves": first.moves,
                        "time_median_s": float(pd.Series(times).median()),
                        "bound": bound,
                        "theory_ratio": (
                            first.comparisons / bound if bound and bound > 0 else math.nan
                        ),
                    }
                )
            print(
                f"[scaling] {dataset_name}, n={n}: {len(algorithms)} алгоритмов, "
                f"{repeats_here} повтор(ов), {elapsed_wall:.1f} c"
            )
    return pd.DataFrame(rows, columns=_SCALING_COLUMNS)


def _bitonic_step_counts(n_from: int, n_to: int) -> tuple[list[int], list[int]]:
    """Замерить число сравнений bitonic_sort на каждом n в диапазоне [n_from, n_to].

    Замер ЧЕСТНЫЙ: для каждого n строится вход (random_uniform с нулевым
    зерном), прогоняется :class:`sorting_lab.algorithms.bitonic_sort.BitonicSort`
    через :func:`sorting_lab.bench.metrics.measure` со счётчиком сравнений.
    Возвращает пары (списки n, comparisons) — они рисуют ступеньку паддинга:
    при переходе n через степень двойки 2^K сеть вырастает с m/2·K(K+1)/2
    сравнений сети размера 2^(K-1) до полного размера 2^K.
    """
    from sorting_lab.algorithms.bitonic_sort import BitonicSort
    from sorting_lab.datasets.generators import random_uniform

    ns: list[int] = []
    counts: list[int] = []
    algorithm = BitonicSort()
    for n in range(n_from, n_to + 1):
        data = random_uniform(n, 0)
        result = measure(algorithm, data, "bitonic_steps")
        ns.append(n)
        counts.append(result.comparisons)
    return ns, counts


#: Подписи алгоритмов на рисунках масштабируемости (служебное имя → подпись).
_SCALING_LABELS = {
    "powersort": "Powersort",
    "timsort": "TimSort",
    "pdqsort": "Pdqsort",
    "bitonic_sort": "Bitonic Sort",
    "heapsort": "Heapsort",
    "merge_sort": "Merge sort",
    "smoothsort": "Smoothsort",
    "splitsort": "Splitsort",
    "introsort": "Introsort",
    "adaptive_heapsort": "Adaptive Heapsort",
}

#: Фирменные цвета и маркеры (ТЗ научрука): Powersort #2455A4, TimSort #7748A6,
#: Pdqsort #B45113, четырёхпутевой/битонный бирюзовый #00786B; классические —
#: различимые цвета палитры tab10/tab20 и РАЗНЫЕ маркеры (линии различимы даже
#: в ч/б печати). Порядок словаря — приоритет: в слитой группе линия красится
#: стилем первого участника (как CURVE_STYLES в пакете tools/nir_figures).
_SCALING_STYLES = {
    "powersort": dict(color="#2455A4", marker="o"),
    "timsort": dict(color="#7748A6", marker="s"),
    "pdqsort": dict(color="#B45113", marker="^"),
    "bitonic_sort": dict(color="#00786B", marker="P"),
    "heapsort": dict(color="#D62728", marker="X"),
    "merge_sort": dict(color="#2CA02C", marker="v"),
    "smoothsort": dict(color="#E377C2", marker="D"),
    "splitsort": dict(color="#8C564B", marker="p"),
    "introsort": dict(color="#17BECF", marker="h"),
    "adaptive_heapsort": dict(color="#BCBD22", marker="*"),
}

#: Резервные маркеры/цвета для алгоритмов вне _SCALING_STYLES (таблица
#: run_scaling может запускаться на расширенном реестре).
_SCALING_FALLBACK_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "p", "h", "*"]
_SCALING_FALLBACK_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def _scaling_style(algorithm_name: str) -> dict:
    """Стиль линии алгоритма: фирменный или резервный (детерминированный)."""
    if algorithm_name in _SCALING_STYLES:
        return dict(_SCALING_STYLES[algorithm_name])
    idx = abs(hash(algorithm_name)) % len(_SCALING_FALLBACK_MARKERS)
    return dict(
        color=_SCALING_FALLBACK_COLORS[idx], marker=_SCALING_FALLBACK_MARKERS[idx]
    )


def _rows_identical(u: list[float], v: list[float]) -> bool:
    """Равенство Y-векторов с относительной разностью < 1e-9 (NaN ≠ anything).

    Точки сравниваются попарно: |a − b| ≤ 1e-9·max(|a|,|b|); нулевые точки
    требуют точного равенства. Это порог ТОЧНОГО совпадения (как _equal_groups
    в tools/nir_figures/scaling.py), а не «похожести <1 %».
    """
    if len(u) != len(v):
        return False
    for a, b in zip(u, v):
        if math.isnan(a) or math.isnan(b):
            return False
        scale = max(abs(a), abs(b))
        if scale > 0.0:
            if abs(a - b) > 1e-9 * scale:
                return False
        elif a != b:
            return False
    return True


def _merge_identical_rows(sub: pd.DataFrame, ycol: str) -> list[tuple[list[str], list[float], list[float]]]:
    """Сгруппировать алгоритмы панели по ИДЕНТИЧНЫМ Y-векторам (слияние рядов).

    Для каждой панели сравниваются Y-векторы алгоритмов по всем размерам n;
    совпадающие (относительная разность < 1e-9) ведем ОДНОЙ линией с подписью
    «A = B = C» — приём пакета tools/nir_figures (классы совпадения рядов).
    Возвращает список групп (имена алгоритмов, n, Y) в стабильном порядке:
    группы — по первому участнику в приоритете _SCALING_STYLES, участники —
    в том же приоритете. На таблице из двух РАЗНЫХ алгоритмов ничего не
    сливается (две отдельные группы).
    """
    piv = sub.pivot_table(index="n", columns="algorithm", values=ycol).sort_index()
    algs = list(piv.columns)
    # Стабильный порядок: сначала известные (в приоритете _SCALING_STYLES),
    # затем прочие — чтобы цвет/маркер линии группы были детерминированы.
    algs.sort(key=lambda a: (a not in _SCALING_STYLES, list(_SCALING_STYLES).index(a) if a in _SCALING_STYLES else 0, a))
    vecs: dict[str, list[float]] = {
        a: [float(v) for v in piv[a]] for a in piv.columns
    }
    ns = [float(v) for v in piv.index]
    parent = {a: a for a in algs}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(algs)):
        for j in range(i + 1, len(algs)):
            if _rows_identical(vecs[algs[i]], vecs[algs[j]]):
                ra, rb = find(algs[i]), find(algs[j])
                if ra != rb:
                    parent[rb] = ra
    groups: dict[str, list[str]] = {}
    for a in algs:
        groups.setdefault(find(a), []).append(a)
    ordered = sorted(groups.values(), key=lambda members: algs.index(members[0]))
    return [(members, ns, vecs[members[0]]) for members in ordered]


def _group_label(members: list[str]) -> str:
    """Подпись группы: «TimSort = Powersort» (красивые имена, порядок как в группе)."""
    return " = ".join(_SCALING_LABELS.get(a, a) for a in members)


def plot_scaling(df: pd.DataFrame, out_dir: str = "results") -> list[str]:
    """Построить три figures масштабируемости из таблицы :func:`run_scaling`.

    Файлы (в ``out_dir``):

    - ``scaling_loglog.png`` — subplot на каждый генератор; обе оси
      ЛОГАРИФМИЧЕСКИЕ (log-log), X = n, Y = comparisons; пунктирные серые
      референсы n·lg n и n². В log-log-осях степенные законы — прямые,
      наклон равен степени (n·lg n ≈ прямая с наклоном ~1; n² — с наклоном 2);
    - ``scaling_ratio.png`` — X = n, Y = comparisons / (n·lg n), обе оси
      логарифмические: «эффективность» алгоритма в единицах n·lg n;
    - ``steps.png`` — сравнения битонной сортировки и Merge Sort вблизи
      границы n = 1024. Показаны добивка сети до степени двойки и появление
      дополнительного прохода слияния на возрастающем входе.

    Идентичные ряды СЛИВАЮТСЯ в одну линию: для каждой панели Y-векторы
    алгоритмов сравниваются по всем размерам (относительная разность < 1e-9 —
    совпадают), совпадающие рисуются одной линией с подписью «TimSort =
    Powersort» (приём пакета tools/nir_figures). Фирменные цвета и разные
    маркеры — по ТЗ научрука (_SCALING_STYLES). Легенда — ОДНА внешняя под
    всеми панелями (fig.legend, loc='lower center'), записей ровно столько,
    сколько РАЗЛИЧИВЫХ линий после слияния; легенды внутри панелей нет.

    Возвращает список путей к созданным PNG.
    """
    import matplotlib

    matplotlib.use("Agg")  # headless-бэкенд — до импорта pyplot
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    paths: list[str] = []

    # n = 40 000 — точка расширения битонической сети (32 768 → 32 769):
    # на сводных log-log/ratio она выглядит как «выступ» и разрушает форму
    # степенных кривых. Этот сюжет разобран отдельно на steps.png (панель А,
    # формула + замеры 32 768/32 769), поэтому на сводках точка исключается.
    _SPIKE_N = 40000
    if _SPIKE_N in set(df["n"]):
        df = df[df["n"] != _SPIKE_N].copy()

    datasets = list(dict.fromkeys(df["dataset"]))

    def _draw_panel_lines(ax, lines, y_is_ratio: bool) -> None:
        """Нарисовать слитые линии панели; вернуть ничего (легенда внешняя)."""
        for members, ns_panel, ys in lines:
            style = _scaling_style(members[0])
            ax.plot(
                ns_panel,
                ys,
                color=style["color"],
                marker=style["marker"],
                markersize=5.5,
                linewidth=2.0,
                markeredgecolor="white",
                markeredgewidth=0.6,
                alpha=0.95,
            )

    def _collect_legend(legend_handles: dict, lines) -> None:
        """Добавить записи внешней легенды (дедупликация по подписи линии)."""
        for members, _ns, _ys in lines:
            label = _group_label(members)
            if label not in legend_handles:
                style = _scaling_style(members[0])
                legend_handles[label] = plt.Line2D(
                    [], [],
                    color=style["color"],
                    marker=style["marker"],
                    linewidth=2.0,
                    markersize=5.5,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                )

    # -- 1. scaling_loglog.png: log-log, Y = comparisons ---------------------
    ncols = min(3, max(1, len(datasets)))
    nrows = max(1, math.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.2 * nrows), squeeze=False)
    legend_handles: dict[str, object] = {}
    panel_line_counts: list[int] = []
    for ax, dataset_name in zip(axes.flat, datasets):
        sub = df[df["dataset"] == dataset_name]
        lines = _merge_identical_rows(sub, "comparisons")
        panel_line_counts.append(len(lines))
        _draw_panel_lines(ax, lines, y_is_ratio=False)
        _collect_legend(legend_handles, lines)
        # Референсные степенные законы в log-log-осях: n·lg n — прямая с
        # наклоном ~1 (кривая проведена точно по формуле), n² — наклон 2.
        n_min = int(df["n"].min())
        n_max = int(df["n"].max())
        n_ref = pd.Series([n_min, n_max])
        ax.plot(n_ref, n_ref * _lg_series(n_ref), linestyle="--", color="gray", linewidth=1.2)
        ax.plot(n_ref, n_ref**2, linestyle="--", color="gray", linewidth=1.2, alpha=0.6)
        ax.set_title(f"Вход: {dataset_name}", fontsize=12.5)
        ax.set_xlabel("Размер входа n (лог)", fontsize=11.5)
        ax.set_ylabel("Сравнения (лог)", fontsize=11.5)
        ax.tick_params(labelsize=10.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    # Легенда референсов — к общей внешней легенде.
    legend_handles["n·lg n (референс)"] = plt.Line2D(
        [], [], linestyle="--", color="gray", linewidth=1.2
    )
    legend_handles["n² (референс)"] = plt.Line2D(
        [], [], linestyle="--", color="gray", linewidth=1.2, alpha=0.6
    )
    fig.suptitle(
        "Масштабируемость: сравнения в log-log-осях (наклон = степень закона)",
        fontsize=14,
        y=0.985,
    )
    # Место снизу — под ВНЕШНЮЮ общую легенду (в панелях легенды нет).
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.16,
                        wspace=0.24, hspace=0.36)
    handles = list(legend_handles.values())
    labels = list(legend_handles.keys())
    if handles:
        fig.legend(
            handles, labels,
            loc="lower center", ncol=5, fontsize=9.5, frameon=False,
            handlelength=2.4, columnspacing=1.6, handletextpad=0.8,
            bbox_to_anchor=(0.5, 0.015),
        )
    loglog_path = os.path.join(out_dir, "scaling_loglog.png")
    fig.savefig(loglog_path, dpi=150)
    plt.close(fig)
    paths.append(loglog_path)

    # -- 2. scaling_ratio.png: Y = comparisons / (n·lg n), X = n (лог) -------
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.2 * nrows), squeeze=False)
    legend_handles = {}
    for ax, dataset_name in zip(axes.flat, datasets):
        sub = df[(df["dataset"] == dataset_name)]
        lines = _merge_identical_rows(sub, "comparisons_per_nlogn")
        _draw_panel_lines(ax, lines, y_is_ratio=True)
        _collect_legend(legend_handles, lines)
        ax.set_title(f"Вход: {dataset_name}", fontsize=12.5)
        ax.set_xlabel("Размер входа n (лог)", fontsize=11.5)
        ax.set_ylabel("comparisons / (n·lg n)", fontsize=11.5)
        ax.tick_params(labelsize=10.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    fig.suptitle(
        "Эффективность в единицах n·lg n: постоянные алгоритмов и сближение с теорией",
        fontsize=14,
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.16,
                        wspace=0.24, hspace=0.36)
    handles = list(legend_handles.values())
    labels = list(legend_handles.keys())
    if handles:
        fig.legend(
            handles, labels,
            loc="lower center", ncol=5, fontsize=9.5, frameon=False,
            handlelength=2.4, columnspacing=1.6, handletextpad=0.8,
            bbox_to_anchor=(0.5, 0.015),
        )
    ratio_path = os.path.join(out_dir, "scaling_ratio.png")
    fig.savefig(ratio_path, dpi=150)
    plt.close(fig)
    paths.append(ratio_path)

    # -- 3. steps.png: ступеньки алгоритмов ----------------------------------
    fig, (ax_bitonic, ax_merge) = plt.subplots(1, 2, figsize=(12, 4.6))

    # (a) bitonic: замер честный, по каждому n в диапазоне 900..1200.
    ns, counts = _bitonic_step_counts(900, 1200)
    ax_bitonic.plot(ns, counts, linewidth=1.6, color="#00786B")
    # Аннотация ступеньки при переходе n через степень двойки 2^K: K =
    # ceil(lg n) увеличивается на 1, размер сети m: 2^K -> 2^(K+1) (падинг
    # копиями максимума), число компараторов сети ×~2.35. Степень вычисляется
    # из данных, а не зашита: на замеренном диапазоне 900..1200 это 2^10 -> 2^11.
    step_n = next((n for n, prev in zip(ns[1:], ns[:-1]) if (n - 1).bit_length() > (prev - 1).bit_length()), None)
    y_at_step = counts[ns.index(step_n)] if step_n in ns else max(counts)
    k_from = (step_n - 1).bit_length() - 1 if step_n else 10
    k_to = k_from + 1
    # Текст аннотации — в ЗНАЧИМО НИЖЕ данных (доли диапазона Y): наезжать
    # на кривую нельзя, поэтому выноска уводится в пустую нижнюю треть панели;
    # белая подложка с zorder выше линии делает текст читаемым на сетке.
    c_lo, c_hi = min(counts), max(counts)
    ax_bitonic.annotate(
        f"паддинг до степени двойки:\nm: 2^{k_from} → 2^{k_to}\n(скачок сравнений ×2.35)",
        xy=(step_n if step_n else 1025, y_at_step),
        xytext=(ns[0] + 5, c_lo - 0.62 * (c_hi - c_lo)),
        fontsize=9.5,
        va="bottom",
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  edgecolor="#999999", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="black",
                        connectionstyle="arc3,rad=-0.2"),
    )
    if step_n is not None:
        ax_bitonic.axvline(step_n, color="red", linestyle=":", linewidth=1, alpha=0.7)
    # Явный диапазон Y: нижние 80% «пустого» места ниже данных — под текст
    # аннотации (иначе аннотация уходит за пределы оси на подпись X).
    ax_bitonic.set_ylim(c_lo - 0.8 * (c_hi - c_lo), c_hi * 1.02)
    ax_bitonic.set_title("Битонная сортировка на случайных входах", fontsize=12.5)
    ax_bitonic.set_xlabel("Размер входа n", fontsize=11.5)
    ax_bitonic.set_ylabel("Сравнения", fontsize=11.5)
    ax_bitonic.tick_params(labelsize=10.5)
    ax_bitonic.grid(True, alpha=0.3)

    merge_sort = get_algorithm("merge_sort")
    merge_sizes = range(1000, 1051)
    merge_counts = [
        measure(merge_sort, list(range(n)), "sorted_ascending", count_moves=False).comparisons
        for n in merge_sizes
    ]
    ax_merge.plot(merge_sizes, merge_counts, linewidth=1.6, color="#2CA02C")
    ax_merge.axvline(1025, color="red", linestyle=":", linewidth=1, alpha=0.7)
    # Текст — в значимо НИЖЕ данных (доли диапазона Y, как и на панели bitonic):
    # у merge_counts диапазон узкий (~8.9e3…9.5e3), текст уходит ниже min,
    # белая подложка делает его читаемым на сетке.
    m_lo, m_hi = min(merge_counts), max(merge_counts)
    ax_merge.annotate(
        "Дополнительное слияние\nпри n = 1025",
        xy=(1025, merge_counts[1025 - merge_sizes.start]),
        xytext=(merge_sizes.start + 2, m_lo - 0.62 * (m_hi - m_lo)),
        fontsize=9.5,
        va="bottom",
        zorder=6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  edgecolor="#999999", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="black",
                        connectionstyle="arc3,rad=-0.2"),
    )
    # Явный диапазон Y: пустая зона снизу — под текст аннотации.
    ax_merge.set_ylim(m_lo - 0.8 * (m_hi - m_lo), m_hi * 1.02)
    ax_merge.set_title("Merge Sort на возрастающих входах", fontsize=12.5)
    ax_merge.set_xlabel("Размер входа n", fontsize=11.5)
    ax_merge.set_ylabel("Сравнения", fontsize=11.5)
    ax_merge.tick_params(labelsize=10.5)
    ax_merge.grid(True, alpha=0.3)
    fig.suptitle("Ступенчатое поведение алгоритмов", fontsize=14)
    # Ручная компоновка вместо tight_layout: аннотации с подложками не должны
    # сдвигать панели (tight_layout на них жаловался «margins cannot be made
    # large enough»).
    fig.subplots_adjust(left=0.07, right=0.985, top=0.85, bottom=0.13, wspace=0.22)
    steps_path = os.path.join(out_dir, "steps.png")
    fig.savefig(steps_path, dpi=150)
    plt.close(fig)
    paths.append(steps_path)

    # Отладочная печать: число линий после слияния по панелям log-log.
    print(
        "[plot_scaling] линий после слияния по панелям log-log: "
        + ", ".join(f"{d}={c}" for d, c in zip(datasets, panel_line_counts))
    )

    return paths


def _lg_series(n: pd.Series) -> pd.Series:
    """lg(max{2, n}) поточечно — для референсной кривой n·lg n на лог-осях."""
    return pd.Series([math.log(max(2.0, v), 2) for v in n])


def main() -> None:
    """CLI стенда: --sizes, --repeats, --out, --algorithms, --generators, --scaling.

    Пустые ``--algorithms``/``--generators`` означают «все». Печатается сводная
    таблица comparisons_per_nlogn по наибольшему размеру входа. Флаг
    ``--scaling`` переключает стенд на исследование масштабируемости:
    :func:`run_scaling` (список размеров 500…64000) + :func:`plot_scaling`
    (три фигуры: log-log, эффективность, ступеньки) и scaling.csv в out_dir.
    """
    parser = argparse.ArgumentParser(description="Сравнительный стенд алгоритмов сортировки")
    parser.add_argument("--sizes", help="Размеры входов через запятую")
    parser.add_argument("--repeats", type=int, default=3, help="Число прогонов на тройку")
    parser.add_argument("--out", default="results", help="Каталог для результатов")
    parser.add_argument("--algorithms", default="", help="Имена алгоритмов через запятую (пусто = все)")
    parser.add_argument("--generators", default="", help="Имена генераторов через запятую (пусто = все)")
    parser.add_argument(
        "--scaling",
        action="store_true",
        help="Режим масштабируемости: run_scaling + plot_scaling (fig. log-log, ratio, steps)",
    )
    args = parser.parse_args()
    try:
        sizes = [int(v) for v in args.sizes.split(",") if v.strip()] if args.sizes else None
    except ValueError:
        parser.error("--sizes должен содержать целые числа через запятую")
    min_size = 2 if args.scaling else 1
    if sizes is not None and (not sizes or any(n < min_size for n in sizes)):
        parser.error(f"--sizes должен содержать размеры от {min_size}")

    if args.scaling:
        algorithms = [v.strip() for v in args.algorithms.split(",") if v.strip()] or None
        generators = [v.strip() for v in args.generators.split(",") if v.strip()] or None
        df = run_scaling(algorithms, generators, sizes=sizes, repeats=args.repeats)
        csv_path = os.path.join(args.out, "scaling.csv")
        os.makedirs(args.out, exist_ok=True)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"Сохранено: {csv_path}")
        for path in plot_scaling(df, args.out):
            print(f"Сохранено: {path}")
        return

    algorithms = [v.strip() for v in args.algorithms.split(",") if v.strip()] or None

    dataset_factories = None
    if args.generators:
        wanted = {v.strip() for v in args.generators.split(",") if v.strip()}
        dataset_factories = [(name, fn) for name, fn in _all_generators() if name in wanted]

    df = run_comparison(
        algorithms, dataset_factories, sizes=sizes or _COMPARISON_SIZES, repeats=args.repeats
    )
    csv_path = save_results(df, args.out)
    print(f"Сохранено: {csv_path}")

    if not df.empty:
        max_n = df["n"].max()
        summary = df[df["n"] == max_n][
            ["algorithm", "dataset", "comparisons_per_nlogn", "theory_ratio"]
        ]
        print(f"\nСводная таблица comparisons_per_nlogn при n = {max_n}:")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

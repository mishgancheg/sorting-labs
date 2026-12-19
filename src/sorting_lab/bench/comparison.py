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


def run_comparison(
    algorithms: Sequence[str] | None = None,
    dataset_factories: list[tuple[str, Callable[[int, int], list]]] | None = None,
    sizes: Sequence[int] = (100, 1000, 4000),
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
#: Объёмы ×10 к старым значениям стенда: 500 … 64000 — на таких n в
#: логарифмических осях степенные законы становятся прямыми (наклон = степень).
_SCALING_SIZES = [500, 1000, 2000, 4000, 8000, 16000, 32000, 64000]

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


def plot_scaling(df: pd.DataFrame, out_dir: str = "results") -> list[str]:
    """Построить три figures масштабируемости из таблицы :func:`run_scaling`.

    Файлы (в ``out_dir``):

    - ``scaling_loglog.png`` —subplot на каждый генератор; обе оси
      ЛОГАРИФМИЧЕСКИЕ (log-log), X = n, Y = comparisons; линия на алгоритм;
      пунктирные серые референсы n·lg n и n². В log-log-осях степенные законы
      — прямые, наклон равен степени (n·lg n ≈ прямая с наклоном ~1; n² —
      с наклоном 2): это главный график «закона степени» для отчёта;
    - ``scaling_ratio.png`` — X = n (лог-шкала), Y = comparisons / (n·lg n)
      (ЛИНЕЙНАЯ ось): «эффективность» алгоритма в единицах n·lg n — видны
      КОНСТАНТЫ алгоритмов и их сближение с теоретическими планками;
    - ``steps.png`` — ступенчатое поведение алгоритмов: (a) bitonic_sort на
      диапазоне n = 900…1200 (СТУПЕНЬКА при n = 1024: паддинг сети до
      2^ceil(lg n) скачет с 2^10 до 2^11, сравнения ×~2.35); (b) timsort и
      heapsort на размерах 1000…16000 в координатах comparisons/(n·lg n) —
      слабые ступени от дискретной структуры (minrun timsort, уровни куч
      ⌊lg n⌋).

    Возвращает список путей к созданным PNG.
    """
    import matplotlib

    matplotlib.use("Agg")  # headless-бэкенд — до импорта pyplot
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    paths: list[str] = []

    datasets = list(dict.fromkeys(df["dataset"]))

    # -- 1. scaling_loglog.png: log-log, Y = comparisons ---------------------
    ncols = min(3, max(1, len(datasets)))
    nrows = max(1, math.ceil(len(datasets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.2 * nrows), squeeze=False)
    for ax, dataset_name in zip(axes.flat, datasets):
        sub = df[df["dataset"] == dataset_name]
        for algorithm_name, group in sub.groupby("algorithm"):
            group = group.sort_values("n")
            ax.plot(
                group["n"],
                group["comparisons"],
                marker="o",
                markersize=3,
                linewidth=1.2,
                label=algorithm_name,
            )
        # Референсные степенные законы в log-log-осях: n·lg n — прямая с
        # наклоном ~1 (кривая проведена точно по формуле), n² — наклон 2.
        n_min = int(df["n"].min())
        n_max = int(df["n"].max())
        n_ref = pd.Series([n_min, n_max])
        ax.plot(n_ref, n_ref * _lg_series(n_ref), linestyle="--", color="gray", linewidth=1)
        ax.plot(n_ref, n_ref**2, linestyle="--", color="gray", linewidth=1, alpha=0.6)
        ax.set_title(f"Вход: {dataset_name}", fontsize=11)
        ax.set_xlabel("Размер входа n (лог)")
        ax.set_ylabel("Сравнения (лог)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=6.5, loc="upper left", ncol=2, framealpha=0.85)
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    # Подписи референсов — пустыми линиями в legend последнего subplot'а
    # (одна общая легенда для всех subplots).
    if datasets:
        last_ax = axes.flat[len(datasets) - 1]
        handles, labels = last_ax.get_legend_handles_labels()
        handles += [
            plt.Line2D([], [], linestyle="--", color="gray", linewidth=1),
            plt.Line2D([], [], linestyle="--", color="gray", linewidth=1, alpha=0.6),
        ]
        labels += ["n·lg n (референс)", "n² (референс)"]
        last_ax.legend(handles, labels, fontsize=6.5, loc="upper left", ncol=2, framealpha=0.85)
    fig.suptitle("Масштабируемость: сравнения в log-log-осях (наклон = степень закона)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    loglog_path = os.path.join(out_dir, "scaling_loglog.png")
    fig.savefig(loglog_path, dpi=150)
    plt.close(fig)
    paths.append(loglog_path)

    # -- 2. scaling_ratio.png: Y = comparisons / (n·lg n), X = n (лог) -------
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.2 * nrows), squeeze=False)
    for ax, dataset_name in zip(axes.flat, datasets):
        sub = df[(df["dataset"] == dataset_name)]
        for algorithm_name, group in sub.groupby("algorithm"):
            group = group.sort_values("n")
            ax.plot(
                group["n"],
                group["comparisons_per_nlogn"],
                marker="o",
                markersize=3,
                linewidth=1.2,
                label=algorithm_name,
            )
        ax.set_title(f"Вход: {dataset_name}", fontsize=11)
        ax.set_xlabel("Размер входа n (лог)")
        ax.set_ylabel("comparisons / (n·lg n)")
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6.5, loc="best", ncol=2, framealpha=0.85)
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    fig.suptitle(
        "Эффективность в единицах n·lg n: постоянные алгоритмов и сближение с теорией",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    ratio_path = os.path.join(out_dir, "scaling_ratio.png")
    fig.savefig(ratio_path, dpi=150)
    plt.close(fig)
    paths.append(ratio_path)

    # -- 3. steps.png: ступеньки алгоритмов ----------------------------------
    fig, (ax_bitonic, ax_weak) = plt.subplots(1, 2, figsize=(12, 4.6))

    # (a) bitonic: замер честный, по каждому n в диапазоне 900..1200.
    ns, counts = _bitonic_step_counts(900, 1200)
    ax_bitonic.plot(ns, counts, linewidth=1.0, color="tab:blue")
    # Аннотация ступеньки при переходе n через степень двойки 2^K: K =
    # ceil(lg n) увеличивается на 1, размер сети m: 2^K -> 2^(K+1) (падинг
    # копиями максимума), число компараторов сети ×~2.35. Степень вычисляется
    # из данных, а не зашита: на замеренном диапазоне 900..1200 это 2^10 -> 2^11.
    step_n = next((n for n, prev in zip(ns[1:], ns[:-1]) if (n - 1).bit_length() > (prev - 1).bit_length()), None)
    y_at_step = counts[ns.index(step_n)] if step_n in ns else max(counts)
    k_from = (step_n - 1).bit_length() - 1 if step_n else 10
    k_to = k_from + 1
    ax_bitonic.annotate(
        f"паддинг до степени двойки:\nm: 2^{k_from} → 2^{k_to}\n(скачок сравнений ×2.35)",
        xy=(step_n if step_n else 1025, y_at_step),
        xytext=(915, max(counts) * 0.45),
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color="black"),
    )
    if step_n is not None:
        ax_bitonic.axvline(step_n, color="red", linestyle=":", linewidth=1, alpha=0.7)
    ax_bitonic.set_title("Битонная сортировка: ступенька паддинга при n = 1024", fontsize=11)
    ax_bitonic.set_xlabel("Размер входа n")
    ax_bitonic.set_ylabel("Сравнения")
    ax_bitonic.grid(True, alpha=0.3)

    # (b) timsort + heapsort: comparisons/(n·lg n) на 9 размерах 1000..16000.
    weak_sizes = [1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000]
    weak_found = False
    for algorithm_name, color in (("timsort", "tab:green"), ("heapsort", "tab:orange")):
        sub = df[(df["algorithm"] == algorithm_name) & (df["dataset"] == "random_uniform")]
        sub = sub[sub["n"].isin(weak_sizes)].sort_values("n")
        if sub.empty:
            continue
        weak_found = True
        ax_weak.plot(
            sub["n"],
            sub["comparisons_per_nlogn"],
            marker="o",
            markersize=5,
            linewidth=1.4,
            color=color,
            label=algorithm_name,
        )
    ax_weak.set_title("Слабые ступени: timsort (minrun 32..64) и heapsort (уровни куч ⌊lg n⌋)", fontsize=11)
    ax_weak.set_xlabel("Размер входа n")
    ax_weak.set_ylabel("comparisons / (n·lg n)")
    ax_weak.grid(True, alpha=0.3)
    if weak_found:
        ax_weak.legend(fontsize=9)
    else:
        ax_weak.text(
            0.5, 0.5, "нет данных timsort/heapsort\nна размерах 1000..16000",
            transform=ax_weak.transAxes, ha="center", va="center", fontsize=9, color="gray",
        )
    fig.suptitle("Ступенчатое поведение алгоритмов", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    steps_path = os.path.join(out_dir, "steps.png")
    fig.savefig(steps_path, dpi=150)
    plt.close(fig)
    paths.append(steps_path)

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
    parser.add_argument("--sizes", default="100,1000,4000", help="Размеры входов через запятую")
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

    if args.scaling:
        algorithms = [v.strip() for v in args.algorithms.split(",") if v.strip()] or None
        generators = [v.strip() for v in args.generators.split(",") if v.strip()] or None
        sizes = [int(v) for v in args.sizes.split(",") if v.strip()] or None
        df = run_scaling(algorithms, generators, sizes=sizes, repeats=args.repeats)
        csv_path = os.path.join(args.out, "scaling.csv")
        os.makedirs(args.out, exist_ok=True)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"Сохранено: {csv_path}")
        for path in plot_scaling(df, args.out):
            print(f"Сохранено: {path}")
        return

    sizes = [int(v) for v in args.sizes.split(",") if v.strip()]
    algorithms = [v.strip() for v in args.algorithms.split(",") if v.strip()] or None

    dataset_factories = None
    if args.generators:
        wanted = {v.strip() for v in args.generators.split(",") if v.strip()}
        dataset_factories = [(name, fn) for name, fn in _all_generators() if name in wanted]

    df = run_comparison(algorithms, dataset_factories, sizes=sizes, repeats=args.repeats)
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

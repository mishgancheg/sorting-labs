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


def main() -> None:
    """CLI стенда: --sizes, --repeats, --out, --algorithms, --generators.

    Пустые ``--algorithms``/``--generators`` означают «все». Печатается сводная
    таблица comparisons_per_nlogn по наибольшему размеру входа.
    """
    parser = argparse.ArgumentParser(description="Сравнительный стенд алгоритмов сортировки")
    parser.add_argument("--sizes", default="100,1000,4000", help="Размеры входов через запятую")
    parser.add_argument("--repeats", type=int, default=3, help="Число прогонов на тройку")
    parser.add_argument("--out", default="results", help="Каталог для результатов")
    parser.add_argument("--algorithms", default="", help="Имена алгоритмов через запятую (пусто = все)")
    parser.add_argument("--generators", default="", help="Имена генераторов через запятую (пусто = все)")
    args = parser.parse_args()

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

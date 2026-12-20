"""Графики по результатам эксперимента с сортировками."""

from __future__ import annotations

from statistics import median
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if TYPE_CHECKING:
    from pathlib import Path

    from sorting_lab.bench.experiment import Observation


TITLES = {
    "random_uniform": "Случайные значения",
    "few_unique": "Пять возможных значений",
    "nearly_sorted": "Почти отсортированный",
    "sorted_ascending": "По возрастанию",
    "sorted_descending": "По убыванию",
    "sawtooth": "Пилообразный",
}
STYLES = {
    "adaptive_heapsort": {"color": "#007f66", "marker": "s"},
    "heapsort": {"color": "#303746", "marker": "x"},
    "introsort": {"color": "#aa5122", "marker": "^"},
    "powersort": {"color": "#1662a8", "marker": "o"},
    "splitsort": {"color": "#90358a", "marker": "D"},
}


def write_plots(output_dir: Path, observations: list[Observation]) -> None:
    """Построить графики роста, локальных инверсий и длин серий."""
    algorithms = list(dict.fromkeys(row.metrics.algorithm for row in observations))
    baseline = [row for row in observations if row.case.study == "baseline"]
    sizes = sorted({row.case.size for row in baseline})
    fixed_size = sizes[-1]

    figure, axes = plt.subplots(2, 3, figsize=(11, 7), sharex=True, sharey=True,
                                layout="constrained")
    for axis, (dataset, title) in zip(axes.flat, TITLES.items()):
        for algorithm in algorithms:
            rows = [row for row in baseline
                    if row.metrics.algorithm == algorithm and row.case.dataset == dataset]
            counts = [median(row.metrics.comparisons for row in rows if row.case.size == size)
                      for size in sizes]
            axis.plot(sizes, counts, label=algorithm, **STYLES.get(algorithm, {}))
        axis.set_title(title)
        axis.set_xscale("log", base=2)
        axis.set_xticks(sizes, labels=[str(size) for size in sizes])
        axis.set_yscale("log")
        axis.grid(alpha=0.25)
    figure.supxlabel("Элементов во входе")
    figure.supylabel("Сравнения")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=len(algorithms),
                  frameon=False)
    figure.savefig(output_dir / "comparisons-by-size.svg")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9.5, 5), layout="constrained")
    for algorithm in algorithms:
        local = [row for row in observations
                 if row.metrics.algorithm == algorithm and row.case.size == fixed_size
                 and row.case.dataset in {"sorted_ascending", "nearly_sorted"}]
        axis.scatter([row.inversions for row in local],
                     [row.metrics.comparisons for row in local],
                     label=algorithm, alpha=0.75, **STYLES.get(algorithm, {}))
    axis.set(title=f"Соседние обмены при n = {fixed_size}", xlabel="Фактическое число инверсий",
             ylabel="Сравнения")
    axis.grid(alpha=0.25)
    axis.legend(loc="center left", frameon=False, ncol=2)
    figure.savefig(output_dir / "comparisons-by-inversions.svg")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9.5, 5), layout="constrained")
    for algorithm in algorithms:
        sweep = sorted((row for row in observations
                        if row.metrics.algorithm == algorithm and row.case.size == fixed_size
                        and row.case.dataset == "sawtooth"), key=lambda row: row.natural_runs)
        run_counts = [row.natural_runs for row in sweep]
        axis.plot(run_counts, [row.metrics.comparisons for row in sweep],
                  label=algorithm, **STYLES.get(algorithm, {}))
    axis.set(title=f"Пилообразные входы при n = {fixed_size}", ylabel="Сравнения",
             xlabel="Естественных серий во входе")
    axis.set_xscale("log", base=2)
    axis.set_xticks(run_counts, labels=[str(count) for count in run_counts])
    axis.grid(alpha=0.25)
    axis.legend(loc="upper right", frameon=False, ncol=2)
    figure.savefig(output_dir / "comparisons-by-runs.svg")
    plt.close(figure)

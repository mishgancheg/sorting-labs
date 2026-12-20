"""Воспроизводимый эксперимент по числу сравнений пяти сортировок."""

from __future__ import annotations

import argparse
import csv
from collections.abc import Iterator
from dataclasses import dataclass
from math import log2
from pathlib import Path

from sorting_lab.bench.metrics import RunMetrics, count_inversions, measure
from sorting_lab.datasets.generators import GENERATORS
from sorting_lab.registry import get_algorithm

ALGORITHM_NAMES = ("adaptive_heapsort", "heapsort", "introsort", "powersort", "splitsort")
SIZES = (256, 1024, 4096)
SEEDS = (0, 1, 2)
FIXED_SIZE = SIZES[-1]
MATCHED_INVERSIONS = 1024


@dataclass(frozen=True)
class Case:
    """Описание входа, достаточное для его повторной генерации."""

    study: str
    dataset: str
    size: int
    seed: int | None = None
    parameter: str = ""
    value: int | float | None = None

    def generate(self) -> list[int]:
        """Построить вход по описанию."""
        if self.dataset == "localized_inversions":
            # Два соседних блока по 32 значения дают 32 × 32 инверсии.
            half = 32
            return [*range(half, 2 * half), *range(half), *range(2 * half, self.size)]
        if self.dataset == "distributed_inversions":
            data = list(range(self.size))
            for i in range(0, self.size, 4):
                data[i], data[i + 1] = data[i + 1], data[i]
            return data
        kwargs = {self.parameter: self.value} if self.parameter else {}
        return GENERATORS[self.dataset](self.size, seed=self.seed or 0, **kwargs)


@dataclass(frozen=True)
class Observation:
    """Метрики одного прогона и характеристики его входа."""

    case: Case
    inversions: int
    natural_runs: int
    run_entropy: float
    metrics: RunMetrics


def experiment_cases() -> Iterator[Case]:
    """Перечислить входы плана, повторно используя общие контрольные точки."""
    for size in SIZES:
        yield Case("baseline", "sorted_ascending", size)
        yield Case("baseline", "sorted_descending", size)
        yield Case("baseline", "sawtooth", size, parameter="teeth", value=10)
        for seed in SEEDS:
            yield Case("baseline", "random_uniform", size, seed)
            yield Case("baseline", "few_unique", size, seed, "values", 5)
            yield Case("baseline", "nearly_sorted", size, seed, "disorder", 0.05)

    for disorder in (0.01, 0.15, 0.35, 0.70, 1.0):
        for seed in SEEDS:
            yield Case("local_swaps", "nearly_sorted", FIXED_SIZE, seed, "disorder", disorder)
    for teeth in (2, 4, 32, 64):
        yield Case("run_sweep", "sawtooth", FIXED_SIZE, parameter="teeth", value=teeth)
    yield Case("matched_inversions", "localized_inversions", FIXED_SIZE)
    yield Case("matched_inversions", "distributed_inversions", FIXED_SIZE)


def natural_run_lengths(data: list[int]) -> Iterator[int]:
    """Найти неперекрывающиеся монотонные серии до их удлинения вставками."""
    start = 0
    while start < len(data):
        end = start + 1
        if end < len(data):
            descending = data[end] < data[start]
            end += 1
            while end < len(data) and (data[end] < data[end - 1]) == descending:
                end += 1
        yield end - start
        start = end


def run_experiment() -> list[Observation]:
    """Прогнать все реализации на одинаковых входах и проверить результаты."""
    algorithms = [get_algorithm(name) for name in ALGORITHM_NAMES]
    observations = []
    for case in experiment_cases():
        data = case.generate()
        inversions = count_inversions(data)
        if case.study == "matched_inversions" and inversions != MATCHED_INVERSIONS:
            raise ValueError(f"Неверное число инверсий в контрольном входе {case.dataset}")
        runs = list(natural_run_lengths(data))
        entropy = sum(length / case.size * log2(case.size / length) for length in runs)
        for algorithm in algorithms:
            result = measure(algorithm, data, case.dataset)
            if not result.correct:
                raise ValueError(f"{result.algorithm} не отсортировал вход {case}")
            observations.append(Observation(case, inversions, len(runs), entropy, result))
    return observations


def write_csv(path: Path, observations: list[Observation]) -> None:
    """Сохранить исходные измерения в CSV, по строке на прогон."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "study", "dataset", "size", "seed", "parameter", "value", "algorithm",
            "inversions", "natural_runs", "run_entropy", "comparisons", "elapsed_seconds",
            "correct",
        ))
        for row in observations:
            case, result = row.case, row.metrics
            writer.writerow((
                case.study, case.dataset, case.size, case.seed, case.parameter, case.value,
                result.algorithm, row.inversions, row.natural_runs, row.run_entropy,
                result.comparisons, result.elapsed_seconds, result.correct,
            ))


def main() -> None:
    """Собрать сырой CSV и графики в указанном каталоге."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("claudedocs/sorting-results"),
        help="Каталог для CSV и графиков",
    )
    args = parser.parse_args()

    from sorting_lab.bench.plots import write_plots

    observations = run_experiment()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "runs.csv", observations)
    write_plots(args.output_dir, observations)
    print(f"{len(observations)} прогонов, все результаты совпали с sorted().")
    print(args.output_dir.resolve())


if __name__ == "__main__":
    main()

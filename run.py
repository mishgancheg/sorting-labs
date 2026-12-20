"""Короткие команды для запуска из корня проекта."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def demo() -> None:
    from sorting_lab.bench.comparison import run_comparison, save_results
    from sorting_lab.datasets.generators import GENERATORS

    datasets = ("sorted_ascending", "few_unique", "random_uniform")
    results = run_comparison(
        algorithms=("timsort", "pdqsort", "smoothsort", "bitonic_sort"),
        dataset_factories=[(name, GENERATORS[name]) for name in datasets],
        sizes=(40000,),
        repeats=1,
        seed=42,
    )
    csv_path = save_results(results, str(Path(tempfile.gettempdir()) / "sorting-lab-phase2-demo"))
    print(results[["algorithm", "dataset", "comparisons", "correct"]].to_string(index=False))
    print(f"\nCSV: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Демонстрация сортировок этапа 2")
    parser.add_argument("command", choices=["demo"])
    parser.parse_args()

    venv = Path(__file__).resolve().parent / ".venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if python.is_file() and Path(sys.prefix).resolve() != venv:
        sys.exit(subprocess.call([str(python), __file__, *sys.argv[1:]]))
    demo()

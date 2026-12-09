"""Эталонная (библиотечная) сортировка ``torch.sort`` на CPU и GPU (MPS).

Что измеряет модуль: время эталонной БИБЛИОТЕЧНОЙ сортировки PyTorch
(``torch.sort`` — внутри radix sort для целых и bitonic-сеть для GPU-бэкенда
MPS) и отношение этого времени ко времени CPU-прогонов. Это СПРАВОЧНЫЙ РЯД:
сравнительный стенд проекта (``sorting_lab.bench.comparison``) измеряет
компараторные алгоритмы в компараторной модели, а ``torch.sort`` — это другой
мир (аппаратная сортировка ключей, другая память, другой параллелизм); его
строки показывают «нижнюю планку» реального времени, к которой стремятся
реализации проекта, и демонстрируют разрыв между CPU- и GPU-сортировкой.

Идея вынести замер библиотечной сортировки в отдельный стенд — из статьи
Peters, Schulz Hildebrandt, Luttenberger, «Fast in-place comparison based
sorting with CUDA: a study with bitonic sort» (2011;
papers/in_place_sort/Fast_in_place_comparison_based_sorting_with_CUDA__a
study with bitonic sort-Peters-Schulz_Hildebrandt-Luttenberger-2011.pdf):
та статья систематически замеряет сортировки на GPU (bitonic, odd-even,
sample sort и др.) и показывает, что сетевые GPU-сортировки выигрывают на
больших входах; наш замер ``torch.sort`` на MPS — современный аналог этого
эксперимента для эталонной библиотеки.

Особенности замера:

- данные — случайные int64 из 0..10^9-1 (``torch.randint`` с явным
  ``torch.Generator`` и seed — воспроизводимость по правилам CLAUDE.md);
- прогрев 1 прогон до замеров; время — ``time.perf_counter_ns`` вокруг
  ``torch.sort``; копия ``x.clone()`` создаётся ВНЕ таймера (замер только
  сортировки, без учёта аллокации/копирования входа);
- для MPS тайминг оборачивается ``torch.mps.synchronize()`` (перед стартом и
  после) — без неё измеряется только время ПОСТАНОВКИ задачи в очередь, а не
  её выполнения;
- MPS и int64: поддержка ``torch.sort`` для int64 на MPS проверена пробным
  прогоном (try/except). Если int64 не поддерживается — пробуем float32
  (``x.float()``; в колонку ``note`` попадает пометка). Если не поддерживается
  и это — строка MPS не добавляется.

Если MPS недоступен (нет сборку torch с MPS / нет устройства) — возвращается
таблица только с CPU-строками; ``speedup_mps`` остаётся пустой.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Sequence

import pandas as pd
import torch

#: Колонки итоговой таблицы.
_COLUMNS = ["n", "device", "time_median_s", "time_min_s", "speedup_mps", "note"]


def _time_sort_cpu(x: torch.Tensor, repeats: int) -> list[float]:
    """Замерить время ``torch.sort(x)`` на CPU (секунды, по повторам).

    Копия ``x.clone()`` создаётся вне таймера: замер захватывает только
    сортировку, без аллокации и копирования входа.
    """
    times: list[float] = []
    # Прогрев: первые прогоны включают ленивую инициализацию бэкенда.
    torch.sort(x.clone())
    for _ in range(repeats):
        work = x.clone()  # вне таймера
        start = time.perf_counter_ns()
        torch.sort(work)
        times.append((time.perf_counter_ns() - start) / 1e9)
    return times


def _mps_supports(x: torch.Tensor) -> tuple[bool, str]:
    """Пробный прогон ``torch.sort`` на MPS: поддерживается ли тип входа.

    Возвращает (поддерживается, пометка). Если int64 сортируется — пометка
    пустая; если поддержка только у float32 — возвращается пометка для колонки
    ``note``; если и float32 падает — ``(False, "")``.
    """
    dev = torch.device("mps")
    try:
        torch.sort(x.to(dev))
        return True, ""
    except Exception:
        pass
    try:
        torch.sort(x.to(dev).float())
        return False, "float32 (int64 не поддержан MPS)"
    except Exception:
        return False, ""


def _time_sort_mps(x: torch.Tensor, repeats: int, cast_float: bool) -> list[float]:
    """Замерить время ``torch.sort`` на MPS (секунды, по повторам).

    Тайминг оборачивается ``torch.mps.synchronize()`` до старта и после
    завершения: MPS-операции асинхронны, без синхронизации замерил бы только
    время постановки задачи в очередь. Копия создаётся вне таймера.
    """
    dev = torch.device("mps")
    xd = x.to(dev)
    if cast_float:
        xd = xd.float()
    times: list[float] = []
    torch.mps.synchronize()
    torch.sort(xd.clone())  # прогрев
    torch.mps.synchronize()
    for _ in range(repeats):
        work = xd.clone()  # вне таймера
        torch.mps.synchronize()
        start = time.perf_counter_ns()
        torch.sort(work)
        torch.mps.synchronize()
        times.append((time.perf_counter_ns() - start) / 1e9)
    return times


def run_gpu_bench(
    sizes: Sequence[int] = (1000, 100000, 1000000),
    repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Замерить эталонную сортировку ``torch.sort`` на CPU и (если доступен) MPS.

    Аргументы:
        sizes: размеры входных массивов;
        repeats: число замеров на устройство и размер (после 1 прогрева);
        seed: зерно ``torch.Generator`` для ``torch.randint``.

    Возвращает:
        pandas.DataFrame с колонками ``n``, ``device`` ("cpu"/"mps"),
        ``time_median_s``, ``time_min_s``, ``speedup_mps`` (отношение
        медианы CPU к медиане MPS — заполняется в CPU-строке), ``note``
        (пометка «float32 (int64 не поддержан MPS)» при fallback на float32).

        Если MPS недоступен — возвращается таблица только с CPU-строками
        (``speedup_mps`` пуст); при недоступном int64 на MPS строка MPS
        не добавляется вовсе.
    """
    rows: list[dict] = []
    mps_available = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()

    for n in sizes:
        g = torch.Generator().manual_seed(seed)
        x = torch.randint(0, 10**9, (n,), generator=g, dtype=torch.int64)

        cpu_times = _time_sort_cpu(x, repeats)
        rows.append({"n": n, "device": "cpu", "note": ""})
        rows[-1]["time_median_s"] = float(pd.Series(cpu_times).median())
        rows[-1]["time_min_s"] = min(cpu_times)

        if not mps_available:
            continue

        supports_int64, note = _mps_supports(x)
        if not supports_int64 and note == "":
            continue  # MPS не поддерживает даже float32 — строку не добавляем
        cast_float = bool(note)
        try:
            mps_times = _time_sort_mps(x, repeats, cast_float)
        except Exception:
            continue  # MPS упал на реальном прогоне — строку не добавляем
        rows.append(
            {
                "n": n,
                "device": "mps",
                "time_median_s": float(pd.Series(mps_times).median()),
                "time_min_s": min(mps_times),
                "note": note,
            }
        )

    df = pd.DataFrame(rows, columns=_COLUMNS)
    # speedup = t_cpu_median / t_mps_median — заполняется в CPU-строке
    # (в строках MPS остаётся NaN: это не отдельная метрика, а отношение).
    for n in sizes:
        cpu_row = df[(df["n"] == n) & (df["device"] == "cpu")]
        mps_row = df[(df["n"] == n) & (df["device"] == "mps")]
        if cpu_row.empty:
            continue
        if mps_row.empty:
            df.loc[cpu_row.index, "speedup_mps"] = float("nan")
        else:
            t_cpu = float(cpu_row.iloc[0]["time_median_s"])
            t_mps = float(mps_row.iloc[0]["time_median_s"])
            df.loc[cpu_row.index, "speedup_mps"] = t_cpu / t_mps if t_mps > 0 else float("nan")
    df["speedup_mps"] = df["speedup_mps"].fillna(float("nan"))
    return df


def main() -> None:
    """CLI: --sizes, --repeats, --out (по умолчанию results/gpu.csv)."""
    parser = argparse.ArgumentParser(description="Эталонная сортировка torch.sort: CPU vs MPS")
    parser.add_argument("--sizes", default="1000,100000,1000000", help="Размеры входов через запятую")
    parser.add_argument("--repeats", type=int, default=5, help="Число замеров (после прогрева)")
    parser.add_argument("--out", default=os.path.join("results", "gpu.csv"), help="Путь к CSV")
    args = parser.parse_args()

    sizes = [int(v) for v in args.sizes.split(",") if v.strip()]
    df = run_gpu_bench(sizes=sizes, repeats=args.repeats)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Сохранено: {args.out}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

"""Агрегаты, отношения и парные разности для рисунков НИР.

Все формулы — из ТЗ:
- §6.1: R_C = C_case / средний(30 C_control) — сначала усреднить знаменатели,
  затем ОДНО деление (не усреднять индивидуальные отношения);
- §8.5: ΔZ = 100·(среднее Z4 / среднее Z2 − 1) % — усреднять значения,
  не проценты;
- §7.1: точная формула числа сравнений Bitonic Sort данной реализации
  C(n) = n − 1 + (m/2)·K·(K+1)/2, m = 2^K, K = (n−1).bit_length();
- §7.3: формула merge_max для возрастающего входа (проверка приложения Б);
- §9.1: контроль влияния серий при неизменных ключах (control.csv).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# §6. adverse_inputs: 15 отношений R_C.
# ---------------------------------------------------------------------------

def adverse_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Агрегировать adverse.csv в 15 наблюдаемых отношений (ТЗ §6.5).

    Порядок колонок результата: dataset, algorithm, n, C_case, C_control
    (среднее по перемешиваниям), samples (число контролей), ratio = R_C,
    pct = 100·(R_C − 1).
    """
    fields = ["dataset", "algorithm", "n"]
    g = frame.groupby(fields, sort=False)
    result = g.agg(
        C_case=("C_case", "first"),
        C_control=("C_control", "mean"),
        samples=("C_control", "size"),
    ).reset_index()
    assert len(result) == 15, f"после агрегирования ожидалось 15 строк, получено {len(result)}"
    assert result.loc[result.dataset.eq("interleaving"), "samples"].eq(1).all()
    assert result.loc[result.dataset.ne("interleaving"), "samples"].eq(30).all()
    result["ratio"] = result["C_case"] / result["C_control"]
    result["pct"] = 100.0 * (result["ratio"] - 1.0)
    return result


# ---------------------------------------------------------------------------
# §7. Формулы сетевых/слиянийных счётчиков.
# ---------------------------------------------------------------------------

def bitonic_comparisons(n: int) -> int:
    """Число сравнений Bitonic Sort данной реализации (ТЗ §7.1).

    C(n) = n − 1 + (m/2)·Σ_{j=1..K} j = n − 1 + m·K·(K+1)/4, где
    K = (n−1).bit_length(), m = 2^K. Для n < 2 счётчик равен нулю.
    """
    if n < 2:
        return 0
    n = int(n)
    k = (n - 1).bit_length()
    return n - 1 + (1 << k) * k * (k + 1) // 4


def bitonic_q(n: int) -> float:
    """Нормировка q(n) = C(n)/(n·lg n) по формуле (ТЗ §7.1); n ≥ 2."""
    return bitonic_comparisons(n) / (n * math.log2(n))


def merge_max_ascending(n: int) -> int:
    """Merge sort на возрастающем входе: число сравнений (ТЗ §7.3).

    Проход по ширинам слияния w = 1, 2, 4, … < n: каждая полная пара блоков
    расходует w сравнений; неполная пара расходует ещё w, если остаток длиннее
    w (формула проверки из приложения Б accept_nir.py). Совпадает со всеми
    51 замером jumps.csv на возрастающем массиве; для n = 1024 даёт
    10·512 = 5120, для n = 1025 — 5120 + 1024 = 6144.
    """
    k = (n - 1).bit_length()
    return sum(w * (n // (2 * w) + int(n % (2 * w) > w)) for w in (1 << j for j in range(k)))


# ---------------------------------------------------------------------------
# §8. modern_sorts: средние и Δ по pilot.csv.
# ---------------------------------------------------------------------------

#: Методы панели А в фиксированном порядке (ТЗ §4.1): «Powersort, 2»,
#: «Powersort, до 4», «TimSort», «Pdqsort»; колонки pilot.csv.
MODERN_ROWS = [
    ("Powersort, 2", "C2"),
    ("Powersort, до 4", "C4"),
    ("TimSort", "timsort"),
    ("Pdqsort", "pdqsort"),
]


def modern_summary(pilot: pd.DataFrame) -> pd.DataFrame:
    """Средние по 30 массивам каждого семейства (ТЗ §8.5).

    Строк результата: 2 семейства × 4 метода. Колонки: dataset, method,
    column, mean_C (среднее C), mean_M (среднее объёма слияний, только
    для powersort-колонок; NaN для timsort/pdqsort), samples.
    """
    rows = []
    for ds in ("random_uniform", "runs_geometric"):
        sub = pilot[pilot["dataset"] == ds]
        assert len(sub) == 30
        for label, col in MODERN_ROWS:
            entry = dict(
                dataset=ds, method=label, column=col,
                mean_C=sub[col].mean(), samples=len(sub),
            )
            if col == "C2":
                entry["mean_M"] = sub["M2"].mean()
            elif col == "C4":
                entry["mean_M"] = sub["M4"].mean()
            else:
                entry["mean_M"] = float("nan")
            rows.append(entry)
    return pd.DataFrame(rows)


def pairwise_delta(pilot: pd.DataFrame) -> pd.DataFrame:
    """ΔM и ΔC четырёхпутевого прототипа относительно двоичного (ТЗ §8.5).

    ΔZ = 100·(среднее Z4 / среднее Z2 − 1) %: усредняются ЗНАЧЕНИЯ,
    не индивидуальные проценты. Etалон: случайные −37,2 % / +2,8 %;
    серии −43,1 % / +1,8 %.
    """
    rows = []
    for ds in ("random_uniform", "runs_geometric"):
        sub = pilot[pilot["dataset"] == ds]
        dM = 100.0 * (sub["M4"].mean() / sub["M2"].mean() - 1.0)
        dC = 100.0 * (sub["C4"].mean() / sub["C2"].mean() - 1.0)
        rows.append(dict(dataset=ds, delta_M=dM, delta_C=dC))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# §9.1. Контроль влияния серий при неизменных ключах (control.csv).
# ---------------------------------------------------------------------------

CONTROL_METHODS = [
    ("Powersort, 2", "powersort"),
    ("Powersort, до 4", "C4"),
    ("TimSort", "timsort"),
    ("Pdqsort", "pdqsort"),
]


def control_summary(pilot: pd.DataFrame, control: pd.DataFrame) -> pd.DataFrame:
    """Таблица §9.1: серии против тех же ключей после перемешивания."""
    geo = {int(r["seed"]): r for _, r in pilot[pilot["dataset"] == "runs_geometric"].iterrows()}
    rows = []
    for label, col in CONTROL_METHODS:
        mean_runs = float(np.mean([g[col] for g in geo.values()]))
        mean_shuffled = float(control[f"{col}_shuffled"].mean())
        delta = 100.0 * (mean_shuffled / mean_runs - 1.0)
        fewer = int(sum(
            1 for _, r in control.iterrows() if r[f"{col}_shuffled"] < geo[int(r["seed"])][col]
        ))
        rows.append(dict(
            method=label, mean_runs=mean_runs, mean_shuffled=mean_shuffled,
            delta_pct=delta, pairs_reduced=f"{fewer} из 30",
        ))
    return pd.DataFrame(rows)


def threshold_summary(thresholds: pd.DataFrame) -> pd.DataFrame:
    """Сводка §9.2: средние C при порогах 16 и 63 по семействам."""
    rows = []
    for ds in ("random_uniform", "runs_geometric"):
        sub = thresholds[thresholds["dataset"] == ds]
        rows.append(dict(
            dataset=ds,
            tim16=sub["tim16"].mean(), power16=sub["power16"].mean(),
            tim63=sub["tim63"].mean(), power63=sub["power63"].mean(),
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# §4.2. Проверка совпадений рядов (векторы из восьми значений C).
# ---------------------------------------------------------------------------

def overlap_report(regular: pd.DataFrame) -> pd.DataFrame:
    """Совпадающие и визуально близкие ряды по векторам из 8 значений C.

    Для каждого семейства сравниваются все пары алгоритмов:
    - equal=True — векторы C совпадают во всех 8 точках (ведём одну линию);
    - near=True — расстояние между кривыми < 0,8 мм хотя бы в 4 из 8 точек
      после масштабирования (эталонная фигура 166 мм, dpi 150 — только для
      оценки; в отчёт идут и численные разности при 64 000).
    """
    rows = []
    fig_w_mm = 166.0
    # Оценка экранных масштабов: панель ~ 1/3 шириныfig, ось ~ 75 % панели.
    ax_w_mm = fig_w_mm / 3.0 * 0.72
    ax_h_mm = 60.0
    for ds in regular["dataset"].unique():
        sub = regular[regular["dataset"] == ds]
        piv = sub.pivot_table(index="n", columns="algorithm", values="comparisons").sort_index()
        algs = list(piv.columns)
        n_min, n_max = piv.index.min(), piv.index.max()
        q_min, q_max = piv.min().min(), piv.max().max()
        log_nmin, log_nmax = math.log2(n_min), math.log2(n_max)
        log_qmin, log_qmax = math.log2(q_min), math.log2(q_max)
        for i in range(len(algs)):
            for j in range(i + 1, len(algs)):
                a, b = algs[i], algs[j]
                va, vb = piv[a].to_numpy(), piv[b].to_numpy()
                equal = bool((va == vb).all())
                # расстояние в мм после лог-масштабирования (оценка осевой области)
                close = 0
                dists = []
                for n, ca, cb in zip(piv.index, va, vb):
                    xa = (math.log2(n) - log_nmin) / (log_nmax - log_nmin) * ax_w_mm
                    ya = (math.log2(ca) - log_qmin) / (log_qmax - log_qmin) * ax_h_mm
                    yb = (math.log2(cb) - log_qmin) / (log_qmax - log_qmin) * ax_h_mm
                    dists.append(abs(ya - yb))
                    if abs(ya - yb) < 0.8:
                        close += 1
                rows.append(dict(
                    dataset=ds, algorithm_a=a, algorithm_b=b, equal=equal,
                    near=close >= 4, min_dist_mm=round(min(dists), 3),
                    diff_at_64000=int(va[-1] - vb[-1]),
                ))
    report = pd.DataFrame(rows)
    return report[report["equal"] | report["near"]].reset_index(drop=True)
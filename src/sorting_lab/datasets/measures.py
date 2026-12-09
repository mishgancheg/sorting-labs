"""Меры предварительной отсортированности входных последовательностей.

Модуль собирает в одном месте все меры, к которым обращаются docstring'и
генераторов и измерительный стенд НИР. Определения и источники:

- Inv (inversions) — число инверсий; подсчёт слиянием переиспользуется из
  :func:`sorting_lab.bench.metrics.count_inversions` (Levcopoulos–Petersson:
  papers/splitsort/Splitsort_an adaptive sorting algorithm-Levcopoulos-Petersson-1991.pdf,
  papers/Exploiting few inversions when sorting__Sequential and parallel
  algorithms-Levcopoulos-Petersson-1996.pdf);
- Runs — число восходящих серий; определение Mannila (цитируется в §6
  papers/adaptive_heapsort/Adaptive_Heapsort-Levcopoulos-Petersson-1993.pdf):
  Runs(X) = #{i : x_i > x_{i+1}} + 1;
- Rem — минимальное число элементов, которые надо удалить, чтобы остаток
  был отсортирован; Rem(X) = n − LIS(X), где LIS — длиннейшая неубывающая
  подпоследовательность (определение Rem: Levcopoulos–Petersson 1991,
  papers/splitsort/...; вычисление — метод patience за O(n log n));
- Max (max_displacement) — максимум |фактическая позиция − финальная
  позиция| (определение Estivill-Castro–Wood, цитируется в §6
  Adaptive_Heapsort-Levcopoulos-Petersson-1993.pdf: «the measure Max,
  defined as the maximum distance an element is from its correct position»);
- Block — число блоков: максимальное разбиение на подряд идущие отрезки,
  которые идут подряд и в отсортированном порядке (определение
  Carlsson–Levcopoulos–Petersson, цитируется в Adaptive_Heapsort-1993, §5;
  Theorem 11: Adaptive Heapsort сортирует вход с Block(X) = b за
  O(n + b log b), что оптимально по Block);
- Osc — осцилляция: линейная формула из Adaptive_Heapsort-1993 через
  финальные позиции (ранги) элементов: Osc(X) = Σ_j (|w(j) − w(j+1)| − 1),
  отрицательные слагаемые отсекаются нулём; исходная геометрическая мера
  (Definition 1–2 того же PDF: Osc(X) = Σ_i ||Cross(x_i)||) эквивалентна
  ей с точностью до констант (Lemma 16: Osc(X) ≤ 4·Inv(X) + O(n));
- H (run_entropy) — энтропия длин восходящих серий: H = Σ_i (L_i/n)·lg(n/L_i);
  определение run-length entropy: papers/powersort/Multiway_Powersort-
  Cawley_Gelling-Nebel-Smith-Wild-2023.pdf (Section 2, «H is the run-length
  entropy»); нижняя граница Ω(n·(1+H)) — papers/On compressing permutations
  and adaptive sorting-Barbay-Navarro-2013.pdf; верхняя оценка Powersort
  «n·H + 3n сравнений» — Multiway_Powersort-...-2023.pdf.

Все функции работают за полиномиальное время; инверсии — за O(n log n)
слиянием, остальные меры — за O(n) или O(n log n) (LIS).
"""

from __future__ import annotations

import bisect
import math

from sorting_lab.bench.metrics import count_inversions


def measure_presortedness(data: list) -> dict[str, float]:
    """Полный набор мер предварительной отсортированности одной последовательности.

    Аргументы:
        data: список сравнимых элементов (обычно перестановка или
            псевдослучайный набор целых из генераторов ``generators.py``).

    Возвращает словарь ключей (все значения — float):

    - ``n`` — длина последовательности;
    - ``inversions`` — Inv(X), число инверсий (реюз
      :func:`sorting_lab.bench.metrics.count_inversions`, слияние за
      O(n log n));
    - ``runs`` — Runs(X), число восходящих серий: #{i : x_i > x_{i+1}} + 1
      (определение Mannila, цитируется в Adaptive_Heapsort-Levcopoulos-
      Petersson-1993.pdf, §6);
    - ``rem`` — Rem(X) = n − LIS(X): минимальное число удаляемых элементов,
      после удаления которых последовательность отсортирована (определение
      Rem: Levcopoulos–Petersson 1991, papers/splitsort/...; LIS —
      длиннейшая неубывающая подпоследовательность, метод patience за
      O(n log n));
    - ``max_displacement`` — Max(X) = max_i |i − rank(i)|: максимум
      |фактическая позиция − финальная позиция| (определение
      Estivill-Castro–Wood, цитируется в §6 Adaptive_Heapsort-1993);
    - ``block`` — Block(X): число блоков — максимальное разбиение на
      подряд идущие отрезки, которые идут подряд и в отсортированном
      порядке (определение Carlsson–Levcopoulos–Petersson, цитируется в
      Adaptive_Heapsort-1993, §5; Theorem 11: O(n + b log b) — оптимально);
    - ``osc`` — Osc(X) = Σ_j max(0, |rank(j) − rank(j+1)| − 1): осцилляция
      по финальным позициям (рангам) элементов — линейная формула из
      Adaptive_Heapsort-1993; rank(i) — позиция элемента data[i] в
      отсортированной копии (при равных элементах ties разрешаются
      стабильно — по исходному индексу, чтобы ранг был определён);
    - ``run_entropy`` — H = Σ_i (L_i/n)·lg(n/L_i) по длинам L_i восходящих
      серий (run-length entropy: Multiway_Powersort-...-2023.pdf,
      Section 2; нижняя граница Ω(n(1+H)) — Barbay–Navarro 2013; Powersort
      тратит ≤ n·H + 3n сравнений).

    Для пустого списка все меры, кроме ``n``, равны нулю.
    """
    n = len(data)
    if n == 0:
        return {
            "n": 0.0,
            "inversions": 0.0,
            "runs": 0.0,
            "rem": 0.0,
            "max_displacement": 0.0,
            "block": 0.0,
            "osc": 0.0,
            "run_entropy": 0.0,
        }
    ranks = _stable_ranks(data)
    lengths = _ascending_run_lengths(data)
    return {
        "n": float(n),
        # Inv — реюз существующего подсчёта слиянием из bench/metrics.py.
        "inversions": float(count_inversions(data)),
        # Runs(X) = число восходящих серий = число длин серий.
        "runs": float(len(lengths)),
        # Rem(X) = n − LIS(X) (Levcopoulos–Petersson 1991).
        "rem": float(n - _longest_nondecreasing_subsequence(data)),
        # Max(X) — Estivill-Castro–Wood (цитируется в §6 Adaptive_Heapsort-1993).
        "max_displacement": float(max(abs(i - ranks[i]) for i in range(n))),
        # Block(X) — Carlsson–Levcopoulos–Petersson (цитируется в §5 того же PDF).
        "block": float(_block_count(data)),
        # Osc(X) — линейная ранговая формула из Adaptive_Heapsort-1993.
        "osc": float(
            sum(max(0, abs(ranks[j] - ranks[j + 1]) - 1) for j in range(n - 1))
        ),
        # H — run-length entropy (Multiway Powersort 2023, Section 2).
        "run_entropy": float(
            sum((L / n) * math.log2(n / L) for L in lengths)
        ),
    }


def _ascending_run_lengths(data: list) -> list[int]:
    """Длины восходящих (неубывающих) серий входа.

    Серия закрывается на каждой строгих инверсии x_i > x_{i+1}
    (определение Mannila: число таких серий = #{i : x_i > x_{i+1}} + 1;
    цитируется в Adaptive_Heapsort-Levcopoulos-Petersson-1993.pdf, §6).
    """
    lengths: list[int] = []
    current = 1
    for i in range(len(data) - 1):
        if data[i] > data[i + 1]:
            lengths.append(current)
            current = 1
        else:
            current += 1
    lengths.append(current)
    return lengths


def _stable_ranks(data: list) -> list[int]:
    """Финальные позиции элементов: rank(i) — позиция data[i] в отсортированной копии.

    При равных элементах ties разрешаются стабильно (по исходному индексу),
    чтобы ранг был определённой функцией даже на входах с повторами
    (few_unique, onezero). Нужна для мер Max и Osc.
    """
    order = sorted(range(len(data)), key=lambda i: (data[i], i))
    ranks = [0] * len(data)
    for position, index in enumerate(order):
        ranks[index] = position
    return ranks


def _longest_nondecreasing_subsequence(data: list) -> int:
    """Длина LIS (длиннейшей неубывающей подпоследовательности), O(n log n).

    Метод patience (пересылка карт): массив ``tails``, где tails[k] —
    минимальный возможный хвост неубывающей подпоследовательности длины
    k+1; вставка через bisect_right даёт неубывающую (а не строго
    возрастающую) версию — именно она нужна для Rem: удаление всех
    элементов вне LIS оставляет отсортированный вход (определение Rem:
    Levcopoulos–Petersson 1991, papers/splitsort/...).
    """
    tails: list = []
    for value in data:
        i = bisect.bisect_right(tails, value)
        if i == len(tails):
            tails.append(value)
        else:
            tails[i] = value
    return len(tails)


def _block_count(data: list) -> int:
    """Число блоков Block(X): максимальное разбиение на contiguous-отрезки,
    которые идут подряд и в отсортированном порядке.

    Определение Carlsson–Levcopoulos–Petersson (цитируется в
    papers/adaptive_heapsort/Adaptive_Heapsort-Levcopoulos-Petersson-1993.pdf,
    §5): «let a block be a consecutive subsequence that also appears in the
    sorted sequence». Для значений без повторов отрезок является блоком
    тогда и только тогда, когда его значения — непрерывный набор целых
    (x_{i+1} = x_i + 1 продолжает блок); жадный проход даёт МАКСИМАЛЬНОЕ
    разбиение: склеить два соседних отрезка в блок нельзя, если на стыке
    нет непрерывности значений. Theorem 11 того же PDF: Adaptive Heapsort
    сортирует вход с Block(X) = b за O(n + b log b) — оптимально по Block.
    """
    if not data:
        return 0
    count = 1
    for i in range(len(data) - 1):
        if data[i + 1] != data[i] + 1:
            count += 1
    return count
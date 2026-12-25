"""Теоретические границы сложности алгоритмов проекта и подстановка мер входа.

Модуль хранит :data:`THEORETICAL_BOUNDS` — словарь «алгоритм -> формулы
сложности из статей ``papers/``» (с номерами теорем/лемм) — и функцию
:func:`numeric_adaptive_bound`, которая подставляет ИЗМЕРЕННЫЕ меры
предсортированности входа в адаптивную формулу и даёт численную планку
числа сравнений.

Источники формул (полный разбор — ``claudedocs/algorithm_analysis.md``):

- heapsort: худший/средний случай ``2*n*lg n + O(n)`` — классическая пирамидальная
  сортировка (``papers/heapsort/Heapsort-Wikipedia.pdf``); в статьях о
  перемещениях (Musser 1997, Table I) heapsort — 2.0·n·lg n сравнений;
- introsort: худший случай Θ(n·lg n) с явной константой — Musser 1997
  (``papers/Introsort-introspecting_sort/Introspective_Sorting_and_Selection_Algorithms-Musser-1997.pdf``,
  Theorem 2); верификация границы — Lammich 2020;
- splitsort: худший ``2.5*n*lg n + n/2`` (Levcopoulos–Petersson 1991, Lemma 3);
  адаптивна по Inv: ``4.6*n*log(Inv/n) + O(n)`` (Lemma 7), по Rem:
  ``5*R*lg R + O(n)`` (Lemma 4+6); итог Theorem 9;
- powersort: ``H*n + 3n + r`` (Cawley Gelling–Nebel–Smith–Wild 2023,
  Multiway Powersort, Theorem 3.3 при k=2; нижняя граница H·n − O(n) —
  Theorem 2.1 оттуда же, по Barbay–Navarro);
- adaptive_heapsort: худший ``2.5*n*lg n`` (Levcopoulos–Petersson 1993);
  адаптивна по Osc: ``O(n*log(Osc/n))`` (Theorem 9); по Block: ``O(n + b*lg b)``
  (Theorem 11); оптимальность по семи мерам — Corollary 20;
- записи для timsort / pdqsort / smoothsort / bitonic_sort — справочные,
  алгоритмы ещё не в реестре; заполнены из соответствующих статей
  (Auger–Juge–Nicaud–Pivoteau 2018; Lammich 2020; Bron–Hesselink 1991 /
  Wikipedia; Peters–Schulz Hildebrandt–Luttenberger 2011) и могут быть
  дополнены по мере появления реализаций.

Соглашение об ``lg``: везде двоичный логарифм; ``log x`` в адаптивных
формулах — ``lg(max{2, x})`` (соглашение статьи об Adaptive Heapsort,
снимающее случай нулевой меры).
"""

from __future__ import annotations

import math

#: Теоретические границы по алгоритмам реестра (и заготовка для будущих).
#: Формат записи:
#:   worst_case      — строка: формула худшего случая + номер теоремы/леммы;
#:   average_case    — строка: формула среднего случая + источник;
#:   adaptive_bound  — строка: адаптивная формула (мера — в adaptive_measure);
#:   adaptive_measure— имя меры предсортированности, на которую алгоритм
#:                     адаптивен (ключ словаря measure_presortedness);
#:   space           — строка: дополнительная память (space complexity статьи);
#:   stable          — устойчивость (сохранение порядка равных элементов);
#:   in_place        — работа на месте (без памяти O(n));
#:   source          — путь к статье-источнику в papers/.
THEORETICAL_BOUNDS: dict[str, dict] = {
    # ------------------------------------------------------------------
    # Реализованные алгоритмы (реестр sorting_lab.REGISTRY)
    # ------------------------------------------------------------------
    "heapsort": {
        "worst_case": "<= 2*n*lg n + O(n) сравнений и перемещений "
        "(классическая пирамидальная сортировка; Williams 1964; "
        "papers/heapsort/Heapsort-Wikipedia.pdf)",
        "average_case": "~ 2*n*lg n + O(n) на случайной перестановке "
        "(в статистиках Musser 1997, Table I — 2.0*n*lg n сравнений)",
        "adaptive_bound": "не адаптивен: на любом входе ~ 2*n*lg n",
        "adaptive_measure": None,
        "space": "O(1) дополнительной памяти",
        "stable": False,
        "in_place": True,
        "source": "papers/heapsort/Heapsort-Wikipedia.pdf",
    },
    "introsort": {
        "worst_case": "<= Theta(n*lg n): quicksort-часть сжигает не более "
        "2*floor(lg n) уровней, остаток досортировывается heapsort'ом; "
        "явная оценка ~ 2*n*lg n (Musser 1997, Theorem 2; уточнение Valois 2000; "
        "верификация O(n log n) — Lammich 2020)",
        "average_case": "~ 1.2*n*lg n сравнений на случайной перестановке "
        "(медиана трёх; measured 1.24*n*lg n — claudedocs/algorithm_analysis.md)",
        "adaptive_bound": "не адаптивен: входная мера на стоимость не влияет "
        "(measured 0.78*n*lg n на отсортированном входе)",
        "adaptive_measure": None,
        "space": "O(log n) стек рекурсии (лимит глубины 2*floor(lg n))",
        "stable": False,
        "in_place": True,
        "source": "papers/Introsort-introspecting_sort/Introspective_Sorting_and_Selection_Algorithms-Musser-1997.pdf",
    },
    "powersort": {
        "worst_case": "<= n*lg n + O(n) (n*lg n при k=2; "
        "Cawley Gelling–Nebel–Smith–Wild 2023, Theorem 3.3)",
        "average_case": "H*n + 3n + r, где H — энтропия длин естественных серий; "
        "нижняя граница H*n - O(n) (Theorem 2.1 Multiway Powersort 2023, "
        "по Barbay–Navarro)",
        "adaptive_bound": "H*n + 3n + r: H = sum (L_i/n)*lg(n/L_i) — энтропия "
        "распределения длин серий (run_entropy); на отсортированном входе "
        "H=0, r=1 => ровно n-1 сравнение",
        "adaptive_measure": "run_entropy",
        "space": "O(n) буфер слияния",
        "stable": True,
        "in_place": False,
        "source": "papers/powersort/Multiway_Powersort-Cawley_Gelling-Nebel-Smith-Wild-2023.pdf",
    },
    "powersort_4way": {
        "worst_case": "<= n*lg n + O(n) (n*lg n при k=4; "
        "Cawley Gelling–Nebel–Smith–Wild 2023, Theorem 3.3)",
        "average_case": "границы для ЧИСЛА СРАВНЕНИЙ C нет: Theorem 3.3 при "
        "b=4 оценивает ОБЪЁМ СЛИЯНИЙ M <= n*H/lg2(4) + 2n = n*H/2 + 2n, "
        "где H — энтропия длин ПОДГОТОВЛЕННЫХ серий (после разворота и "
        "удлинения до MIN_RUN_LEN=16), а M — сумма длин результатов всех "
        "слияний; поиск серий и вставки в M не входят, но входят в C — "
        "подставлять M в границу C нельзя",
        # Численной планки C нет: граница теоремы 3.3 — для M, не для C,
        # и H в ней берётся по ПОДГОТОВЛЕННЫМ сериям (после удлинения до
        # MIN_RUN_LEN=16), а measures.run_entropy считается по естественным.
        "adaptive_bound": None,
        "adaptive_measure": None,
        "space": "O(n) полный буфер слияния (до 4 серий за узел)",
        "stable": True,
        "in_place": False,
        "source": "papers/powersort/Multiway_Powersort-Cawley_Gelling-Nebel-Smith-Wild-2023.pdf",
    },
    "splitsort": {
        "worst_case": "<= 2.5*n*lg n + n/2 сравнений "
        "(Levcopoulos–Petersson 1991, Lemma 3)",
        "average_case": "~ 1.74*n*lg n на случайной перестановке (measured; "
        "контраст с границей 2.5 — claudedocs/algorithm_analysis.md)",
        "adaptive_bound": "C <= O(n) + min(2.5*n*lg n, 5*R*lg R, 4.6*n*log(Inv/n)); "
        "Inv-оптимальность 4.6*n*log(Inv/n) + O(n) (Lemma 7), Rem-оптимальность "
        "5*R*lg R + O(n) (Lemma 4+6), итог Theorem 9 "
        "(Levcopoulos–Petersson 1991)",
        "adaptive_measure": "Inv",
        "space": "O(n) указателей (n указателей + O(log n) рекурсия)",
        "stable": False,
        "in_place": False,
        "source": "papers/splitsort/Splitsort_an adaptive sorting algorithm-Levcopoulos-Petersson-1991.pdf",
    },
    "adaptive_heapsort": {
        "worst_case": "<= 2.5*n*lg n сравнений (Levcopoulos–Petersson 1993; "
        "против 2*n*lg n у heapsort, «на 25% дороже»)",
        "average_case": "~ 1.68*n*lg n на случайной перестановке (measured); "
        "построение декартова дерева <= 2n-3 сравнения (Lemma 6)",
        "adaptive_bound": "O(n*log(Osc/n)) сравнений, где Osc — осцилляция ломаной "
        "входа (Theorem 9); по Block: O(n + b*lg b) (Theorem 11); оптимален сразу "
        "по Osc, Block, Rem, Exc, Inv, Max, Runs (Corollary 20)",
        "adaptive_measure": "Osc",
        "space": "3n указателей (декартово дерево + куча)",
        "stable": False,
        "in_place": False,
        "source": "papers/adaptive_heapsort/Adaptive_Heapsort-Levcopoulos-Petersson-1993.pdf",
    },
    # ------------------------------------------------------------------
    # Заготовки для будущих реализаций (алгоритмов ещё нет в реестре;
    # записи справочные, могут быть дополнены по мере появления кода)
    # ------------------------------------------------------------------
    "timsort": {
        "worst_case": "<= n*ceil(lg n) сравнений на слияниях + n-1 на серию; "
        "итоговая оценка O(n*lg n) (Auger–Juge–Nicaud–Pivoteau 2018, "
        "«On the Worst Case Complexity of TimSort»)",
        "average_case": "H*n + O(n) — энтропия естественных серий (Theorem 2 "
        "там же); политика слияний по длинам даёт до +50% к H*n на спец-входах",
        "adaptive_bound": "H*n + O(n) по мерам Runs/серий; на отсортированном "
        "входе — n-1 сравнение",
        "adaptive_measure": "run_entropy",
        "space": "O(n) буфер слияния + стек O(lg n)",
        "stable": True,
        "in_place": False,
        "source": "papers/On_the_Worst_Case_Complexity_of_TimSort-Auger-Juge-Nicaud-Pivoteau-2018.pdf",
    },
    "merge_sort": {
        "worst_case": "сумма L + R - 1 по слияниям блоков длины L и R; "
        "при n = 2^k равна n*lg n - n + 1",
        "average_case": "сумма L + R - L/(R+1) - R/(L+1) по слияниям "
        "на случайной перестановке различных ключей",
        "adaptive_bound": "расписание слияний зависит только от n; на "
        "отсортированном входе число сравнений равно сумме длин левых блоков",
        "adaptive_measure": None,
        "space": "O(n) буфер слияния",
        "stable": True,
        "in_place": False,
        "source": "papers/COMPARATIVE_STUDY_OF_TWO_DIVIDE_AND_CONQUER_SORTING_ALGORITHMS__QUICKSORT_AND_MERGESORT-Oladipupo-et_al-2020.pdf; papers/Wegner-Sorting__The_Turku_Lectures-2014.pdf",
    },
    "pdqsort": {
        "worst_case": "<= n*lg n + O(n): ninther-медиана + break_patterns "
        "(перемешивание при разбиении хуже n/8) + детектор «уже разобранного» "
        "сегмента; формально верифицировано (Lammich 2020, ITP)",
        "average_case": "~ 1.39*n*lg n (супер-быстрая сортировка с ninther; "
        "уточнения — в той же статье Lammich 2020)",
        "adaptive_bound": "O(n) на уже отсортированном и все-равном входе "
        "(ветки «already sorted» и «all equal»); по числу различных значений k: "
        "O(n*k) на входе с k различными значениями (Theorem 1, Wenbin Pan–"
        "Peters «Pattern-defeating Quicksort», раздел 3.1 — pattern-defeating)",
        "adaptive_measure": "runs",
        "space": "O(log n) стек рекурсии",
        "stable": False,
        "in_place": True,
        "source": "papers/Efficient_Verified_Implementation_of_Introsort_and_Pdqsort-Lammich-2020.pdf",
    },
    "smoothsort": {
        "worst_case": "<= 2.5*n*lg n + O(n) сравнений (верхняя планка; Dijkstra "
        "1981; переиздание и оценка — Bron–Hesselink 1991, "
        "«Smoothsort revisited»; Wikipedia)",
        "average_case": "~ n*lg n на случайной перестановке (построение "
        "куч Леонардо ~ lg n сравнений на элемент + n извлечений по <= 2*lg n)",
        "adaptive_bound": "адаптивен по «локальности» входа: на почти "
        "отсортированном входе стоимость падает до ~ n (деревья Леонардо "
        "строятся почти бесплатно); формальной адаптивной границы вида "
        "f(мера) в статье нет",
        "adaptive_measure": None,
        "space": "O(1) дополнительной памяти (массив + несколько целых)",
        "stable": False,
        "in_place": True,
        "source": "papers/Smoothsort_revisited-Bron-Hesselink-1991.pdf",
    },
    "bitonic_sort": {
        "worst_case": "ТОЧНО: (m/2)*K*(K+1)/2 сравнений битонной сети + "
        "(n-1) турнир на минимум/максимум, где K = ceil(lg n), m = 2^K — "
        "размер сети после добивки (Peters–Schulz Hildebrandt–Luttenberger "
        "2011, papers/in_place_sort/Fast_in_place_comparison_based_sorting_with_CUDA__a study with bitonic sort-Peters-Schulz_Hildebrandt-Luttenberger-2011.pdf)",
        "average_case": "те же (m/2)*K*(K+1)/2 + (n-1): сеть сравнений "
        "не адаптивна, входная структура на стоимость не влияет",
        "adaptive_bound": "не адаптивен (сетевая схема фиксированной глубины)",
        "adaptive_measure": None,
        "space": "O(n) при «поглощающем» (absorbing) добивке; O(1) при on-chip "
        "варианте CUDA-статьи",
        "stable": False,
        "in_place": True,
        "source": "papers/in_place_sort/Fast_in_place_comparison_based_sorting_with_CUDA__a study with bitonic sort-Peters-Schulz_Hildebrandt-Luttenberger-2011.pdf",
    },
}


def numeric_adaptive_bound(name: str, presortedness: dict) -> float | None:
    """Численная теоретическая планка числа сравнений для входа с данной мерой.

    Подставляет ИЗМЕРЕННЫЕ значения мер предсортированности (ключи словаря:
    ``n``, ``inversions``, ``runs``, ``rem``, ``max_displacement``, ``block``,
    ``osc``, ``run_entropy`` — результат ``measure_presortedness``) в адаптивную
    формулу алгоритма ``name`` из :data:`THEORETICAL_BOUNDS` и возвращает
    ожидаемое (или верхнее) число сравнений.

    Формулы (источники — в комментариях и в :data:`THEORETICAL_BOUNDS`):

    - heapsort: ``2*n*lg n`` — классическая оценка худшего случая
      (Williams 1964; papers/heapsort/Heapsort-Wikipedia.pdf);
    - introsort: ``2*n*lg n`` — грубая верхняя планка худшего случая Θ(n·lg n)
      (Musser 1997, Theorem 2: quicksort-часть <= 2·lg n уровней, остаток —
      heapsort 2·n·lg n суммарно);
    - splitsort: ``4.6*n*log(Inv/n)`` — Inv-адаптивная оценка
      (Levcopoulos–Petersson 1991, Lemma 7; log = lg(max{2, ·}));
    - powersort: ``H*n + 3n + r`` — точная оценка Theorem 3.3
      (Multiway Powersort 2023, k=2), где H = run_entropy (энтропия серий),
      r = runs;
    - adaptive_heapsort: ``2.0*n*log(Osc/n)`` — оценка Theorem 9
      (Levcopoulos–Petersson 1993) ведущей константой 2 (в статье —
      O(n*log(k/n)) без явной константы; 2 — фактическая величина из замеров
      репозитория, см. claudedocs/algorithm_analysis.md §4.5);
    - timsort: ``H*n + n`` — энтропийная оценка + линейный член
      (Auger–Juge–Nicaud–Pivoteau 2018, Theorem 2);
    - pdqsort: при наличии ключа ``distinct`` (число различных значений k) —
      ``n*k`` (Theorem 1 Pattern-defeating Quicksort, раздел 3.1), иначе
      ``n*lg n``;
    - smoothsort: ``2.5*n*lg n`` — верхняя планка худшего случая
      (Dijkstra 1981; Bron–Hesselink 1991);
    - bitonic_sort: ``0.5*m*K*(K+1) + (n-1)`` — ТОЧНАЯ стоимость сети
      битонной сортировки + турнир, K = ceil(lg n), m = 2^K
      (Peters et al. 2011).

    Аргументы:
        name: имя алгоритма (ключ :data:`THEORETICAL_BOUNDS` или реестра);
        presortedness: словарь измеренных мер входа; обязательный ключ ``n``
            (или он берётся из ``len``), остальные — по nhużdam формулы.

    Возвращает:
        float — планка числа сравнений; None — если алгоритм неизвестен,
        ``presortedness`` пуст или нужная для формулы мера отсутствует.
        Для неадаптивных алгоритмов (heapsort, introsort, smoothsort)
        формула не зависит от мер и возвращается всегда.
    """
    if not presortedness:
        return None
    n = presortedness.get("n")
    if n is None or n <= 0:
        return None

    def _lg(x: float) -> float:
        """lg(max{2, x}) — соглашение статей (lg >= 1, ноль-защита)."""
        return math.log(max(2.0, x), 2)

    if name == "heapsort":
        # 2*n*lg n — худший/средний случай пирамидальной сортировки
        # (Williams 1964; papers/heapsort/Heapsort-Wikipedia.pdf).
        return 2.0 * n * math.log(n, 2)
    if name == "introsort":
        # 2*n*lg n — грубая верхняя планка Θ(n·lg n) худшего случая
        # (Musser 1997, Theorem 2; лимит глубины 2*floor(lg n) + heapsort-хвост).
        return 2.0 * n * math.log(n, 2)
    if name == "splitsort":
        # 4.6*n*log(Inv/n) — Inv-адаптивная оценка (Levcopoulos–Petersson 1991,
        # Lemma 7); log = lg(max{2, Inv/n}).
        inv = presortedness.get("inversions")
        if inv is None:
            return None
        return 4.6 * n * _lg(inv / n)
    if name == "powersort":
        # H*n + 3n + r — Theorem 3.3 (Multiway Powersort 2023, k=2),
        # H = run_entropy (энтропия длин серий), r = runs.
        entropy = presortedness.get("run_entropy")
        runs = presortedness.get("runs")
        if entropy is None or runs is None:
            return None
        return entropy * n + 3.0 * n + float(runs)
    if name == "adaptive_heapsort":
        # O(n*log(Osc/n)) — Theorem 9 (Levcopoulos–Petersson 1993);
        # ведущая константа 2 — из замеров репозитория
        # (algorithm_analysis.md §4.5: measured <= 2.35*n*lg n при худшем
        # Osc ~ n(n-2)/2).
        osc = presortedness.get("osc")
        if osc is None:
            return None
        return 2.0 * n * _lg(osc / n)
    if name == "timsort":
        # H*n + O(n) — энтропийная оценка (Auger–Juge–Nicaud–Pivoteau 2018,
        # Theorem 2); линейный член взят равным n.
        entropy = presortedness.get("run_entropy")
        if entropy is None:
            return None
        return entropy * n + n
    if name == "pdqsort":
        # n*k, k = число различных значений: Theorem 1 Pattern-defeating
        # Quicksort (раздел 3.1) даёт O(n*k) на входе с k различными
        # значениями; иначе классическая n*lg n.
        distinct = presortedness.get("distinct")
        if distinct is not None:
            return n * float(distinct)
        return n * math.log(n, 2)
    if name == "merge_sort":
        # На каждом проходе сливаются полные пары и, возможно, неполная пара.
        comparisons = 0
        width = 1
        while width < n:
            pairs, tail = divmod(n, 2 * width)
            comparisons += pairs * (2 * width - 1)
            if tail > width:
                comparisons += tail - 1
            width *= 2
        return float(comparisons)
    if name == "smoothsort":
        # 2.5*n*lg n — верхняя планка худшего случая (Dijkstra 1981;
        # Bron–Hesselink 1991, «Smoothsort revisited»).
        return 2.5 * n * math.log(n, 2)
    if name == "bitonic_sort":
        # ТОЧНО: (m/2)*K*(K+1)/2 сравнений сети + (n-1) турнир, где
        # K = ceil(lg n), m = 2^K — размер сети после добивки до степени
        # двойки (Peters–Schulz Hildebrandt–Luttenberger 2011).
        K = max(0, math.ceil(math.log(n, 2))) if n > 1 else 0
        m = 1 << K
        return (m / 2) * K * (K + 1) / 2 + (n - 1)
    return None

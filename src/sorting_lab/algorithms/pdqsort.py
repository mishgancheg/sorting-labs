"""Pattern-defeating Quicksort (pdqsort) по статье Orson Peters (2021).

Идея алгоритма: быстрая сортировка с набором эвристик, которые «обманывают
паттерны» входа — структуры данных, на которых обычный quicksort (и даже
introsort) деградирует. Ключевые приёмы (номера разделов — по статье):

1. Малые участки (< 24 элемента) сортируются сортировкой вставками (разделы
   2 и 5.1). Если после разбиения участок уже был разбит — «безобменное»
   (swapless) разбиение, признак почти отсортированного входа, — выполняется
   частичная сортировка вставками с ранним выходом (partial_insertion_sort,
   раздел 5.2, техника Ховарда Ханнанта): если суммарных сдвигов нужно больше
   8, попытка прерывается. Именно это даёт линейное время на отсортированных
   и почти отсортированных входах.
2. Опорный выбирается как медиана трёх, а на больших участках (> 128) —
   ninther Туки (медиана медиан трёх троек), раздел 2 статьи.
3. Разбиение — «сближающиеся указатели» (approaching pointers) по Бентли—
   Мак-Илрою: схема partition_right из Fig. 3 статьи. Опорный — медиана не
   менее чем трёх элементов участка, поэтому внутренние сканы не проверяют
   границы; в конце опорный переставляется на своё место (Fig. 2).
4. «Плохое» (высоко дисбалансное) разбиение: если одна из сторон меньше n/8,
   счётчик допущенных плохих разбиений (изначально log2 n) уменьшается; при
   исчерпании участок сортируется пирамидально (раздел 4.1, Theorem 2 —
   худший случай O(n log n)). Перед этим кандидаты опорного меняются
   местами с элементами на перцентилях 25% и 75% сторон (раздел 4.2) —
   детерминированное разрушение самоподобных паттернов.
5. Работа с равными элементами: если предшественник участка (элемент прямо
   перед ним, оставшийся от разбиения-родителя) равен выбранному опорному,
   применяется partition_left — трёхпутевое разбиение, в котором равные
   опорному элементы уходят в левую часть и больше не рекурсируются (раздел
   3, Lemma 1–4, Theorem 1). Это даёт худший случай O(n·k) для входа с k
   различными значениями. В коде метод назван partition_equal.

В отличие от introsort (papers/Introsort-introspecting_sort/), который при
исчерпании лимита глубины рекурсии молча переключается на heapsort, pdqsort
считает именно плохие разбиения (критерий точнее, чем глубина) и ломает
паттерны детерминированными перестановками кандидатов опорного, а не
рандомизацией. По бенчмаркам статьи (раздел 6) pdqsort никогда не существенно
медленнее introsort и резко быстрее на входах с малым числом различных
значений, а на отсортированных входах сопоставим с Timsort.

Ссылки на статьи в каталоге papers/:
- Pattern_defeating_Quicksort-Peters-2021.pdf — статья-источник;
- Introsort-introspecting_sort/Efficient Verified Implementation of Introsort
  and Pdqsort-Lammich-2020.pdf — верифицированная реализация pdqsort;
- Introsort-introspecting_sort/ — статьи introsort для сравнения.
"""

from __future__ import annotations

from typing import Any, MutableSequence, Tuple

from sorting_lab.algorithms.heapsort import Heapsort
from sorting_lab.base import Algorithm, AlgorithmInfo, Comparator, default_compare

#: Порог размера участка, ниже которого сортировка вставками (раздел 5 статьи
#: и эталонная реализация Peters [14]): insertion_sort_threshold = 24.
INSERTION_SORT_THRESHOLD = 24

#: Порог, выше которого опорный выбирается ninther'ом (медиана медиан трёх):
#: ninther_threshold = 128.
NINTHER_THRESHOLD = 128

#: Сколько сдвигов допускает частичная сортировка вставками (раздел 5.2):
#: partial_insertion_sort_limit = 8. Больше — участок «сломан», выходим.
PARTIAL_INSERTION_SORT_LIMIT = 8


class Pdqsort(Algorithm):
    """Pattern-defeating quicksort: быстрая сортировка с эвристиками против паттернов.

    Схема работы (Peters, 2021; разделы статьи помечены в комментариях):
    1. Участки < INSERTION_SORT_THRESHOLD сортируются сортировкой вставками.
    2. Опорный — медиана трёх / ninther на больших участках (choose_pivot).
    3. Разбиение partition_right по Fig. 3 статьи; равные опорному уходят
       вправо (само разбиение не трёхпутевое — см. раздел 3 статьи).
    4. Плохое разбиение (сторона < n/8): счётчик log2 n, при исчерпании —
       heapsort; кандидаты опорного переставляются на 25%/75%-перцентили
       сторон (break_patterns).
    5. Равный предшественник участка: partition_equal (partition_left статьи)
       — равные опорному элементы фиксируются в левой части и не рекурсируются.
    """

    def __init__(self) -> None:
        #: Паспорт алгоритма: формальные сведения из статьи-источника.
        self.info = AlgorithmInfo(
            name="pdqsort",
            full_name="Pattern-defeating Quicksort (pdqsort)",
            reference="O. R. L. Peters, 'Pattern-defeating Quicksort', "
            "arXiv:2106.05123, 2021; papers/Pattern_defeating_Quicksort-Peters-2021.pdf",
            # Формулировки — строго по теоремам статьи:
            # Theorem 2 (раздел 4.1): O(n log n) — «good partitions», «bad
            # partitions» и вырожденные случаи (heapsort) исчерпывают все
            # рекурсивные вызовы pdqsort;
            # Theorem 1 (раздел 3.1): O(n·k) для входа с k различными
            # значениями — верхняя оценка (сноска 4: при больших k остаётся
            # O(n log n));
            # раздел 5.2: возрастающие/убывающие и почти отсортированные входы
            # обрабатываются за линейное время благодаря optimistic partial
            # insertion sort на «безобменном» разбиении.
            time_complexity="O(n log n) в худшем случае (Theorem 2); "
            "O(n·k) для входа с k различными значениями (Theorem 1, верхняя "
            "оценка); O(n) на возрастающих/убывающих и почти отсортированных "
            "входах (раздел 5.2)",
            space_complexity="O(log n) — глубина рекурсии quicksort-части; "
            "дополнительной памяти нет",
            stable=False,
            in_place=True,
            notes="Медиана трёх / ninther, partition_right по Fig. 3 статьи, "
            "плохие разбиения со счётчиком log2 n и фолбэком heapsort, "
            "partition_equal для равных предшественников — как в статье и "
            "эталонной реализации [14]. Блочное (branchless) разбиение из "
            "раздела 5.3 не реализуется: это оптимизация ветвлений для C++, "
            "а не часть алгоритма.",
        )
        self._heapsort = Heapsort()

    def sort(self, data: MutableSequence[Any], compare: Comparator = default_compare) -> None:
        """Отсортировать ``data``; полное описание контракта — в ``base.Algorithm.sort``."""
        n = len(data)
        if n < 2:
            return
        # Счётчик допущенных плохих разбиений (раздел 4.1): log2 n на всё
        # дерево вызовов; в каждой ветке он уменьшается только при плохих
        # разбиениях и НЕ сбрасывается на хороших (счётчик ведётся отдельно
        # в каждой поддеревьевой ветви — сноска 5 статьи).
        self._pdqsort_loop(data, 0, n, n.bit_length() - 1, compare, leftmost=True)

    # ------------------------------------------------------------------
    # Основной цикл
    # ------------------------------------------------------------------

    def _pdqsort_loop(
        self,
        data: MutableSequence[Any],
        lo: int,
        hi: int,
        bad_allowed: int,
        compare: Comparator,
        leftmost: bool,
    ) -> None:
        """Сортировка участка ``data[lo:hi]`` с эвристиками против паттернов.

        Аргументы:
            data: сортируемый массив;
            lo, hi: границы участка (``hi`` не включается);
            bad_allowed: сколько ещё плохих разбиений допускает эта ветка
                рекурсии, прежде чем переключиться на heapsort (раздел 4.1);
            compare: компаратор сравнения элементов;
            leftmost: участок — самый левый в текущем дереве вызовов (у него
                нет предшественника, оставленного предыдущим разбиением);
                от этого зависит проверка равного предшественника.
        """
        while hi - lo > 0:
            size = hi - lo
            if size < INSERTION_SORT_THRESHOLD:
                # Разделы 2 и 5.1: малые участки добирает сортировка вставками.
                # Вариант с явной проверкой границы слева (unguarded-вариант
                # статьи опирается на сентинел data[lo - 1] и здесь не
                # используется — результат тот же).
                self._insertion_sort(data, lo, hi, compare)
                return

            # Шаг 1 (раздел 2): выбор опорного — медиана трёх или ninther;
            # медиана ставится в data[lo] и становится pivot разбиения.
            self._choose_pivot(data, lo, hi, compare)

            # Шаг 2 (раздел 3, Lemma 3–4): если предшественник участка равен
            # опорному, то (по Lemma 3) все элементы, равные опорному, лежат
            # вплотную слева от участка. Применяем partition_equal и
            # продолжаем с правой частью; левая часть состоит из равных
            # элементов, отсортирована и рекурсии не требует.
            if not leftmost and compare(data[lo - 1], data[lo]) == 0:
                lo = self._partition_equal(data, lo, hi, compare) + 1
                continue

            # Шаг 3 (Fig. 3 статьи): разбиение сближающимися указателями.
            pivot_pos, already_partitioned = self._partition_right(data, lo, hi, compare)
            l_size = pivot_pos - lo
            r_size = hi - pivot_pos - 1

            if l_size < size // 8 or r_size < size // 8:
                # Раздел 4.1: «плохое» (высоко дисбалансное) разбиение —
                # сторона меньше n/8. Уменьшаем счётчик допущенных плохих.
                bad_allowed -= 1
                if bad_allowed == 0:
                    # Слишком много плохих разбиений — гарантированные
                    # O(size log size) пирамидальной сортировкой до конца
                    # (именно этот фолбэк, а не глубина рекурсии, как в
                    # introsort, даёт худший случай O(n log n) — Theorem 2).
                    self._heapsort.sort_range(data, lo, hi, compare)
                    return
                # Раздел 4.2: меняем кандидатов опорного на элементы с
                # перцентилями 25%/75% сторон — детерминированное разрушение
                # самоподобных паттернов (break_patterns).
                self._break_patterns(data, lo, pivot_pos, hi, l_size, r_size)
            elif already_partitioned:
                # Раздел 5.2: разбиение прошло без обменов — вход почти
                # отсортирован. Пробуем частичную сортировку вставками обеих
                # частей с ранним выходом; если сдвигов было мало (≤ 8),
                # участок отсортирован и рекурсия не нужна вовсе.
                if self._partial_insertion_sort(data, lo, pivot_pos, compare) and self._partial_insertion_sort(
                    data, pivot_pos + 1, hi, compare
                ):
                    return

            # Рекурсия по левой части; правая обрабатывается следующей
            # итерацией цикла — хвостовая рекурсия исключена, как в [14].
            self._pdqsort_loop(data, lo, pivot_pos, bad_allowed, compare, leftmost)
            lo = pivot_pos + 1
            leftmost = False

    # ------------------------------------------------------------------
    # Выбор опорного
    # ------------------------------------------------------------------

    def _choose_pivot(
        self,
        data: MutableSequence[Any],
        lo: int,
        hi: int,
        compare: Comparator,
    ) -> None:
        """Поставить опорный элемент в ``data[lo]`` (медиана трёх / ninther).

        На участках длиннее NINTHER_THRESHOLD используется ninther Туки
        (раздел 2 статьи, ссылка [17]): три тройки подряд, медиана каждой,
        затем медиана трёх медиан; результат ставится в ``data[lo]``. На
        меньших участках — обычная медиана трёх (первый, средний, последний
        элемент).

        Сортировки троек выполняются перестановками, поэтому после выбора
        ``data[lo]`` содержит медиану не менее чем трёх элементов участка —
        именно это гарантирует отсутствие проверок границ во внутренних
        сканах partition_right/partition_equal (Fig. 3 статьи).
        """
        mid = lo + (hi - lo) // 2
        if hi - lo > NINTHER_THRESHOLD:
            # Три тройки: (lo, mid, hi-1), (lo+1, mid-1, hi-2), (lo+2, mid+1, hi-3).
            self._sort3(data, lo, mid, hi - 1, compare)
            self._sort3(data, lo + 1, mid - 1, hi - 2, compare)
            self._sort3(data, lo + 2, mid + 1, hi - 3, compare)
            # Медиана трёх медиан — в центр тройки, затем меняем местами с lo.
            self._sort3(data, mid - 1, mid, mid + 1, compare)
            data[lo], data[mid] = data[mid], data[lo]
        else:
            # sort3(mid, lo, hi-1): медиана трёх оказывается в data[lo].
            self._sort3(data, mid, lo, hi - 1, compare)

    @staticmethod
    def _sort3(
        data: MutableSequence[Any],
        a: int,
        b: int,
        c: int,
        compare: Comparator,
    ) -> None:
        """Расставить три позиции a, b, c по неубыванию (сеть из трёх обменов)."""
        if compare(data[b], data[a]) < 0:
            data[a], data[b] = data[b], data[a]
        if compare(data[c], data[b]) < 0:
            data[b], data[c] = data[c], data[b]
        if compare(data[b], data[a]) < 0:
            data[a], data[b] = data[b], data[a]

    # ------------------------------------------------------------------
    # Разбиения
    # ------------------------------------------------------------------

    def _partition_right(
        self,
        data: MutableSequence[Any],
        lo: int,
        hi: int,
        compare: Comparator,
    ) -> Tuple[int, bool]:
        """Разбиение участка ``data[lo:hi]`` вокруг опорного ``data[lo]``.

        Схема partition_right из Fig. 3 статьи: два указателя сближаются;
        элементы < опорного уходят влево, элементы >= опорного — вправо
        (равные намеренно попадают в правую часть — см. раздел 3 статьи).
        По завершении опорный меняется местами с ``pivot_pos`` и встаёт на
        финальное место (Fig. 2).

        Внутренние сканы не проверяют границы: ``data[lo]`` — медиана не менее
        чем трёх элементов участка, поэтому первый прямой скан гарантированно
        остановится на элементе >= опорного; в обратном скане сентинелом
        служит либо data[lo + 1] < опорного (когда он существует), либо
        пары, обмененные на предыдущих итерациях.

        Возвращает:
            pivot_pos: позиция опорного после перестановки;
            already_partitioned: был ли участок уже разбит (ни одного обмена
                не потребовалось) — признак почти отсортированного входа для
                эвристики раздела 5.2.
        """
        pivot = data[lo]
        first = lo + 1

        # Первый элемент, не меньший опорного (существование гарантирует
        # медиана не менее чем трёх элементов).
        while compare(data[first], pivot) < 0:
            first += 1

        # Первый элемент, строго меньший опорного. Поиск ограничен слева
        # только в первом сканировании: если data[lo + 1] >= опорного,
        # сентинела слева нет.
        last = hi - 1
        if first == lo + 1:
            while first < last and compare(data[last], pivot) >= 0:
                last -= 1
        else:
            while compare(data[last], pivot) >= 0:
                last -= 1

        # Указатели встретились — участок уже был разбит (swapless partition,
        # определение из Fig. 3 статьи).
        already_partitioned = first >= last

        while first < last:
            data[first], data[last] = data[last], data[first]
            # Следующие сканы сентинелятся только что сделанным обменом.
            first += 1
            while compare(data[first], pivot) < 0:
                first += 1
            last -= 1
            while compare(data[last], pivot) >= 0:
                last -= 1

        # Ставим опорный на его финальное место: pivot_pos = first - 1.
        pivot_pos = first - 1
        data[lo], data[pivot_pos] = data[pivot_pos], data[lo]
        return pivot_pos, already_partitioned

    def _partition_equal(
        self,
        data: MutableSequence[Any],
        lo: int,
        hi: int,
        compare: Comparator,
    ) -> int:
        """Трёхпутевое разбиение (partition_left в статье, раздел 3).

        Вызывается, когда ``data[lo - 1]`` равен опорному ``data[lo]``: по
        Lemma 3 все элементы, равные опорному, лежат вплотную слева от
        участка. Разбиение уносит элементы <= опорного в левую часть, а
        элементы > опорного — в правую; левая часть отсортирована (состоит
        из равных элементов, и меньше их в ней нет), поэтому рекурсия не
        нужна — это и даёт Theorem 1: каждое значение становится опорным
        максимум дважды, после чего все его вхождения на месте, и общее
        время остаётся O(n·k).

        Опорный — медиана трёх элементов участка, границные проверки не
        нужны: метод вызывается только при равном предшественнике, и по
        Lemma 3 участок имеет вид [== опорному][> опорному], а медиана трёх
        гарантирует непустоту каждой из двух зон (те же аргументы, что в
        Fig. 3 статьи). Возвращает позицию опорного после перестановки.
        """
        pivot = data[lo]
        last = hi - 1

        # Первый элемент, не больший опорного: скан идёт справа налево,
        # пока элемент строго больше опорного (медиана трёх гарантирует,
        # что такой элемент существует, либо скан остановится на самом lo).
        while compare(pivot, data[last]) < 0:
            last -= 1

        # Первый элемент, строго больший опорного: прямой скан идёт, пока
        # элемент не больше опорного. Ограничен справа только если обратный
        # скан ни разу не сдвинулся (тогда внутриучасткового сентинела нет).
        first = lo
        if last + 1 == hi:
            while first < last and compare(pivot, data[first + 1]) >= 0:
                first += 1
        else:
            while compare(pivot, data[first + 1]) >= 0:
                first += 1

        while first < last:
            data[first], data[last] = data[last], data[first]
            last -= 1
            while compare(pivot, data[last]) < 0:
                last -= 1
            first += 1
            while compare(pivot, data[first]) >= 0:
                first += 1

        # В partition_left опорный встаёт в позицию last (равные — слева от него).
        pivot_pos = last
        data[lo], data[pivot_pos] = data[pivot_pos], data[lo]
        return pivot_pos

    # ------------------------------------------------------------------
    # Детектор плохого разбиения: разрушение паттерна
    # ------------------------------------------------------------------

    def _break_patterns(
        self,
        data: MutableSequence[Any],
        lo: int,
        pivot_pos: int,
        hi: int,
        l_size: int,
        r_size: int,
    ) -> None:
        """Заменить кандидатов опорного на элементы 25%/75% сторон участка.

        Раздел 4.2 статьи: после плохого разбиения кандидаты опорного
        (крайние элементы сторон и тройки ninther'а) меняются местами с
        элементами, лежащими примерно на перцентилях 25% и 75% соответствующей
        стороны. Это полностью детерминированное «перемешивание»: оно
        разрушает самоподобные структуры, на которых quicksort зацикливается,
        и подмешивает новые кандидаты опорного в пул выбора. Обмены
        выполняются только на сторонах длиной >= INSERTION_SORT_THRESHOLD
        (на короткой стороне кандидатов опорного всё равно нет).

        Аргументы:
            lo, hi: границы исходного участка;
            pivot_pos: позиция опорного после partition_right;
            l_size, r_size: размеры левой и правой сторон.
        """
        if l_size >= INSERTION_SORT_THRESHOLD:
            # Кандидаты левой стороны (data[lo .. pivot_pos-1]): перцентиль
            # 25% — смещение l_size // 4 от края.
            data[lo], data[lo + l_size // 4] = data[lo + l_size // 4], data[lo]
            data[pivot_pos - 1], data[pivot_pos - l_size // 4] = (
                data[pivot_pos - l_size // 4],
                data[pivot_pos - 1],
            )
            if l_size > NINTHER_THRESHOLD:
                # Кандидаты ninther'а (первые три и последние три элемента
                # стороны) — тоже меняем.
                data[lo + 1], data[lo + l_size // 4 + 1] = (
                    data[lo + l_size // 4 + 1],
                    data[lo + 1],
                )
                data[lo + 2], data[lo + l_size // 4 + 2] = (
                    data[lo + l_size // 4 + 2],
                    data[lo + 2],
                )
                data[pivot_pos - 2], data[pivot_pos - l_size // 4 - 1] = (
                    data[pivot_pos - l_size // 4 - 1],
                    data[pivot_pos - 2],
                )
                data[pivot_pos - 3], data[pivot_pos - l_size // 4 - 2] = (
                    data[pivot_pos - l_size // 4 - 2],
                    data[pivot_pos - 3],
                )
        if r_size >= INSERTION_SORT_THRESHOLD:
            # Кандидаты правой стороны (data[pivot_pos+1 .. hi-1]).
            data[pivot_pos + 1], data[pivot_pos + 1 + r_size // 4] = (
                data[pivot_pos + 1 + r_size // 4],
                data[pivot_pos + 1],
            )
            data[hi - 1], data[hi - r_size // 4] = data[hi - r_size // 4], data[hi - 1]
            if r_size > NINTHER_THRESHOLD:
                data[pivot_pos + 2], data[pivot_pos + 2 + r_size // 4] = (
                    data[pivot_pos + 2 + r_size // 4],
                    data[pivot_pos + 2],
                )
                data[pivot_pos + 3], data[pivot_pos + 3 + r_size // 4] = (
                    data[pivot_pos + 3 + r_size // 4],
                    data[pivot_pos + 3],
                )
                data[hi - 2], data[hi - 1 - r_size // 4] = (
                    data[hi - 1 - r_size // 4],
                    data[hi - 2],
                )
                data[hi - 3], data[hi - 2 - r_size // 4] = (
                    data[hi - 2 - r_size // 4],
                    data[hi - 3],
                )

    # ------------------------------------------------------------------
    # Сортировки вставками
    # ------------------------------------------------------------------

    def _insertion_sort(
        self,
        data: MutableSequence[Any],
        lo: int,
        hi: int,
        compare: Comparator,
    ) -> None:
        """Сортировка вставками участка ``data[lo:hi]`` (разделы 2 и 5.1 статьи).

        Сдвиги, а не обмены: элемент вставляется серией перемещений, что
        убирает лишние перестановки (замечание статьи про «series of moves
        instead of swaps»). Первое сравнение проверяет, нужен ли сдвиг вовсе —
        для элемента, уже стоящего на месте, обменов нет.
        """
        for i in range(lo + 1, hi):
            value = data[i]
            j = i - 1
            if compare(value, data[j]) < 0:
                while j >= lo and compare(value, data[j]) < 0:
                    data[j + 1] = data[j]
                    j -= 1
                data[j + 1] = value

    def _partial_insertion_sort(
        self,
        data: MutableSequence[Any],
        lo: int,
        hi: int,
        compare: Comparator,
    ) -> bool:
        """Оптимистичная частичная сортировка вставками (раздел 5.2 статьи).

        Пытается отсортировать участок ``data[lo:hi]``, допуская суммарно не
        более PARTIAL_INSERTION_SORT_LIMIT (= 8) сдвигов. Если сдвигов
        требуется больше — участок «сломан», метод прерывается и возвращает
        False (сортировку доверит основной цикл). Если участок отсортирован
        в пределах лимита — возвращает True.

        Вызывается только после «безобменного» (already partitioned)
        разбиения: на отсортированных и почти отсортированных входах это
        завершает сортировку за O(n) без рекурсии.
        """
        limit = 0
        for i in range(lo + 1, hi):
            value = data[i]
            j = i - 1
            if compare(value, data[j]) < 0:
                while j >= lo and compare(value, data[j]) < 0:
                    data[j + 1] = data[j]
                    j -= 1
                data[j + 1] = value
                limit += i - j
            if limit > PARTIAL_INSERTION_SORT_LIMIT:
                # Слишком много исправлений — диагноз «почти отсортировано»
                # не подтвердился, отказываемся от оптимизации.
                return False
        return True
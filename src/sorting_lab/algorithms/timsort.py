"""TimSort — устойчивая адаптивная сортировка слиянием естественных run'ов.

Идея алгоритма: вход раскладывается на максимальные естественные run'ы —
неубывающие подпоследовательности, взятые как есть, и строго убывающие,
развёрнутые на месте (строгость нужна для устойчивости: равные элементы
в убывающем run'е поменяли бы порядок при развороте). Слишком короткие
run'ы искусственно удлиняются до ``minrun`` элементов сортировкой
вставками — на коротких участках она дешевле слияний. Затем run'ы
кладутся на стек, а решения о слияниях принимаются по длинам трёх
верхних run'ов (инварианты r_{i+2} > r_{i+1} + r_i и r_{i+1} > r_i,
уравнения (1)–(2) статьи Auger et al.): длины на стеке растут не
медленнее чисел Фибоначчи, высота стека ограничена логарифмом, а время
в худшем случае — O(n log n) (Теорема 1 статьи, раздел 3). В конце
стек принудительно схлопывается слияниями сверху вниз
(merge_force_collapse, алгоритм 1 статьи).

Слияние устойчивое: в буфер копируется только МЕНЬШАЯ из двух сливаемых
частей (merge_lo копирует левую при левой не больше правой, merge_hi —
правую), при равенстве элементов приоритет сохраняется за левым,
поэтому относительный порядок равных элементов не меняется.

УПРОЩЕНИЕ ОТНОСИТЕЛЬНО CPYTHON: не реализовано галопирование (galloping
mode) — переключение на пакетный выбор элементов, когда одна часть
уверенно выигрывает у другой. Галопирование влияет лишь на константу
(и на асимптотику в отдельных специальных случаях), но не на устойчивость
и не на оценку O(n log n) в худшем случае; все сравнения в любом
случае идут только через компаратор.

Ссылки на статьи в каталоге papers/:
- On_the_Worst_Case_Complexity_of_TimSort-Auger-Juge-Nicaud-Pivoteau-2018.pdf
  — доказательство O(n log n) в худшем случае; по алгоритмам 1–3 этой
    статьи сверялись главный цикл, процедура merge_collapse, инварианты
    (1)–(2) и вычисление minrun (разделы 2–4);
- papers/powersort/Multiway_Powersort-Cawley_Gelling-Nebel-Smith-Wild-2023.pdf
  — Multiway Powersort, в которой TimSort описан как предшественник
  (та же схема «естественные run'ы + стек слияний», см. раздел об
  истории алгоритма).
"""

from __future__ import annotations

from typing import Any, MutableSequence

from sorting_lab.base import Algorithm, AlgorithmInfo, Comparator, default_compare

#: Порог сдвига в merge_compute_minrun (схема CPython): пока n >= 64,
#: младшие биты числа сворачиваются в остаток r, после чего n — это
#: старшие ~6 бит исходного числа, а r — округление. Диапазон результата: 32..64.
_MERGE_THRESHOLD = 64


def _merge_compute_minrun(n: int) -> int:
    """Минимальная длина run'а по схеме CPython (функция merge_compute_minrun).

    Цикл сворачивает младшие биты числа ``n`` в остаток ``r`` (побитовое
    ИЛИ с младшим битом) и сдвигает ``n`` вправо, пока ``n >= 64``. После
    цикла ``n`` — это старшие ~6 бит исходного числа, а ``r`` содержит
    свёрнутые младшие биты; сумма ``n + r`` — округление вверх, которое
    гарантирует длину run'ов в диапазоне [32, 64]: короткий minrun даёт
    слишком много run'ов и слияний, слишком длинный — теряется адаптивность.
    Для n < 64 возвращается само n (весь вход — один run, слияний нет).
    """
    r = 0
    while n >= _MERGE_THRESHOLD:
        # Сворачиваем младший бит в r и сдвигаем n вправо.
        r |= n & 1
        n >>= 1
    return n + r


class Timsort(Algorithm):
    """Классический TimSort (питоновская версия) — устойчивая сортировка слиянием.

    Схема работы (алгоритмы 1–3 статьи Auger et al., раздел 2):
    1. Разбиение входа на естественные run'ы; строго убывающие разворачиваются,
       короткие (< minrun) удлиняются до minrun сортировкой вставками.
    2. Run'ы по очереди кладутся на стек; после каждого push вызывается
       merge_collapse — полная процедура алгоритма 2 статьи, включая
       проверку четвёртого run'а (r4 <= r3 + r2), восстанавливающую
       инвариант (1) ниже вершины стека (именно её отсутствие дало баг
       Java-версии, см. docstring _merge_collapse).
    3. Когда все run'ы розданы, стек принудительно схлопывается
       (merge_force_collapse): два верхних run'а сливаются, и так до одного.

    Упрощение: галопирование не реализовано (см. docstring модуля).
    """

    def __init__(self) -> None:
        #: Паспорт алгоритма: формальные сведения из статьи-источника.
        self.info = AlgorithmInfo(
            name="timsort",
            full_name="TimSort (Timsort)",
            reference="N. Auger, V. Jugé, C. Nicaud, C. Pivoteau, 'On the Worst-Case "
            "Complexity of TimSort', ESA 2018; "
            "papers/On_the_Worst_Case_Complexity_of_TimSort-Auger-Juge-Nicaud-"
            "Pivoteau-2018.pdf; предшественник описан в "
            "papers/powersort/Multiway_Powersort-Cawley_Gelling-Nebel-Smith-Wild-2023.pdf",
            time_complexity="O(n log n) в худшем случае (Auger et al. 2018, Thm 3.2); "
            "O(n + nH) с учётом run'ов (H — Related Entropy длин run'ов)",
            space_complexity="O(n) — буфер слияния (копируется меньшая из частей)",
            stable=True,
            in_place=False,
            notes="Классический (питоновский) вариант: minrun по схеме CPython "
            "(merge_compute_minrun, диапазон 32..64); политика слияний — "
            "полная процедура merge_collapse алгоритма 2 статьи (раздел 2), "
            "включая условие r4 <= r3 + r2, восстанавливающее инвариант (1) "
            "ниже вершины стека (исключает баг Java-версии, De Gouw et al. "
            "2015); галопирование НЕ реализовано (осознанное упрощение).",
        )

    def sort(self, data: MutableSequence[Any], compare: Comparator = default_compare) -> None:
        """Отсортировать ``data`` по неубыванию; контракт — в ``base.Algorithm.sort``.

        Реализует алгоритм 1 статьи: раскладываем вход на run'ы, кладём их
        на стек с вызовом merge_collapse после каждого push, в конце —
        merge_force_collapse.
        """
        n = len(data)
        if n < 2:
            # Пустой список и список из одного элемента уже отсортированы.
            return

        minrun = _merge_compute_minrun(n)

        # Стек run'ов: пары (начальный индекс, длина); stack[-1] — верхний run.
        # Run'ы идут в порядке возрастания позиций, поэтому более глубокий
        # run' всегда лежит левее (раньше) в data.
        stack: list[tuple[int, int]] = []

        pos = 0
        while pos < n:
            # 1. Находим естественный run, начинающийся в pos.
            run_begin, run_len = self._count_run(data, pos, n, compare)
            if run_len < minrun:
                # 2. Короткий run удлиняем до minrun сортировкой вставками
                #    (свой код по образцу _binary_insertion_sort из powersort).
                force = min(minrun, n - run_begin)
                self._binary_insertion_sort(
                    data, run_begin, run_begin + run_len, run_begin + force, compare
                )
                run_len = force

            # 3. Кладём run на стек и восстанавливаем инварианты (алгоритм 1,
            #    строка 5 статьи: merge_collapse после каждого push).
            stack.append((run_begin, run_len))
            self._merge_collapse(data, stack, compare)
            pos += run_len

        # 4. Все run'ы розданы: принудительно схлопываем стек сверху вниз
        #    (алгоритм 1, строки 6–7 статьи: merge_force_collapse).
        self._merge_force_collapse(data, stack, compare)
        # Результат — единственный run на стеке, записанный прямо в data.

    # ------------------------------------------------------------------
    # Этап 1: естественные run'ы и удлинение вставками
    # ------------------------------------------------------------------

    def _count_run(
        self,
        data: MutableSequence[Any],
        start: int,
        n: int,
        compare: Comparator,
    ) -> tuple[int, int]:
        """Найти максимальный run, начинающийся в ``start``: вернуть (начало, длина).

        Неубывающий run берётся как есть (равные элементы продолжаем
        включать). Строго убывающий разворачивается на месте: строгость
        сравнения (< 0, а не <= 0) сохраняет устойчивость — при развороте
        равные элементы не поменяют порядок, потому что в строго убывающий
        run равные элементы войти не могли.
        """
        if start + 1 >= n:
            # Остался один элемент — тривиальный run длины 1.
            return start, 1
        if compare(data[start + 1], data[start]) < 0:
            # Строго убывающий run: продолжаем, пока следующий элемент МЕНЬШЕ.
            end = start + 2
            while end < n and compare(data[end], data[end - 1]) < 0:
                end += 1
            self._reverse(data, start, end)
        else:
            # Неубывающий run: продолжаем, пока следующий элемент НЕ МЕНЬШЕ.
            end = start + 2
            while end < n and compare(data[end], data[end - 1]) >= 0:
                end += 1
        return start, end - start

    @staticmethod
    def _reverse(data: MutableSequence[Any], lo: int, hi: int) -> None:
        """Развернуть участок ``data[lo:hi]`` на месте (граница ``hi`` не включается)."""
        hi -= 1
        while lo < hi:
            data[lo], data[hi] = data[hi], data[lo]
            lo += 1
            hi -= 1

    @staticmethod
    def _binary_insertion_sort(
        data: MutableSequence[Any],
        lo: int,
        start: int,
        hi: int,
        compare: Comparator,
    ) -> None:
        """Досортировать ``data[lo:hi]`` вставками при отсортированном ``data[lo:start]``.

        Место вставки ищется двоичным поиском — O(log m) сравнений на
        элемент. Новый элемент ставится ПРАВЕЕ всех равных ему (при
        compare >= 0 граница сдвигается вправо), поэтому сортировка
        устойчива. Свой код, по образцу ``powersort._binary_insertion_sort``.
        """
        for i in range(start, hi):
            value = data[i]
            left, right = lo, i
            while left < right:
                mid = (left + right) // 2
                if compare(value, data[mid]) < 0:
                    right = mid
                else:
                    # value >= data[mid]: ищем позицию правее (устойчивость).
                    left = mid + 1
            # Сдвигаем data[left:i] на одну позицию вправо и вставляем value.
            for j in range(i, left, -1):
                data[j] = data[j - 1]
            data[left] = value

    # ------------------------------------------------------------------
    # Этап 2: политика слияний — merge_collapse (алгоритм 2 статьи)
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_collapse(
        data: MutableSequence[Any],
        stack: list[tuple[int, int]],
        compare: Comparator,
    ) -> None:
        """Восстановить инварианты (1)–(2) статьи на стеке — алгоритм 2 целиком.

        Обозначения статьи: R[1] — верхний run' стека (stack[-1]), r1 — его
        длина; аналогично R[2]/r2 = stack[-2] и R[3]/r3 = stack[-3], R[4]/r4 =
        stack[-4]. Инварианты (уравнения (1)–(2), раздел 2 статьи):
            (1) r_{i+2} > r_{i+1} + r_i — длины растут не медленнее чисел
                Фибоначчи (отсюда высота стека O(log n));
            (2) r_{i+1} > r_i — длины строго убывают снизу вверх.
        Условие слияния (алгоритм 2, строка 3) проверяется в точном порядке
        статьи для «окна» из четырёх верхних run'ов:
            (есть R[3] и  r3 <= r2 + r1)  или  (есть R[4] и  r4 <= r3 + r2);
        если оно выполнено — сливаем: при r3 < r1 run'ы R[2] и R[3]
        (stack[-3] и stack[-2]), иначе R[1] и R[2] (stack[-2] и stack[-1]).
        Иначе, если r2 <= r1 (нарушен инвариант (2) на вершине) — сливаем
        R[1] и R[2]. Иначе инварианты выполнены — выходим (строка 9: break).

        Условие r4 <= r3 + r2 (проверка ЧЕТВЁРТОГО run'а) — не декоративная
        часть: именно оно восстанавливает инвариант (1) и ГЛУЖЕ вершины
        стека. Без него инвариант (1) может нарушаться между соседними
        run'ами ниже вершины — это и есть баг, обнаруженный де Гауом и
        соавторами в Java-версии TimSort (De Gouw, Rot, de Boer, Bubel,
        Hähnle, CAV 2015, «OpenJDK's java.util.Collection.sort() is
        broken»): они построили последовательность run'ов, ронявшую
        Java-реализацию переполнением фиксированного стека. В статье
        (примечание к алгоритму 2 и раздел 5) это условие выделено как
        отсутствовавшее в оригинальной версии TimSort; исправление в Python
        (bugs.python.org issue 23515) — добавление именно его, и доказательство
        высоты стека O(log n) и худшего случая O(n log n) (алгоритм 3,
        кейсы #1–#5, Теорема 1) опирается на полный алгоритм 2.
        """
        while len(stack) > 1:
            r1 = stack[-1][1]  # длина верхнего run'а (R[1] в терминах статьи)
            r2 = stack[-2][1]  # длина второго сверху (R[2])
            r3 = stack[-3][1] if len(stack) >= 3 else None  # (R[3])
            r4 = stack[-4][1] if len(stack) >= 4 else None  # (R[4])
            # Условие слияния алгоритма 2, строка 3 (порядок проверок — как в статье).
            if (r3 is not None and r3 <= r2 + r1) or (r4 is not None and r4 <= r3 + r2):
                if r3 is not None and r3 < r1:
                    # Слияние R[2] и R[3]: второй и третий сверху (stack[-3], stack[-2]).
                    Timsort._merge_two(data, stack, -3, compare)
                else:
                    # Слияние R[1] и R[2]: два верхних (stack[-2], stack[-1]).
                    Timsort._merge_two(data, stack, -2, compare)
            elif r2 <= r1:
                # Инвариант (2) нарушен на вершине: слияние R[1] и R[2].
                Timsort._merge_two(data, stack, -2, compare)
            else:
                # Инварианты (1)–(2) выполнены — выходим (алгоритм 2, строка 9).
                break

    @staticmethod
    def _merge_force_collapse(
        data: MutableSequence[Any],
        stack: list[tuple[int, int]],
        compare: Comparator,
    ) -> None:
        """Принудительно схлопнуть стек: сливать два верхних run'а, пока height != 1.

        Алгоритм 1, строки 6–7 статьи (merge_force_collapse): пока на стеке
        больше одного run'а, сливаем два верхних (R[1] и R[2]).
        """
        while len(stack) > 1:
            Timsort._merge_two(data, stack, -2, compare)

    @staticmethod
    def _merge_two(
        data: MutableSequence[Any],
        stack: list[tuple[int, int]],
        k: int,
        compare: Comparator,
    ) -> None:
        """Слить два соседних run'а стека: stack[k] (левый) и stack[k+1] (правый).

        Run'ы на стеке отсортированы по позиции, поэтому stack[k] лежит в
        data левее stack[k+1], и вместе они непрерывны. После слияния
        объединение занимает место stack[k] (его начало — начало левого
        run'а, длина — сумма), а stack[k+1] удаляется.
        """
        left_begin, left_len = stack[k]
        right_begin, right_len = stack[k + 1]
        # Непрерывность run'ов: правый начинается сразу за левым.
        assert right_begin == left_begin + left_len
        mid = left_begin + left_len
        hi = mid + right_len
        if left_len <= right_len:
            # Копируем в буфер МЕНЬШУЮ (левую) часть — merge_lo (см. ниже).
            Timsort._merge_lo(data, left_begin, mid, hi, compare)
        else:
            # Копируем в буфер МЕНЬШУЮ (правую) часть — merge_hi.
            Timsort._merge_hi(data, left_begin, mid, hi, compare)
        stack[k] = (left_begin, left_len + right_len)
        del stack[k + 1]

    # ------------------------------------------------------------------
    # Этап 3: устойчивое слияние — merge_lo / merge_hi
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_lo(
        data: MutableSequence[Any],
        lo: int,
        mid: int,
        hi: int,
        compare: Comparator,
    ) -> None:
        """Устойчиво слить ``data[lo:mid]`` и ``data[mid:hi]`` слева направо.

        Схема CPython merge_lo: в буфер копируется ЛЕВАЯ (при этом не более
        чем правая) часть, затем результат пишется в ``data`` слева
        направо. При равенстве элементов берётся левый (буферный) — так
        сохраняется исходный порядок равных. Галопирование не
        реализовано (см. docstring модуля).
        """
        left_len = mid - lo
        buffer = list(data[lo:mid])  # буфер = меньшая часть (левая)
        i, j, k = 0, mid, lo         # i — в буфере, j — в правой части, k — запись
        while i < left_len and j < hi:
            if compare(data[j], buffer[i]) < 0:
                # Правый элемент строго меньше — берём его.
                data[k] = data[j]
                j += 1
            else:
                # Левый не больше правого — берём левый (устойчивость).
                data[k] = buffer[i]
                i += 1
            k += 1
        # Правая часть исчерпана: остаток буфера дописываем (левые элементы
        # уже не лежат на местах — их перезаписали). Левая часть исчерпана:
        # остаток правой нетронут (запись шла только левее j) — делать нечего.
        while i < left_len:
            data[k] = buffer[i]
            i += 1
            k += 1

    @staticmethod
    def _merge_hi(
        data: MutableSequence[Any],
        lo: int,
        mid: int,
        hi: int,
        compare: Comparator,
    ) -> None:
        """Устойчиво слить ``data[lo:mid]`` и ``data[mid:hi]`` справа налево.

        Схема CPython merge_hi: в буфер копируется ПРАВАЯ (при этом строго
        меньшая, чем левая) часть, слияние идёт с конца. При равенстве
        элементов берётся ПРАВЫЙ (буферный): он записывается раньше и
        оказывается правее, а равный левый остаётся левее — порядок равных
        сохраняется.
        """
        right_len = hi - mid
        buffer = list(data[mid:hi])  # буфер = меньшая часть (правая)
        i, j, k = mid - 1, right_len - 1, hi - 1
        # i — курсор левой части (идёт справа налево), j — курсор буфера
        # (справа налево), k — позиция записи (с конца участка).
        while i >= lo and j >= 0:
            if compare(data[i], buffer[j]) > 0:
                # Левый строго больше — он идёт правее, записываем его.
                data[k] = data[i]
                i -= 1
            else:
                # Левый не больше правого (в т.ч. равенство) — записываем
                # правый; равный левый потом встанет левее (устойчивость).
                data[k] = buffer[j]
                j -= 1
            k -= 1
        # Левая часть исчерпана: остаток буфера дописываем в начало.
        while j >= 0:
            data[k] = buffer[j]
            j -= 1
            k -= 1
        # Правая часть исчерпана: остаток левой нетронут (запись шла только
        # правее i) — делать нечего.
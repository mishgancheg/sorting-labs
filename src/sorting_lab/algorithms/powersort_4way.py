"""Powersort4Way — четырёхпутевой Powersort (алгоритм 2 статьи Multiway Powersort).

Идея алгоритма: обобщение классического (двухпутового) Powersort на слияние
до ``k = 4`` серий за один узел дерева слияний. Как и в Powersort (Munro, Wild,
ESA 2018; реализация в CPython с 3.11), вход разбивается на естественные
упорядоченные серии (run'ы): неубывающие берутся как есть, строго убывающие
разворачиваются, короткие удлиняются двоичными вставками до ``MIN_RUN_LEN = 16``
или до конца массива. Подготовка серий здесь РОВНО та же, что в
:class:`~sorting_lab.algorithms.powersort.Powersort` (методы ``_extend_run``,
``_node_power``, ``_reverse``, ``_binary_insertion_sort`` унаследованы без
изменений), — это принципиально: гипотеза первого этапа НИР сравнивает
стоимость слияний при ОДИНАКОВОЙ подготовке серий.

Отличия от двоичного варианта (Cawley Gelling, Nebel, Smith, Wild,
«Multiway Powersort», ALENEX 2023; papers/powersort/, §3, алгоритм 2):

1. Степень границы считается по «четвёрочной» сетке. Для границы между
   подотрезками ``[a, b)`` и ``[b, c)`` двоичная степень ``p2`` пересчитывается
   в ``p4 = (p2 + 1) // 2`` — «squish» пары уровней 2-way степеней в один
   уровень 4-way (формула ``P(4) = floor((P(2) - 1)/2) + 1`` из §3 статьи,
   эквивалентная ей при целочисленных ``p2 >= 1``).

2. Слияние за один узел объединяет до ``k = 4`` серий. Степени в стеке
   снизу вверх не убывают; пока степень вершины БОЛЬШЕ степени новой границы,
   снимается ВЕСЬ верхний блок равных степеней (строки 6–13 алгоритма 2) и
   сливается с текущей серией одним турнирным слиянием. Равенство степеней
   новой границы и вершины стека слияния НЕ запускает. В конце (строки 17–19
   алгоритма 2) снимаются оставшиеся серии по (до) трёх за раз. Четырёхпутевой
   узел никогда не подменяется цепочкой двоичных слияний.

Турнирное слияние (полный буфер, §3.2 и Appendix A статьи): объединяемый
диапазон ``[l, r)`` копируется в буфер; дерево победителей хранит НОМЕРА серий
(не итераторы и не ключи-«бесконечности»), на равных ключах выигрывает более
левая серия (устойчивость), исчерпанная ветвь проигрывает БЕЗ вызова
компаратора, после записи ключа обновляется только путь от занятого листа
к корню. Арность 3 занимает три из четырёх листьев (base = 4), арность 2 —
два из четырёх (base = 2), как в проверенном прототипе НИР.

Все сравнения идут только через переданный компаратор; внутри модуля
запрещены ``sorted``, ``list.sort`` и прямые сравнения элементов операторами
(правило CLAUDE.md). Статистика (объём слияний M, арности, длины
подготовленных серий, буфер) собрана в :meth:`Powersort4Way.sort_with_stats`
и НЕ хранится в экземпляре: всё состояние — локальные переменные, поэтому
экземпляр из реестра переиспользуется без протечек между запусками.

Ссылки на статьи в каталоге papers/:
- papers/powersort/Multiway_Powersort-Cawley_Gelling-Nebel-Smith-Wild-2023.pdf
  — статья-источник: §3 (определение степени границы, алгоритм 2, теорема 3.3
  о стоимости слияний ``M <= n*H/lg2(k) + 2n``), Appendix A (турнирное дерево
  без сентинелов);
- papers/powersort/sebawild_powersort_Cpp_implementations_of_Powersort_and_4_way_Powersort.pdf
  — авторские C++-реализации 2-way и 4-way Powersort.
"""

from __future__ import annotations

from collections.abc import MutableSequence
from dataclasses import dataclass, field
from typing import Any, SupportsIndex

from sorting_lab.algorithms.powersort import Powersort
from sorting_lab.base import AlgorithmInfo, Comparator, default_compare


@dataclass
class SortStats:
    """Диагностика одного прогона :meth:`Powersort4Way.sort_with_stats`.

    Атрибуты:
        comparisons: число вызовов компаратора за прогон (считается
            внутренней обёрткой ``sort_with_stats`` поверх переданного
            компаратора, поэтому заполняется всегда);
        moves: число записей элементов в основной массив ``data`` за весь
            прогон: развороты убывающих серий, сдвиги и вставки двоичных
            вставок и записи слияний (считается обёрткой-последовательностью);
        merges_M: объём слияний M — суммарная длина выходных участков всех
            слияний (Theorem 3.3 статьи оценивает именно M; поиск серий
            и вставки в M не входят);
        arities: сколько слияний каждой арности (2, 3 или 4 серии) выполнено;
            выполняется тождество ``m2 + 2*m3 + 3*m4 = s - 1``, где ``s`` —
            число подготовленных серий (``len(run_lengths)``);
        run_lengths: длины ПОДГОТОВЛЕННЫХ серий (после разворота и
            удлинения вставками) в порядке появления во входе;
        buffer_peak: пиковая длина буфера слияния в элементах (максимум
            по слияниям длин объединяемых диапазонов);
        buffer_writes: суммарное число записей в буфер (копии
            объединяемых диапазонов) за все слияния.
    """

    comparisons: int = 0
    moves: int = 0
    merges_M: int = 0
    arities: dict[int, int] = field(default_factory=dict)
    run_lengths: list[int] = field(default_factory=list)
    buffer_peak: int = 0
    buffer_writes: int = 0


class _CountingSequence(MutableSequence):
    """Обёртка над входной последовательностью, считающая ЗАПИСИ элементов.

    Используется только внутри :meth:`Powersort4Way.sort_with_stats`, чтобы
    поле ``moves`` статистики было точным (а не оценкой): обёртка хранит
    ссылку на переданную последовательность (не копию), поэтому сортировка
    выполняется на месте, а каждая ``__setitem__`` increase-ит счётчик.
    Семантика подсчёта согласована с ``bench.metrics.MovesCountingSequence``
    (обмен местами = две записи; чтение — не перемещение), но без зависимости
    алгоритмического модуля от измерительного стенда.
    """

    def __init__(self, data: MutableSequence[Any]) -> None:
        self._data = data
        #: Число выполненных записей элементов за всё время жизни обёртки.
        self.moves: int = 0

    def __getitem__(self, index: SupportsIndex | slice) -> Any:
        return self._data[index]

    def __setitem__(self, index: SupportsIndex | slice, value: Any) -> None:
        if isinstance(index, slice):
            # Присвоение среза: перемещением считается число записываемых
            # значений — та же семантика, что у MovesCountingSequence стенда
            # (bench/metrics.py). Пустая запись стоит 0 перемещений.
            if isinstance(value, MutableSequence):
                self.moves += len(value)
            elif isinstance(value, (list, tuple)):
                self.moves += len(value)
            else:
                # Итератор/скаляр: длина заранее неизвестна — материализуем.
                self.moves += len(list(value))
        else:
            self.moves += 1
        self._data[index] = value

    def __delitem__(self, index: SupportsIndex | slice) -> None:
        # Удаление элементы не записывает — перемещением не считается
        # (семантика bench/metrics.MovesCountingSequence).
        del self._data[index]

    def __len__(self) -> int:
        return len(self._data)

    def insert(self, index: int, value: Any) -> None:
        # Вставка в середину физически сдвигает хвост; перемещением считается
        # только сам записанный элемент — как в MovesCountingSequence стенда.
        self.moves += 1
        self._data.insert(index, value)


class Powersort4Way(Powersort):
    """Четырёхпутевой Powersort: до 4 серий за слияние (k = 4, алгоритм 2).

    Схема работы (алгоритм 2 статьи Multiway Powersort, §3):

    1. Разбиение входа на подготовленные серии — РОВНО как в ``Powersort``:
       неубывающая серия остаётся, строго убывающая разворачивается,
       короткая (< 16) удлиняется двоичными вставками до 16 элементов
       либо до конца массива; равный элемент при вставке ставится после
       равных (устойчивость).
    2. Для каждой новой границы вычисляется двоичная степень ``p2``
       (по ИСХОДНЫМ соседним подготовленным сериям, до свёртки стека)
       и пересчитывается в ``p4 = (p2 + 1) // 2`` — степень по
       «четвёрочной» сетке. Степени в стеке снизу вверх не убывают.
       Пока степень вершины стека БОЛЬШЕ ``p4``, весь верхний блок равных
       степеней снимается со стека и сливается с текущей серией одним
       узлом слияния (2–4 серии). Равенство степеней слияние не запускает.
    3. В конце со стека снимаются оставшиеся серии по (до) трёх за раз —
       узел от 2 до 4 детей (строки 17–19 алгоритма 2).

    Слияние выполняется турнирным деревом по номерам серий над полным
    буфером объединяемого диапазона; на равных ключах выигрывает более
    левая серия, поэтому слияние устойчиво.

    Паспорт алгоритма — в атрибуте :attr:`info`.
    """

    def __init__(self) -> None:
        #: Паспорт алгоритма: формальные сведения из статьи-источника.
        self.info = AlgorithmInfo(
            name="powersort_4way",
            full_name="Powersort (до 4 серий за слияние)",
            reference="W. Cawley Gelling, M. E. Nebel, B. Smith, S. Wild, "
            "'Multiway Powersort', ALENEX 2023; "
            "papers/powersort/Multiway_Powersort-Cawley_Gelling-Nebel-Smith-Wild-2023.pdf; "
            "алгоритм 2",
            time_complexity="O(n log n) в худшем случае; M ≤ n·H/lg₂(4) + 2n "
            "по объёму слияний",
            space_complexity="O(n) полный буфер + стек",
            stable=True,
            in_place=False,
            notes="k = 4 (до 4 серий за слияние, узел от 2 до 4 детей); "
            "MIN_RUN_LEN = 16 (наследует Powersort); подготовка серий — "
            "ровно как у двоичного Powersort; турнирное слияние полным "
            "буфером без ключей-бесконечностей; статистика — локальная, "
            "в sort_with_stats.",
        )

    # ------------------------------------------------------------------
    # Публичный интерфейс
    # ------------------------------------------------------------------

    def sort(self, data: MutableSequence[Any], compare: Comparator = default_compare) -> None:
        """Отсортировать ``data``; полное описание контракта — в ``base.Algorithm.sort``.

        Результат — отсортированная ``data``; статистика не возвращается
        и в экземпляре не хранится (счётчики сравнений/записей остаются
        у внешнего компаратора/последовательности, если они переданы).
        Диагностика — в :meth:`sort_with_stats`.
        """
        self._sort_impl(data, compare, ways=4)

    def sort_with_stats(
        self,
        data: MutableSequence[Any],
        compare: Comparator = default_compare,
        ways: int = 4,
    ) -> SortStats:
        """Отсортировать ``data`` и вернуть диагностику прогона (:class:`SortStats`).

        Последовательность вызовов компаратора и записей в ``data``
        идентична :meth:`sort` при ``ways = 4``; отличается только учёт.
        Поля ``comparisons`` и ``moves`` заполняются внутренними обёртками
        (компаратор оборачивается счётчиком вызовов, ``data`` — счётчиком
        записей), поэтому корректны при любом переданном компараторе.

        Аргументы:
            data: сортируемая последовательность (сортируется на месте);
            compare: компаратор элементов;
            ways: число путей слияния. ``4`` — основной режим (алгоритм 2
                статьи, squish ``p4 = (p2 + 1) // 2``). ``2`` — ДВОИЧНЫЙ
                режим того же турнирного кода для сверки C со штатным
                :class:`~sorting_lab.algorithms.powersort.Powersort`:
                степень границы НЕ сжимается (``p = p2``), слияние всегда
                арности 2 (одна серия со стеком) тем же турнирным деревом;
                список подготовленных длин серий совпадает с четырёхпутевым
                по построению (подготовка — общие унаследованные методы).

        Экземпляр алгоритма переиспользуем: всё состояние (стек, буфер,
        счётчики) — локальные переменные этого вызова.
        """
        if ways not in (2, 4):
            raise ValueError("ways должен быть 2 или 4")
        calls = 0

        def counting(first: Any, second: Any) -> int:
            nonlocal calls
            calls += 1
            return compare(first, second)

        data, result = self._sort_impl(data, counting, stats=True, ways=ways)
        assert isinstance(result, SortStats)
        result.comparisons = calls
        return result

    # ------------------------------------------------------------------
    # Внутренняя реализация (единый код sort / sort_with_stats)
    # ------------------------------------------------------------------

    def _sort_impl(
        self,
        data: MutableSequence[Any],
        compare: Comparator,
        stats: bool = False,
        ways: int = 4,
    ) -> tuple[MutableSequence[Any], SortStats | None]:
        """Общий код :meth:`sort` и :meth:`sort_with_stats`.

        При ``stats=False`` счётчики не ведутся и обёртки не создаются;
        порядок сравнений и записей от флага не зависит.

        ``ways`` — число путей слияния (2 или 4); см. :meth:`sort_with_stats`.
        В двоичном режиме степень границы не сжимается (``p = p2``), а
        слияние всегда берёт ОДНУ серию со стека — дерево слияний по
        построению повторяет двоичный Powersort, поэтому C совпадает
        построчно (п. 3 ТЗ §3: «Проверяй двоичный режим тем же турнирным
        кодом»).

        Все состояния (стек, буфер, счётчики) — локальные переменные:
        экземпляры реестра переиспользуются, состояние между запусками
        не протекает. Возвращает ``(data, статистика или None)``.
        """
        n = len(data)
        if n < 2:
            # Пустой массив и массив из одного элемента уже отсортирован;
            # подготовленных серий нет — статистика (если запрошена) нулевая.
            return data, (SortStats() if stats else None)

        if stats:
            # Точный учёт записей: обёртка считает каждую запись в data.
            counted = _CountingSequence(data)
        else:
            counted = data  # type: ignore[assignment]

        run_lengths: list[int] = []
        arities: dict[int, int] = {}
        merge_total = 0
        buffer_peak = 0
        buffer_writes = 0

        # Стек: пары (начало участка, степень правой границы). Сторож (0, 0)
        # снизу гарантирует непустоту стека в обеих фазах; его степень 0
        # не снимается ни в фазе сканирования (реальные степени >= 1),
        # ни в фазе свёртки (условие «> 0»). В отличие от двоичного
        # Powersort, здесь стек МОЖЕТ быть пустым (кроме сторожа) между
        # итерациями — это согласовано с алгоритмом 2 статьи (S := empty
        # stack; push после первого слияния).
        stack: list[tuple[int, int]] = [(0, 0)]

        # ---- Подготовка первой серии ----------------------------------
        run_begin = 0
        run_end = self._extend_run(counted, run_begin, n, compare)
        run_lengths.append(run_end - run_begin)

        # ---- Фаза сканирования (строки 3–16 алгоритма 2) ---------------
        while run_end < n:
            next_end = self._extend_run(counted, run_end, n, compare)
            run_lengths.append(next_end - run_end)

            # Степень границы по ИСХОДНЫМ соседним подготовленным сериям,
            # вычисленная ДО свёртки стека (п. 2 ТЗ §3): p2 — двоичная
            # степень, p4 = (p2 + 1) // 2 — «четвёрочная» (squish пары
            # уровней; эквивалентна P(4) = floor((P(2)-1)/2) + 1 из §3 статьи).
            # В двоичном режиме (ways=2) squish не применяется: p = p2.
            p2 = self._node_power(run_begin, run_end, next_end, n)
            p = p2 if ways == 2 else (p2 + 1) // 2

            # Пока степень вершины стека БОЛЬШЕ новой — снимаем ВЕСЬ верхний
            # блок равных степеней (строки 6–13 алгоритма 2) и сливаем его
            # с текущей серией одним узлом. Равенство степеней слияние
            # НЕ запускает: условие входа строгое (>), а внутренний цикл
            # снимает только вершины, равные степени первой снятой.
            # В двоичном режиме блок всегда из ОДНОЙ серии: степени на стеке
            # не убывают, а p2 новой границы больше степени вершины, поэтому
            # вторая (нижележащая) серия имеет степень <= p2 и не сливается —
            # слияние арности 2 повторяет двоичный Powersort по построению.
            while stack[-1][1] > p:
                top_begin, top_power = stack.pop()
                # Блок равных степеней: степени не убывают снизу вверх,
                # значит все вершины блока равны top_power. Блок снимается
                # ЦЕЛИКОМ (вся группа одинаковой степени); в режиме ways=2
                # блок гарантированно одноэлементный (см. комментарий выше).
                block = [top_begin]
                if ways == 4:
                    while stack and stack[-1][1] == top_power:
                        block.append(stack.pop()[0])
                # Границы сливаемого диапазона в порядке возрастания:
                # глубина стека — серии левее, поэтому в block они лежат
                # в порядке убывания начал; разворачиваем и дописываем
                # правые границы текущего участка [run_begin, run_end).
                block.reverse()
                block += [run_begin, run_end]
                merge_total, buffer_peak, buffer_writes = self._tournament_merge(
                    counted, block, compare,
                    merge_total, buffer_peak, buffer_writes, arities,
                )
                run_begin = block[0]
            stack.append((run_begin, p))
            run_begin, run_end = run_end, next_end

        # ---- Фаза свёртки стека (строки 17–19 алгоритма 2) -------------
        # Снимаем до ТРЁХ оставшихся серий за раз (узел от 2 до 4 детей),
        # пока на стеке есть реальные серии (степень > 0; сторож не сняется).
        # В двоичном режиме снимаем строго ОДНУ серию за слияние.
        max_block = 1 if ways == 2 else 3
        while stack[-1][1] > 0:
            block = []
            while len(block) < max_block and stack[-1][1] > 0:
                block.append(stack.pop()[0])
            # Как в фазе сканирования: разворот + правые границы текущего
            # участка [run_begin, run_end).
            block.reverse()
            block += [run_begin, run_end]
            merge_total, buffer_peak, buffer_writes = self._tournament_merge(
                counted, block, compare,
                merge_total, buffer_peak, buffer_writes, arities,
            )
            run_begin = block[0]

        # ---- Инварианты (п. 6 ТЗ §3) -----------------------------------
        # Сумма длин подготовленных серий равна длине входа.
        assert sum(run_lengths) == n
        # Каждое слияние арности a «съедает» a-1 серий: тождество
        # m2 + 2*m3 + 3*m4 = s - 1, где s — число подготовленных серий.
        m2 = arities.get(2, 0)
        m3 = arities.get(3, 0)
        m4 = arities.get(4, 0)
        assert m2 + 2 * m3 + 3 * m4 == len(run_lengths) - 1
        # При одной серии слияний не было: M = 0.
        if len(run_lengths) == 1:
            assert merge_total == 0

        if stats:
            return counted, SortStats(
                moves=counted.moves,
                merges_M=merge_total,
                arities=arities,
                run_lengths=run_lengths,
                buffer_peak=buffer_peak,
                buffer_writes=buffer_writes,
            )
        return data, None

    # ------------------------------------------------------------------
    # Турнирное слияние (полный буфер, без ключей-бесконечностей)
    # ------------------------------------------------------------------

    @staticmethod
    def _tournament_merge(
        data: MutableSequence[Any],
        boundaries: list[int],
        compare: Comparator,
        merge_total: int,
        buffer_peak: int,
        buffer_writes: int,
        arities: dict[int, int],
    ) -> tuple[int, int, int]:
        """Слить серии с границами ``boundaries`` (возрастание) одним узлом.

        ``boundaries`` — возрастающий список границ сливаемого диапазона
        ``[boundaries[0], boundaries[-1])``; серий ``arity = len(boundaries) - 1``
        (2, 3 или 4). Диапазон копируется ВЕДЬ в полный буфер (п. 4 ТЗ §3),
        дерево победителей хранит НОМЕРА серий; на равных ключах выигрывает
        более левая серия (устойчивость); исчерпанная ветвь проигрывает без
        вызова компаратора; после записи ключа обновляется только путь
        занятого листа к корню.

        Возвращает кортеж обновлённых счётчиков
        ``(merge_total, buffer_peak, buffer_writes)``; ``arities`` мутируется
        на месте. Сравнения здесь не считаются — их учёт ведёт внешний
        компаратор (или обёртка ``sort_with_stats``).
        """
        left = boundaries[0]
        right = boundaries[-1]
        arity = len(boundaries) - 1
        assert 2 <= arity <= 4

        merge_total += right - left
        arities[arity] = arities.get(arity, 0) + 1
        if right - left > buffer_peak:
            buffer_peak = right - left
        buffer_writes += right - left

        # Полный буфер: копируем объединяемый диапазон (п. 4 ТЗ §3).
        buffer = list(data[left:right])

        # pos[i] — текущая позиция головы i-й серии в буфере,
        # ends[i] — конец i-й серии (граница со следующей серией).
        pos = [boundaries[i] - left for i in range(arity)]
        ends = [boundaries[i + 1] - left for i in range(arity)]

        # Дерево победителей: листья на уровнях [base, 2*base).
        # Арность 3 занимает три из четырёх листьев (base = 4),
        # арность 2 — два из четырёх (base = 2), как в Multi (прототип НИР).
        base = 4 if arity in (3, 4) else 2
        tree: list[int | None] = [None] * (2 * base)
        for i in range(arity):
            tree[base + i] = i

        def win(i: int | None, j: int | None) -> int | None:
            """Победитель пары узлов: исчерпанная ветвь (None) проигрывает.

            Без вызова компаратора. На равных ключах выигрывает более левая
            серия: при ``compare(...) >= 0`` остаётся ``i`` (левый потомок),
            иначе — ``j``. Это и есть устойчивость слияния.
            """
            if i is None:
                return j
            if j is None:
                return i
            return j if compare(buffer[pos[j]], buffer[pos[i]]) < 0 else i

        # Первичное построение дерева: снизу вверх, только пути от занятых
        # листьев к корню.
        for t in range(base - 1, 0, -1):
            tree[t] = win(tree[2 * t], tree[2 * t + 1])

        # Извлечение минимума: записываем ключ корня в data, сдвигаем его
        # серию и обновляем только путь занятого листа к корню.
        for dest in range(left, right):
            u = tree[1]
            data[dest] = buffer[pos[u]]
            pos[u] += 1
            t = base + u
            if pos[u] == ends[u]:
                # Серия исчерпана: её лист обнуляется — дальше ветвь
                # проигрывает без вызова компаратора.
                tree[t] = None
            while t > 1:
                t //= 2
                tree[t] = win(tree[2 * t], tree[2 * t + 1])

        # Все серии исчерпаны.
        assert pos == ends
        return merge_total, buffer_peak, buffer_writes

    # ------------------------------------------------------------------
    # Унаследованные операции подготовки серий (п. 2 ТЗ §3 — РОВНО из
    # powersort.py): _extend_run, _node_power, _reverse,
    # _binary_insertion_sort. Здесь они НЕ переопределяются.
    # ------------------------------------------------------------------
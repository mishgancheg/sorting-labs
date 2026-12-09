"""Метрики измерительного стенда.

Модуль собирает метрики прогона алгоритма-сортировки в модели сравнений:

- число сравнений — считается точно: компаратор-обёртка
  :class:`CountingComparator` передаётся алгоритму и считает каждый вызов.
  Сравнения — «точная валюта» компараторной модели: все теоретические
  оценки статей (``papers/``) формулируются в них;
- число перемещений данных — обёртка :class:`MovesCountingSequence`
  считает записи элементов в последовательность. Концепция «data movements»
  восходит к Musser, «Introspective Sorting and Selection Algorithms»
  (SPE 1997, Table I/II: comparisons vs data moves) и к статьям о
  перемещениях в papers/in_place_sort/ (Franceschini 2003/2005/2007 —
  сортировки с O(n) перемещений и O(n log n) сравнений): каждая запись
  элемента в память = одно перемещение данных; обмен местами = две записи;
  чтение (``__getitem__``) перемещением не считается;
- время выполнения — ``time.perf_counter_ns``; вспомогательная метрика,
  зависит от машины и версии интерпретатора, не является теоретической;
- пиковая память — прокси через ``tracemalloc`` (объектный аллокатор
  Python; «space complexity» статей для этой реализации) — считается
  только по флагу :paramref:`measure.count_memory`, так как замер дорогой;
- число инверсий входа — :func:`count_inversions` (мера предсортированности
  ``Inv`` по Levcopoulos–Petersson); остальные меры предсортированности
  (``Runs``, ``Rem``, ``Osc`` и т. д.) считаются отдельно, функцией
  ``sorting_lab.datasets.measures.measure_presortedness``: подсчёт мер
  стоит сопоставимое со всей сортировкой время и в горячем пути прогона
  его выполнять нецелесообразно.

Архитектура расширяемая: новые метрики добавляются как новые поля
:class:`RunMetrics` и шаги в :func:`measure` без изменения алгоритмов.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Iterator, MutableSequence, SupportsIndex

from sorting_lab.base import Algorithm, Comparator, default_compare


class CountingComparator:
    """Обёртка над компаратором, подсчитывающая число вызовов сравнения.

    Алгоритм получает этот объект как обычную функцию двух аргументов
    (он вызывается так же, как ``compare(a, b)``), поэтому сам код
    алгоритма никак не меняется. Число вызовов после прогона лежит
    в атрибуте ``comparisons``.

    Аргументы:
        inner: настоящий компаратор, например ``default_compare``.
    """

    def __init__(self, inner: Comparator = default_compare) -> None:
        self._inner = inner
        #: Число выполненных сравнений за всё время жизни объекта.
        self.comparisons: int = 0

    def __call__(self, first: Any, second: Any) -> int:
        self.comparisons += 1
        return self._inner(first, second)


class MovesCountingSequence(MutableSequence):
    """Обёртка :class:`list`, считающая ЧИСЛО ЗАПИСЕЙ элементов (перемещений).

    Семья «перемещений данных» (data movements) — как в Musser 1997
    (Introspective Sorting and Selection Algorithms, SPE; Table I/II
    «comparisons / data moves») и в статьях papers/in_place_sort/
    (Franceschini 2003, 2005, 2007; Katajainen–Pasanen 1999): каждая
    запись элемента в ячейку последовательности есть одно перемещение.

    Правила подсчёта:
        - ``__setitem__`` по индексу — одно перемещение;
        - ``__setitem__`` по срезу — число перемещений равно числу
          записываемых значений (присвоение среза из ``k`` элементов —
          ``k`` перемещений; согласуется с подсчётом записей в Timsort/CPython:
          запись блока = сдвиг каждого элемента блока);
        - обмен местами ``data[i], data[j] = data[j], data[i]`` раскрывается
          двумя записями и поэтому стоит 2 перемещения — ровно так, как
          обмен считается в статистиках Musser 1997 и статей о перемещениях;
        - чтение ``__getitem__`` (а также срезы на чтение) НЕ считается:
          выборка значения из памяти — не перемещение данных в терминах
          «data movements».

    Пустая запись среза (``data[i:lo] = []``, удаление) стоит 0 перемещений.

    Аргументы:
        data: список-основа; обёртка НЕ копирует его, а хранит ссылку
            (свойство ``.data``), поэтому результат после прогона виден
            и в обёртке, и в исходном списке.
    """

    def __init__(self, data: list[Any] | None = None) -> None:
        self._data: list[Any] = list(data) if data is not None else []
        #: Число выполненных записей элементов за всё время жизни объекта.
        self.moves: int = 0

    # -- интерфейс MutableSequence -----------------------------------------

    def __getitem__(self, index: SupportsIndex | slice) -> Any:
        return self._data[index]

    def __setitem__(self, index: SupportsIndex | slice, value: Any) -> None:
        if isinstance(index, slice):
            if isinstance(value, MutableSequence):
                # Присвоение среза из последовательности: перемещениями
                # считаются записываемые значения (пустое присвоение — 0).
                self.moves += len(value)
            elif isinstance(value, (list, tuple)):
                self.moves += len(value)
            else:
                # Присвоение среза итератором/скаляром — длина неизвестна
                # заранее; материализуем, чтобы сосчитать записи честно.
                values = list(value)
                self.moves += len(values)
        else:
            self.moves += 1
        self._data[index] = value

    def __delitem__(self, index: SupportsIndex | slice) -> None:
        del self._data[index]

    def __len__(self) -> int:
        return len(self._data)

    def insert(self, index: int, value: Any) -> None:
        # Вставка в середину списка физически сдвигает хвост; перемещением
        # данных считается только сам записанный элемент (в духе подсчёта
        # «data moves»), поэтому +1, а не +длина хвоста.
        self.moves += 1
        self._data.insert(index, value)

    # -- совместимость со старым кодом --------------------------------------

    @property
    def data(self) -> list[Any]:
        """Исходный список-основа (по ссылке, не копия)."""
        return self._data

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data)

    def __repr__(self) -> str:
        return f"MovesCountingSequence(moves={self.moves!r}, data={self._data!r})"


@dataclass(frozen=True)
class RunMetrics:
    """Результаты одного прогона алгоритма на одном наборе данных.

    Атрибуты:
        algorithm: имя алгоритм из реестра;
        dataset: название набора данных (имя генератора или крайнего случая);
        size: число элементов входа;
        comparisons: число сравнений элементов за прогон;
        elapsed_seconds: время выполнения (вспомогательная метрика,
            зависит от машины и версии интерпретатора);
        correct: прошла ли проверка — совпал ли результат с эталонным
            ``sorted()`` из стандартной библиотеки;
        moves: число перемещений данных (записей элементов) за прогон;
            считается обёрткой :class:`MovesCountingSequence`; если прогон
            выполнялся без подсчёта перемещений
            (:paramref:`measure.count_moves` = False), то 0;
        peak_memory_bytes: пиковый расход памяти процесса за прогон по
            замеру ``tracemalloc`` (в байтах) — прокси дополнительной
            памяти реализации («space complexity» в терминах Python).
            Если замер памяти не включался
            (:paramref:`measure.count_memory` = False), то 0;
        presortedness: меры предсортированности входа (``n``, ``inversions``,
            ``runs``, ``rem``, ``max_displacement``, ``block``, ``osc``,
            ``run_entropy`` — см. ``sorting_lab.datasets.measures``).
            В самом :func:`measure` НЕ вычисляется (подсчёт мер дорог,
            сопоставим с сортировкой): заполняется стендом отдельным
            вызовом до прогона; если не задана — ``None``.
    """

    algorithm: str
    dataset: str
    size: int
    comparisons: int
    elapsed_seconds: float
    correct: bool
    moves: int = 0
    peak_memory_bytes: int = 0
    presortedness: dict | None = None


def measure(
    algorithm: Algorithm,
    data: MutableSequence[Any],
    dataset_name: str = "",
    count_moves: bool = True,
    count_memory: bool = False,
    presortedness: dict | None = None,
) -> RunMetrics:
    """Прогнать алгоритм на копии данных и собрать метрики прогона.

    Аргументы:
        algorithm: объект алгоритма из реестра;
        data: входная последовательность; сортируется копия, поэтому
            переданные данные не изменяются и их можно использовать
            в нескольких прогонах;
        dataset_name: человекочитаемое название набора данных для отчёта;
        count_moves: считать ли перемещения данных (записи элементов)
            через :class:`MovesCountingSequence`. По умолчанию включено —
            счётчик записей почти бесплатен, а метрика стоит в одном ряду
            со сравнениями (Musser 1997, Table I/II);
        count_memory: замерять ли пиковую память через ``tracemalloc``.
            По умолчанию выключено: замер замедляет прогон в разы и нужен
            только в отдельных экспериментах по space complexity;
        presortedness: заранее посчитанные меры предсортированности входа
            (результат ``measure_presortedness``) — просто записываются
            в результат; внутри :func:`measure` меры НЕ вычисляются.

    Возвращает :class:`RunMetrics` с числом сравнений, временем, числом
    перемещений (и, при включённом замере, пиковой памятью).
    """
    # Копия входа: обёртка считает перемещения, либо обычный список —
    # если подсчёт перемещений не нужен (чуть быстрее).
    working_copy: MutableSequence[Any]
    if count_moves:
        working_copy = MovesCountingSequence(list(data))
    else:
        working_copy = list(data)
    comparator = CountingComparator()

    # Замер tracemalloc оборачивает только сам прогон, чтобы пик памяти
    # не смешивался с аллокатором вспомогательных структур.
    tracemalloc_started = False
    if count_memory and not tracemalloc.is_tracing():
        tracemalloc.start()
        tracemalloc_started = True

    start = time.perf_counter_ns()
    algorithm.sort(working_copy, comparator)
    elapsed = (time.perf_counter_ns() - start) / 1e9

    peak_memory = 0
    if count_memory:
        peak = tracemalloc.get_traced_memory()[1]
        if tracemalloc_started:
            tracemalloc.stop()
        peak_memory = int(peak)

    moves = 0
    if isinstance(working_copy, MovesCountingSequence):
        moves = working_copy.moves

    return RunMetrics(
        algorithm=algorithm.info.name,
        dataset=dataset_name,
        size=len(data),
        comparisons=comparator.comparisons,
        elapsed_seconds=elapsed,
        correct=list(working_copy) == sorted(data),
        moves=moves,
        peak_memory_bytes=peak_memory,
        presortedness=presortedness,
    )


def count_inversions(data: MutableSequence[Any]) -> int:
    """Подсчитать число инверсий входа: пар (i, j), где i < j, а data[i] > data[j].

    Инверсия — стандартная мера предварительной отсортированности для
    адаптивных алгоритмов (Levcopoulos-Petersson): у отсортированного входа
    инверсий ноль, у обратно отсортированного — n(n-1)/2. Подсчёт выполнен
    слиянием за O(n log n) — наивный перебор всех пар за O(n^2) на больших
    массивах работал бы слишком долго.
    """
    return _merge_count(list(data))[1]


def _merge_count(items: list[Any]) -> tuple[list[Any], int]:
    """Вспомогательная функция: сортировка слиянием с подсчётом инверсий.

    Возвращает пару (отсортированная копия, число инверсий внутри ``items``).
    Идея: при слиянии двух половин, когда из правой половины берётся элемент
    раньше оставшихся левых, все оставшиеся левые образуют инверсии с ним.
    """
    if len(items) < 2:
        return items, 0
    middle = len(items) // 2
    left, inv_left = _merge_count(items[:middle])
    right, inv_right = _merge_count(items[middle:])
    merged: list[Any] = []
    inversions = inv_left + inv_right
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
            # Все оставшиеся элементы левой половины больше right[j] и стоят
            # в исходном массиве раньше — каждая такая пара есть инверсия.
            inversions += len(left) - i
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged, inversions

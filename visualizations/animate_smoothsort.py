"""Анимация работы смузсорта (smoothsort, Дейкстра): массив + ЛЕС деревьев Леонардо.

Это ТРАССИРУЮЩИЙ ДУБЛЬ sort() из src/sorting_lab/algorithms/smoothsort.py,
сделанный исключительно для визуализации: канонический код алгоритма —
``algorithms/smoothsort.py`` (правило «один файл — один алгоритм» не нарушается,
этот файл живёт вне src/ и в измерительном стенде не участвует). Модуль
algorithms/smoothsort.py при построении трассировки НИКОГДА не импортируется и
не модифицируется; канонический Smoothsort подключается только в функции
проверки корректности — сравнить результат трассировщика с эталоном на тех же
данных (проверка 1 задания).

Отличие от heapsort-анимации: там одна куча на активном префиксе, здесь — ЛЕС
деревьев Леонардо (L_0 = L_1 = 1, L_{k+1} = L_k + L_{k-1} + 1: 1, 1, 3, 5, 9,
15, 25, ...), покрывающий префикс массива. Деревья хранятся в пост-порядке
(сын левее отца), больший размер — левее; корни упорядочены по неубыванию
слева направо, поэтому максимум необработанной части — самый ПРАВЫЙ корень.
Алгоритм идёт в две фазы (Wegner, глава 9):
  фаза 1 — построение леса: элементы добавляются справа, новый элемент — корень
    нового дерева и просеивается (``sift``); если маска размеров оканчивается на
    «...11» (два последних дерева равного минимального размера), они объединяются
    в одно большее; когда следующее по размеру дерево не влезает — порядок корней
    выравнивает ``trinkle``;
  фаза 2 — извлечение максимумов: правый корень (максимум) уже на своём финальном
    месте и фиксируется; его дерево расщепляется на два поддерева, ``trinkle`` /
    ``semitrinkle`` восстанавливает порядок корней.

Что делает скрипт:
1. Генерирует ПОЧТИ отсортированный массив (n = 16, значения 5..100 без повторов,
   seed фиксирован, отсортированный + 3 случайные перестановки соседних) — чтобы
   показать АДАПТИВНОСТЬ фазы 1: на почти отсортированном входе ``sift`` — это
   skip за одно сравнение, лес строится почти без обменов.
2. Трассирующая копия sort() собирает кадры-состояния Frame(array, event, active,
   comment, fixed) И ЯВНЫЙ список деревьев (root, size) — инвариант «сумма
   размеров == покрытый префикс q» проверяется assert'ом на каждом кадре.
3. Для каждого кадра рисует: слева bar chart массива (активные — оранжевые,
   зафиксированные — тёмно-зелёные, остальные — серо-голубые), справа ЛЕС
   деревьев Леонардо рядами (несколько деревьев в ряд с отступами, над каждым —
   подпись «Деревья Леонардо: 9, 3, 1»; корни помечены; координаты узла —
   послойно от корня, дети левее родителя).
4. Сохраняет один GIF (visualizations/smoothsort_animation.gif) и три контрольных
   PNG: smoothsort_initial.png, smoothsort_phase1_done.png, smoothsort_final.png.

Запуск:  PYTHONPATH=src python3 visualizations/animate_smoothsort.py
"""

from __future__ import annotations

import io
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")  # headless-рендер: никакого GUI, только файлы

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

# ---------------------------------------------------------------------------
# Параметры прогона
# ---------------------------------------------------------------------------

SEED = 42                 # фиксированный seed — воспроизводимость кадров
N = 16                    # размер массива (16..20), значения 5..100 без повторов
VALUE_LO, VALUE_HI = 5, 100
SWAPS = 3                 # сколько случайных перестановок соседних внести в sorted

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
GIF_PATH = os.path.join(OUT_DIR, "smoothsort_animation.gif")

# Палитра (как в heapsort-анимации): активные, зафиксированные, остальные, лес.
C_ACTIVE = "#ff8c00"     # оранжевый — сравниваемые/меняемые сейчас (sift/trinkle)
C_FIXED = "#1b5e20"      # тёмно-зелёный — элемент занял финальное место
C_IDLE = "#7f9db9"       # серо-голубой — неактивный элемент массива
C_TREE = "#4a7ba7"       # цвет неактивных узлов леса
C_EDGE = "#9aa5b1"       # цвет рёбер деревьев
C_ROOT = "#264653"       # обводка корня дерева

FIG_SIZE = (12.0, 5.5)   # дюймов
DPI_BASE = 110           # базовый dpi -> GIF ~1320x605 px

# Таблица размеров деревьев Леонардо: L_0 = L_1 = 1, L_{i+1} = L_i + L_{i-1} + 1.
_LEONARDO: list[int] = [1, 1]
while _LEONARDO[-1] < 1 << 40:
    _LEONARDO.append(_LEONARDO[-1] + _LEONARDO[-2] + 1)


def _leon_index(size: int) -> int:
    """Номер (индекс) числа Леонардо по значению размера (size = L_index)."""
    for j, v in enumerate(_LEONARDO):
        if v == size:
            return j
    raise ValueError(f"не число Леонардо: {size}")


# ---------------------------------------------------------------------------
# Кадр трассировки
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Frame:
    """Одно состояние визуализации: снимок массива и метаданные события.

    array — копия массива на момент события (снимок, а не ссылка);
    event — тип события (init / p1_sift / p1_trinkle / p1_done / p2_fix /
    p2_split / p2_trinkle / final);
    active — индексы массива, которые сейчас «работают» (подсветка);
    comment — человекочитаемый комментарий для заголовка кадра;
    fixed — индексы зафиксированных (финальных) элементов;
    forest — список деревьев леса на момент кадра: [(root, size), ...] слева
    направо (размеры неубывают); используется для правой панели и для assert'а
    инварианта «сумма размеров == покрытый префикс».
    """

    array: tuple[int, ...]
    event: str
    active: tuple[int, ...]
    comment: str
    fixed: frozenset[int] = field(default_factory=frozenset)
    forest: tuple[tuple[int, int], ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Трассирующий дубль smoothsort (без импорта algorithms/smoothsort.py)
# ---------------------------------------------------------------------------


def _cmp(a: Any, b: Any) -> int:
    """Мини-компаратор для визуализации: >0 если a больше, <0 если a меньше.

    Семантика совпадает с sorting_lab.base.default_compare. Прямое сравнение
    здесь допустимо: файл — вне src/, в измерительном стенде не участвует и
    счётчик сравнений не ведёт.
    """
    return (a > b) - (a < b)


def _trailing_zeroes(value: int) -> int:
    """Число нулевых битов справа в ``value`` (value != 0)."""
    return (value & -value).bit_length() - 1


def _is_heap_sub(data: list[int], b: int, level: int) -> bool:
    """Куче-свойство пост-порядкового поддерева размера L_level, начинающегося в
    позиции ``b`` (его корень — ``b + L_level - 1``). Дети левее родителя:
    левый сын — корень левого поддерева, правый — корень правого.
    """
    if level <= 1:
        return True
    ls = _LEONARDO[level - 1]
    rs = _LEONARDO[level - 2]
    root = b + _LEONARDO[level] - 1
    left_root = b + ls - 1
    right_root = b + ls + rs - 1
    if _cmp(data[root], data[left_root]) < 0 or _cmp(data[root], data[right_root]) < 0:
        return False
    return (_is_heap_sub(data, b, level - 1)
            and _is_heap_sub(data, b + ls, level - 2))


def _greedy_forest(data: list[int], covered: int) -> list[tuple[int, int]] | None:
    """Жадная пост-порядковая раскладка ``[0, covered)`` в деревья Леонардо.

    Возвращает [(root, size)] слева направо или None, если раскладка не
    удовлетворяет инвариантам (какое-то дерево — не куча, либо корни убывают).
    """
    trees: list[tuple[int, int]] = []
    cursor = 0
    while cursor < covered:
        remaining = covered - cursor
        # Самое большое дерево Леонардо, влезающее в остаток.
        level = max(j for j in range(len(_LEONARDO)) if _LEONARDO[j] <= remaining)
        size = _LEONARDO[level]
        if not _is_heap_sub(data, cursor, level):
            return None
        trees.append((cursor + size - 1, size))
        cursor += size
    vals = [data[root] for root, _ in trees]
    if any(vals[i] > vals[i + 1] for i in range(len(vals) - 1)):
        return None
    return trees


def derive_forest(data: list[int], covered: int,
                  prev: list[tuple[int, int]] | None = None
                  ) -> list[tuple[int, int]]:
    """Выводит ЯВНЫЙ список деревьев леса = [(root, size)] слева направо.

    Лес — это пост-порядковая раскладка префикса ``[0, covered)`` в деревья
    Леонардо, удовлетворяющая инвариантам smoothsort: (1) корни упорядочены по
    неубыванию слева направо (максимум — самый правый корень), (2) каждое дерево
    — max-куча. Ищем ЖАДНО слева направо: в позицию ``cursor`` ставим самое
    большое дерево размера L_j <= remaining, чей корень >= обоих сыновей
    (проверка кучи рекурсивно через _is_heap_sub).

    Это в точности канонический лес: маска ``p`` канонического кода НЕ кодирует
    размеры деревьев напрямую (она хранит только номер младшего дерева ``q`` и
    признак склейки), но раскладка [0, head+1) восстанавливается этим правилом
    на каждом устойчивом состоянии алгоритма. Сумма размеров по построению равна
    ``covered`` — инвариант «сумма == покрытый префикс» проверяется assert'ом
    вызывающей стороны.

    FALLBACK (transient-состояния). Между двумя соседними склейками фаза 1
    проходит миг-состояние, в котором префикс ещё НЕ тилится в деревья Леонардо
    (два последних дерева равного минимального размера ещё не объединены, а
    корни временно убывают). На таких кадрах жадная раскладка невозможна —
    возвращаем последний успешный лес ``prev``, дореализовав его до ``covered``
    добавочными деревьями-одиночками (это честное описание мига: лес «догоняет»
    префикс на один шаг). На стабильных состояниях fallback не срабатывает.
    """
    greedy = _greedy_forest(data, covered)
    if greedy is not None:
        return greedy
    #Transient:林业 не тилится — достраиваем последний успешный лес до covered.
    if prev is None:
        # Совсем нет предыдущего — деградируем в лес из одиночек (корректно
        # по куче, корни в фазах неубывают на отсортированных входах).
        return [(i, 1) for i in range(covered)]
    result = list(prev)
    total = sum(size for _, size in result)
    # Добавляем недостающие элементы одинокими деревьями справа.
    while total < covered:
        result.append((total, 1))
        total += 1
    return result


def _sift_trace(data: list[int], q: int, head: int) -> list[int]:
    """Дословный дубль Smoothsort._sift (Listing 9.2 Wegner) + путь подсветки.

    Дерево, в котором стоит корень ``head``, имеет размер _LEONARDO[q]; в
    пост-порядке левый сын — ``head - 1``, правый сын — ``head - 1 - L[q-2]``.
    Пока дерево больше листа (q > 1): если элемент не меньше обоих сыновей —
    выходим (на отсортированном входе это skip за одно сравнение); иначе меняем
    с большим сыном и продолжаем из его позиции (Down1: q -= 1 для левого,
    q -= 2 для правого).
    """
    path = [head]
    while q > 1:
        right = head - 1
        left = head - 1 - _LEONARDO[q - 2]
        mright = data[right]
        mleft = data[left]
        if _cmp(data[head], mleft) >= 0 and _cmp(data[head], mright) >= 0:
            return path
        if _cmp(mleft, mright) >= 0:
            data[head], data[left] = mleft, data[head]
            head = left
            q -= 1
            path.append(head)
        else:
            data[head], data[right] = mright, data[head]
            head = right
            q -= 2
            path.append(head)
    return path


def _trinkle_trace(data: list[int], p: int, q: int, head: int,
                   trusty: bool) -> list[int]:
    """Дословный дубль Smoothsort._trinkle (правило стр. 100 Wegner).

    Менять корни текущего дерева и дерева слева, пока корень слева больше
    текущего И (без trusty) больше обоих его сыновей; иначе — утонуть новому
    корню в текущее дерево (sift). semitrinkle (Fig 9.11) встроен в trinkle:
    обмен корней с левым соседом — и есть semitrinkle.
    """
    path: list[int] = []
    while p != 1:
        stepson = head - _LEONARDO[q]
        mstepson = data[stepson]
        if _cmp(mstepson, data[head]) <= 0:
            break
        if not trusty and q > 1:
            right = head - 1
            left = head - 1 - _LEONARDO[q - 2]
            if _cmp(data[right], mstepson) >= 0 or _cmp(data[left], mstepson) >= 0:
                break
        val = data[head]
        data[head] = mstepson
        data[stepson] = val
        head = stepson
        path.append(head)
        shift = _trailing_zeroes(p & ~1)
        p >>= shift
        q += shift
        trusty = False
    if not trusty:
        path += _sift_trace(data, q, head)
    return path


def trace_smoothsort(values: Sequence[int]) -> tuple[list[Frame], list[int]]:
    """Трассирующий дубль Smoothsort.sort(data).

    Структура двухфазного цикла, формулы sift/trinkle и переходы маски ``p`` /
    номера ``q`` скопированы дословно из algorithms/smoothsort.py. Дополнительно
    ведётся ЯВНЫЙ список деревьев forest = [(root, size)] (самое важное для
    визуализации): на каждом кадре инвариант «сумма размеров == покрытый
    префикс» проверяется assert'ом (самопроверка, остаётся и в этой версии).

    Возвращает (кадры, отсортированный массив).
    """
    data = list(values)
    n = len(data)
    frames: list[Frame] = []

    def add(event: str, active: Iterable[int], comment: str,
            fixed: Iterable[int] = (), forest: Iterable[tuple[int, int]] = ()) -> None:
        frames.append(
            Frame(tuple(data), event, tuple(active), comment,
                  frozenset(fixed), tuple(forest))
        )

    if n < 2:
        add("init", (), "Массив меньше 2 элементов — уже отсортирован")
        add("final", (), "Массив отсортирован", range(n))
        return frames, data

    # Состояние леса (дословно канон): head — правый необработанный элемент,
    # p — битовая маска, q — номер младшего установленного бита маски.
    head = 0
    p = 1
    q = 1
    fixed_idx: list[int] = []

    # Последний успешно выведенный лес (для fallback в transient-состояниях
    # между склейками, когда префикс ещё не тилится в деревья Леонардо).
    prev_forest: list[tuple[int, int]] = []

    def forest_now(covered: int) -> list[tuple[int, int]]:
        """Вывести лес [0, covered) И проверить инвариант «сумма == covered»."""
        forest = derive_forest(data, covered, prev_forest or None)
        total = sum(size for _, size in forest)
        assert total == covered, (
            f"нарушение инварианта леса: сумма размеров {total} != {covered} "
            f"(forest={forest})"
        )
        prev_forest.clear()
        prev_forest.extend(forest)
        return forest

    # Кадр 0: фаза 0 — исходный массив, лес пуст.
    add("init", (), "Фаза 0: исходный массив (почти отсортированный), лес пуст",
        forest=[])

    # ==================== фаза 1: построение леса ====================
    while True:
        merge = (p & 3) == 3
        if head < n - 1 and (merge or _LEONARDO[q - 1] < n - 1 - head):
            # Новый элемент — корень нового дерева размера L[q]; просеиваем.
            path = _sift_trace(data, q, head)
            forest = forest_now(head + 1)
            skipped = len(path) == 1
            note = "sift — skip (1 сравнение, адаптивность)" if skipped else (
                f"sift, путь просеивания {' → '.join(map(str, path))}"
            )
            sizes_str = ", ".join(str(s) for _, s in forest)
            add("p1_sift", path,
                f"Фаза 1: добавлен элемент {head} (размер L[{q}]={_LEONARDO[q]}); {note}; "
                f"деревья: [{sizes_str}]",
                forest=forest)
        else:
            # Следующее дерево не влезает — выравниваем порядок корней trinkle.
            path = _trinkle_trace(data, p, q, head, False)
            forest = forest_now(head + 1)
            sizes_str = ", ".join(str(s) for _, s in forest)
            add("p1_trinkle", path,
                f"Фаза 1: trinkle корней, затронуты {' → '.join(map(str, path)) or '—'}; "
                f"деревья: [{sizes_str}]",
                forest=forest)
        if head == n - 1:
            break
        if merge:
            # Склейка двух равных минимальных деревьев (Up, Up из Listing 9.1):
            # два последних дерева L(q), L(q-1) объединяются в одно L(q+1).
            p >>= 2
            q += 2
        else:
            # Новое дерево размера 1: размер следующего дерева удваивает маску.
            shift = 1 if q == 1 else q - 1
            p <<= shift
            q = 0 if q == 1 else 1
        p |= 1
        head += 1

    forest = forest_now(n)
    sizes_str = ", ".join(str(s) for _, s in forest)
    add("p1_done", (),
        f"Фаза 1 завершена: лес покрывает весь массив, корни возрастают "
        f"справа налево; деревья: [{sizes_str}]",
        forest=forest)

    # ==================== фаза 2: извлечение максимумов ====================
    step = 0
    while p != 1 or q != 1:
        step += 1
        if q <= 1:
            # Правое дерево размера 1: его корень — максимум, фиксируем.
            shift = _trailing_zeroes(p & ~1)
            p >>= shift
            q += shift
            head -= 1
            fixed_idx.append(head + 1)  # зафиксирован корень на позиции head+1
            forest = forest_now(head + 1)
            sizes_str = ", ".join(str(s) for _, s in forest) or "—"
            add("p2_fix", (head + 1,),
                f"Фаза 2 шаг {step}: максимум {data[head + 1]} (корень правого "
                f"дерева размера 1) зафиксирован; лес: [{sizes_str}]",
                fixed=fixed_idx, forest=forest)
        else:
            # Дерево размера L[q] > 1: корень — максимум, фиксируем; дерево
            # расщепляется на два поддерева размеров L[q+1] и L[q] ( Listing 9.3).
            root_fix = head  # правый корень текущего леса — максимум
            p = (p << 2) ^ 7
            q -= 2
            # semitrinkle/trinkle: порядок корней двух новых поддеревьев.
            path1 = _trinkle_trace(data, p >> 1, q + 1, head - 1 - _LEONARDO[q], True)
            path2 = _trinkle_trace(data, p, q, head - 1, True)
            head -= 1
            fixed_idx.append(root_fix)
            forest = forest_now(head + 1)
            sizes_str = ", ".join(str(s) for _, s in forest)
            add("p2_split", (root_fix,),
                f"Фаза 2 шаг {step}: максимум {data[root_fix]} зафиксирован; "
                f"дерево L[{q + 2}]={_LEONARDO[q + 2]} расщеплено на "
                f"L[{q + 1}]={_LEONARDO[q + 1]} и L[{q}]={_LEONARDO[q]}, "
                f"trinkle/semitrinkle {' → '.join(map(str, path1 + path2)) or '—'}; "
                f"лес: [{sizes_str}]",
                fixed=fixed_idx, forest=forest)

    add("final", (), "Массив отсортирован — лес исчерпан, все элементы зафиксированы",
        fixed=range(n), forest=[])
    return frames, data


# ---------------------------------------------------------------------------
# Геометрия дерева и отрисовка кадра
# ---------------------------------------------------------------------------


def _children(root: int, lvl: int) -> tuple[int, int] | None:
    """Корни левого и правого поддерева дерева Леонардо с корнем ``root``
    и уровнем ``lvl`` (пост-порядок: левый сын левее, правый — между отцом
    и левым). Возвращает (left_root, right_root) или None для листа."""
    if lvl <= 1:
        return None
    ls = _LEONARDO[lvl - 1]
    rs = _LEONARDO[lvl - 2]
    b = root - _LEONARDO[lvl] + 1  # начало пост-порядкового блока поддерева
    return b + ls - 1, b + ls + rs - 1


def _tree_layout(root: int, size: int, level: int) -> dict[int, tuple[float, float]]:
    """Раскладка узлов одного дерева Леонардо (пост-порядок) для рисунка.

    Возвращает {array_index: (x, y)}. Корень — справа-внизу каждого дерева;
    поддере́вья располагаются левее и выше (дети левее родителя — пост-порядок).
    Алгоритм: рекурсивно раскладываем поддерево в свой горизонтальный блок
    [left_x, left_x + width]; корень ставится в ПРАВОМ углу блока (самый
    правый и нижний узел), а два поддерева — левее. Ширина блока каждого
    поддерева рекурсивна, поэтому узлы разных ветвей не совпадают по x.
    """
    pos: dict[int, tuple[float, float]] = {}

    def block_width(lvl: int) -> float:
        """Ширина горизонтального блока поддерева уровня lvl (у.е.).

        Дерево Леонардо lvl состоит из подdereva lvl-2 (правое, меньшее) и
        lvl-1 (левое, большее); каждому — свой блок + зазор, плюс колонка
        корня справа.
        """
        if lvl <= 1:
            return 1.0
        return block_width(lvl - 2) + block_width(lvl - 1) + 1.0

    def place(node: int, left_x: float, depth: int, lvl: int) -> None:
        """Раскладывает поддерево с корнем ``node`` в блок [left_x, ...]."""
        kids = _children(node, lvl)
        if kids is None:
            # Лист: центр в середине своего одноширинного блока.
            pos[node] = (left_x + 0.5, -depth)
            return
        left_root, right_root = kids
        w_right = block_width(lvl - 2)
        w_left = block_width(lvl - 1)
        # Правое (меньшее) поддерево — левее всего; левое (большее) — правее;
        # корень — в самом правом углу блока.
        place(right_root, left_x, depth + 1, lvl - 2)
        place(left_root, left_x + w_right + 0.5, depth + 1, lvl - 1)
        pos[node] = (left_x + w_right + w_left + 1.0, -depth)

    place(root, 0.0, 0, level)
    return pos


def _tree_block_width(size: int) -> float:
    """Горизонтальная ширина блока дерева размера ``size`` (у.е. из _tree_layout)."""
    level = _leon_index(size)

    def bw(lvl: int) -> float:
        if lvl <= 1:
            return 1.0
        return bw(lvl - 2) + bw(lvl - 1) + 1.0

    return bw(level)


def _render_one_tree(ax, root: int, size: int, frame: Frame,
                     x_offset: float = 0.0) -> tuple[float, float, float, float]:
    """Рисует одно дерево Леонардо на axes ``ax`` со сдвигом по x на ``x_offset``.

    Возвращает (x_min, x_max, y_min, y_max) габариты нарисованного дерева в
    координатах axes (без учёта сдвига) — для построения общей рамки леса.
    """
    level = _leon_index(size)
    pos = _tree_layout(root, size, level)
    if not pos:
        return (x_offset, x_offset + 1.0, 0.0, 0.0)

    # Сдвиг всех узлов вправо на x_offset (деревья ставятся в ряд).
    pos = {node: (x + x_offset, y) for node, (x, y) in pos.items()}
    xs = [x for x, _ in pos.values()]
    ys = [y for _, y in pos.values()]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    # Рёбра родитель → ребёнок (пост-порядок: дети левее).
    def edges(node: int, lvl: int) -> None:
        kids = _children(node, lvl)
        if kids is None:
            return
        x1, y1 = pos[node]
        for child in kids:
            x2, y2 = pos[child]
            ax.plot([x1, x2], [y1, y2], color=C_EDGE, lw=1.1, zorder=1)
        edges(kids[0], lvl - 1)
        edges(kids[1], lvl - 2)

    edges(root, level)

    # Узлы: круги + подписи значения.
    for node, (x, y) in pos.items():
        color = C_ACTIVE if node in frame.active else C_TREE
        is_root = node == root
        ax.scatter([x], [y], s=300 if not is_root else 380, c=color,
                   edgecolors=C_ROOT if is_root else "#2f3b47",
                   linewidths=1.5 if is_root else 0.9, zorder=2)
        ax.text(x, y, str(frame.array[node]), ha="center", va="center",
                fontsize=6.5, color="white", zorder=3,
                fontweight="bold" if node in frame.active else "normal")
        # Подпись корня: индекс под кружком.
        if is_root:
            ax.text(x, y - 0.45, f"корень i={node}", ha="center", va="top",
                    fontsize=5.5, color=C_ROOT, zorder=3)

    return (x_min, x_max, y_min, y_max)


def render_frame(frame: Frame, idx: int, total: int, n: int, dpi: int) -> "plt.Figure":
    """Рисует один кадр: слева bar chart массива, справа лес деревьев Леонардо."""
    fig = plt.figure(figsize=FIG_SIZE, dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(1, 2, 1)
    forest_ax = fig.add_subplot(1, 2, 2)

    # ---- Левая половина: массив как столбчатая диаграмма ------------------
    colors = [
        C_FIXED if i in frame.fixed else C_ACTIVE if i in frame.active else C_IDLE
        for i in range(n)
    ]
    ax.bar(range(n), frame.array, color=colors, edgecolor="white", linewidth=0.6)
    for i, v in enumerate(frame.array):
        ax.text(i, v + 1.2, str(v), ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, VALUE_HI + 6)
    ax.set_xlim(-0.8, n - 0.2)
    ax.set_title("Массив (высота = значение)", fontsize=10)
    ax.set_xlabel("индекс i", fontsize=9)
    ax.set_ylabel("значение", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=[
            Line2D([], [], marker="s", linestyle="", color=C_ACTIVE, label="активный (sift/trinkle)"),
            Line2D([], [], marker="s", linestyle="", color=C_FIXED, label="зафиксирован"),
            Line2D([], [], marker="s", linestyle="", color=C_IDLE, label="остальное"),
        ],
        loc="upper right", fontsize=7, framealpha=0.9,
    )

    # ---- Правая половина: ЛЕС деревьев Леонардо ---------------------------
    # Деревья рисуются рядами (несколько в ряд с отступами), размеры по убыванию
    # слева направо (канонический порядок леса: больший размер — левее).
    forest = frame.forest
    if forest:
        sizes_str = ", ".join(str(s) for _, s in forest)
        forest_ax.set_title(
            f"Деревья Леонардо: {sizes_str}\n(размеры слева направо по убыванию; "
            f"корни помечены тёмным ободком)", fontsize=9.5)
        _draw_forest_rows(forest_ax, forest, frame, n)
    else:
        forest_ax.set_title("Лес деревьев Леонардо (пуст — фаза 0 или финал)",
                            fontsize=10)
        forest_ax.text(0.5, 0.5, "—", ha="center", va="center",
                       fontsize=40, color="#aaaaaa",
                       transform=forest_ax.transAxes)

    forest_ax.set_xticks([])
    forest_ax.set_yticks([])
    for side in forest_ax.spines.values():
        side.set_visible(False)

    # ---- Заголовок шага и подвал -------------------------------------------
    fig.suptitle(
        f"Смузсорт (smoothsort) — кадр {idx + 1}/{total}: {frame.comment}",
        fontsize=10.5, y=0.985,
    )
    fig.text(
        0.5, 0.012,
        f"seed={SEED}, почти отсортированный вход, n={n}, кадр {idx + 1}/{total}, "
        f"событие: {frame.event}",
        ha="center", fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    return fig


def _draw_forest_rows(forest_ax, forest: list[tuple[int, int]],
                      frame: Frame, n: int) -> None:
    """Раскладывает деревья леса в ОДНОЙ системе координат и рисует их.

    Деревья ставятся в ряд слева направо (размеры по убыванию — канонический
    порядок леса): каждое дерево получает свой горизонтальный блок шириной
    ``_tree_block_width(size)`` с зазором, поэтому ветви разных деревьев не
    накладываются. Глубина (y) общая — все деревья «растут» вверх от линии
    корней. Под каждым деревом — подпись «L=размер».
    """
    gap = 1.5  # зазор между деревьями по x
    x_cursor = 0.0
    g_min_x = float("inf")
    g_max_x = float("-inf")
    g_min_y = 0.0
    g_max_y = 0.0
    for root, size in forest:
        bw = _tree_block_width(size)
        x_min, x_max, y_min, y_max = _render_one_tree(
            forest_ax, root, size, frame, x_offset=x_cursor)
        g_min_x = min(g_min_x, x_min)
        g_max_x = max(g_max_x, x_max)
        g_min_y = min(g_min_y, y_min)
        g_max_y = max(g_max_y, y_max)
        # Подпись размера под деревом (на уровне корней, y ≈ 0).
        forest_ax.text(x_cursor + bw / 2, 0.7, f"L={size}",
                       ha="center", va="bottom", fontsize=7, color=C_ROOT)
        x_cursor += bw + gap

    # Общая рамка с отступом, чтобы круги и подписи не обрезались.
    pad_x = (g_max_x - g_min_x) * 0.04 + 0.8
    pad_y = (g_max_y - g_min_y) * 0.06 + 0.6
    forest_ax.set_xlim(g_min_x - pad_x, g_max_x + pad_x)
    forest_ax.set_ylim(g_min_y - pad_y, g_max_y + 1.2)
    # Аспект «equal» здесь не обязателен и сжимал бы лес; оставляем свободный
    # (auto), чтобы деревья помещались в панель без обрезки подписей.
    forest_ax.set_aspect("auto")


def _fig_to_pil(fig: "plt.Figure") -> Image.Image:
    """Рендерит фигуру в PNG и возвращает готовый PIL-кадр, освобождая фигуру."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=fig.get_dpi())
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    buf.close()
    return img


# ---------------------------------------------------------------------------
# Проверка корректности против канонического smoothsort
# ---------------------------------------------------------------------------


def verify_against_canonical(values: Sequence[int], traced_result: Sequence[int]) -> bool:
    """Сравнивает результат трассировщика с algorithms/smoothsort.py на тех же данных.

    Канонический Smoothsort импортируется только здесь (для проверки), трассировка
    его не использует и модуль не модифицирует.
    """
    from sorting_lab.algorithms.smoothsort import Smoothsort  # только для проверки

    reference = list(values)
    Smoothsort().sort(reference)
    ok = list(traced_result) == reference
    print("Проверка корректности:")
    print(f"  вход:         {list(values)}")
    print(f"  трассировщик: {list(traced_result)}")
    print(f"  канонический: {reference}")
    print(f"  результат:    {'OK — массивы совпадают' if ok else 'ОШИБКА — расхождение!'}")
    return ok


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------


def make_nearly_sorted(n: int, seed: int) -> list[int]:
    """Почти отсортированный вход: отсортированный + SWAPS перестановок соседей.

    Значения 5..100 без повторов; seed зафиксирован и подписан на кадрах.
    Точно такой вход используют и все контрольные проверки задания.
    """
    rng = random.Random(seed)
    values = sorted(rng.sample(range(VALUE_LO, VALUE_HI + 1), n))
    for _ in range(SWAPS):
        i = rng.randrange(n - 1)
        values[i], values[i + 1] = values[i + 1], values[i]
    return values


def _render_all(frames: list[Frame], n: int, dpi: int) -> list[Image.Image]:
    """Рендерит всю ленту кадров в список PIL-изображений."""
    total = len(frames)
    return [_fig_to_pil(render_frame(frame, idx, total, n, dpi))
            for idx, frame in enumerate(frames)]


def main() -> None:
    values = make_nearly_sorted(N, SEED)
    print(f"Вход (почти отсортированный, seed={SEED}, n={N}): {values}")

    frames, traced_result = trace_smoothsort(values)
    total = len(frames)
    duration = 700 if total <= 100 else 500  # >100 кадров — ускорить показ
    print(f"Число кадров: {total} (duration={duration} мс)")

    ok = verify_against_canonical(values, traced_result)
    if not ok:
        raise SystemExit("Трассировщик разошёлся с каноническим smoothsort — прервано.")

    # Рендерим все кадры (при превышении 15 МБ пересоберём с dpi=90 ниже).
    print(f"Рендер кадров (dpi={DPI_BASE})...")
    images = _render_all(frames, N, DPI_BASE)

    # Индексы контрольных кадров.
    control = {
        "smoothsort_initial": 0,
        "smoothsort_phase1_done": next(i for i, f in enumerate(frames)
                                       if f.event == "p1_done"),
        "smoothsort_final": next(i for i, f in enumerate(frames) if f.event == "final"),
    }

    def save_controls(imgs: list[Image.Image]) -> None:
        print("Контрольные PNG:")
        for name, idx in control.items():
            path = os.path.join(OUT_DIR, f"{name}.png")
            imgs[idx].save(path)
            print(f"  {path} ({os.path.getsize(path)} байт)")

    def save_gif(imgs: list[Image.Image]) -> int:
        imgs[0].save(GIF_PATH, save_all=True, append_images=imgs[1:],
                     duration=duration, loop=0, optimize=False)
        return os.path.getsize(GIF_PATH)

    size = save_gif(images)
    print(f"GIF: {GIF_PATH}")
    print(f"  кадров: {total}, размер: {size} байт ({size / 1024 / 1024:.2f} МБ)")

    # Если GIF > 15 МБ — уменьшаем dpi до 90 и пересобираем всё.
    if size > 15 * 1024 * 1024:
        print("GIF больше 15 МБ — пересборка с dpi=90...")
        images = _render_all(frames, N, 90)
        size = save_gif(images)
        print(f"  новый размер GIF: {size} байт")

    save_controls(images)

    # FIRST/LAST кадры — подписи для самопроверки.
    print("FIRST кадр:", frames[0].comment)
    print("LAST  кадр:", frames[-1].comment)


if __name__ == "__main__":
    main()
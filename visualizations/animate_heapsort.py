"""Анимация работы пирамидальной сортировки (heapsort): массив + дерево кучи.

Это ТРАССИРУЮЩИЙ ДУБЛЬ sort_range из src/sorting_lab/algorithms/heapsort.py,
сделанный исключительно для визуализации: канонический код алгоритма —
``algorithms/heapsort.py`` (правило «один файл — один алгоритм» не нарушается,
этот файл живёт вне src/ и в измерительном стенде не участвует). Модуль
algorithms/heapsort.py при построении трассировки НИКОГДА не импортируется
и не модифицируется; канонический Heapsort подключается только в функции
проверки корректности (п. 7 задания) — сравнить результат трассировщика
с эталоном на тех же данных.

Что делает скрипт:
1. Генерирует массив из N случайных значений 5..100 без повторов (seed фиксирован).
2. Трассирующая копия sort_range собирает кадры-состояния:
   (снимок массива, тип события, активные индексы, комментарий).
3. Для каждого кадра рисует: слева bar chart массива (активные — оранжевые,
   зафиксированные — тёмно-зелёные, остальные — серо-голубые), справа дерево
   кучи на активном префиксе (координаты узла уровня d, позиции p:
   x = (p + 0.5) / 2**d, y = -d; дети — формулы 2i+1 и 2i+2).
4. Сохраняет один GIF (visualizations/heapsort_animation.gif) и три
   контрольных PNG: heap_initial.png, heap_build_done.png, heap_final.png.

Запуск:  PYTHONPATH=src python3 visualizations/animate_heapsort.py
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

SEED = 7                 # фиксированный seed — воспроизводимость кадров
N = 16                   # размер массива (15..20), значения 5..100 без повторов
VALUE_LO, VALUE_HI = 5, 100

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
GIF_PATH = os.path.join(OUT_DIR, "heapsort_animation.gif")

# Палитра: активные элементы, зафиксированные (финальные), остальные, дерево.
C_ACTIVE = "#ff8c00"     # оранжевый — сравниваемые/меняемые сейчас
C_FIXED = "#1b5e20"      # тёмно-зелёный — элемент занял финальное место
C_IDLE = "#7f9db9"       # серо-голубой — неактивный элемент массива
C_TREE = "#4a7ba7"       # цвет неактивных узлов дерева
C_EDGE = "#9aa5b1"       # цвет рёбер дерева

FIG_SIZE = (12.0, 5.5)   # дюймов
DPI_BASE = 110           # базовый dpi -> GIF ~1320x605 px; при >15 МБ падает до 90


# ---------------------------------------------------------------------------
# Кадр трассировки
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Frame:
    """Одно состояние визуализации: снимок массива и метаданные события.

    array — копия массива на момент события (снимок, а не ссылка);
    event — тип события (init / build_sift / build_done / swap_pre / swap_post /
    sift / final);
    active — индексы массива, которые сейчас «работают» (подсветка);
    comment — человекочитаемый комментарий для заголовка кадра;
    fixed — индексы зафиксированных (финальных) элементов.
    """

    array: tuple[int, ...]
    event: str
    active: tuple[int, ...]
    comment: str
    fixed: frozenset[int] = field(default_factory=frozenset)


# ---------------------------------------------------------------------------
# Трассирующий дубль heapsort (без импорта algorithms/heapsort.py)
# ---------------------------------------------------------------------------


def _cmp(a: Any, b: Any) -> int:
    """Мини-компаратор для визуализации: >0 если a больше, <0 если a меньше.

    Семантика совпадает с sorting_lab.base.default_compare. Прямое сравнение
    здесь допустимо: файл — вне src/, в измерительном стенде не участвует и
    счётчик сравнений не ведёт.
    """
    return (a > b) - (a < b)


def _sift_trace(data: list[int], root: int, size: int) -> list[int]:
    """Трассирующий дубль Heapsort._sift_down: просеивает узел root вниз.

    Отличия от канонической версии: (1) сравнение через локальный _cmp;
    (2) дополнительно возвращается путь просеивания — список индексов,
    которые посетил элемент (для подсветки на кадре). Логика циклов,
    формулы детей (2*root+1, 2*root+2) и условие остановки скопированы
    дословно из algorithms/heapsort.py.
    """
    path = [root]
    while True:
        left = 2 * root + 1
        right = 2 * root + 2
        largest = root

        if left < size and _cmp(data[left], data[largest]) > 0:
            largest = left
        if right < size and _cmp(data[right], data[largest]) > 0:
            largest = right

        if largest == root:
            # Узел уже не меньше своих детей — свойство кучи восстановлено.
            return path

        data[root], data[largest] = data[largest], data[root]
        path.append(largest)
        root = largest


def trace_heapsort(values: Sequence[int]) -> tuple[list[Frame], list[int]]:
    """Трассирующий дубль Heapsort.sort_range(data, 0, n).

    Строит те же самые обмены, что и канонический алгоритм (структура циклов
    скопирована дословно), но на каждом значимом шаге добавляет кадр в ленту
    трассировки. Возвращает (кадры, отсортированный массив).
    """
    data = list(values)
    n = len(data)
    frames: list[Frame] = []

    def add(event: str, active: Iterable[int], comment: str,
            fixed: Iterable[int] = ()) -> None:
        frames.append(
            Frame(tuple(data), event, tuple(active), comment, frozenset(fixed))
        )

    # Кадр 0: фаза 0 — исходный массив до каких-либо обменов.
    add("init", (), "Фаза 0: исходный массив до построения кучи")

    # Этап 1. Построение кучи: от последнего родителя к корню.
    # На каждый узел — один кадр ПОСЛЕ просеивания с подсветкой пути.
    for start in range(n // 2 - 1, -1, -1):
        path = _sift_trace(data, start, n)
        add(
            "build_sift",
            path,
            f"Этап 1: построение кучи — просеивание вниз узла {start} "
            f"(путь: {' → '.join(map(str, path))})",
        )
    add("build_done", (), "Этап 1 завершён: массив — max-куча (пирамида построена)")

    # Этап 2. Разбор кучи: корень ↔ последний элемент зафиксированной части,
    # затем просеивание корня по уменьшенной куче.
    fixed: list[int] = []
    for end in range(n - 1, 0, -1):
        size = end + 1  # текущий размер кучи — префикс [0, size)
        add(
            "swap_pre",
            (0, end),
            f"Этап 2: обмен корня с последним — i=0 ↔ i={end} (размер кучи {size})",
            fixed,
        )
        data[0], data[end] = data[end], data[0]
        fixed.append(end)
        add(
            "swap_post",
            (0, end),
            f"Этап 2: обмен выполнен — элемент зафиксирован на позиции {end}",
            fixed,
        )
        path = _sift_trace(data, 0, end)
        add(
            "sift",
            path,
            f"Этап 2: куча уменьшена до {end} — восстановление просеиванием "
            f"корня (путь: {' → '.join(map(str, path))})",
            fixed,
        )

    add("final", (), "Массив отсортирован", range(n))
    return frames, data


# ---------------------------------------------------------------------------
# Отрисовка кадра
# ---------------------------------------------------------------------------


def _node_xy(i: int) -> tuple[float, float]:
    """Координаты узла i кучи: уровень d = floor(log2(i+1)), позиция p внутри уровня.

    Стандартная схема «heap as tree»: x = (p + 0.5) / 2**d, y = -d.
    """
    d = int(math.log2(i + 1))
    p = i - (2**d - 1)  # позиция узла слева на своём уровне (0-индексация)
    return (p + 0.5) / 2**d, -d


def render_frame(frame: Frame, idx: int, total: int, n: int, dpi: int) -> "plt.Figure":
    """Рисует один кадр: bar chart массива + дерево кучи на активном префиксе."""
    fig = plt.figure(figsize=FIG_SIZE, dpi=dpi)
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(1, 2, 1)
    tree = fig.add_subplot(1, 2, 2)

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
            Line2D([], [], marker="s", linestyle="", color=C_ACTIVE, label="активный"),
            Line2D([], [], marker="s", linestyle="", color=C_FIXED, label="зафиксирован"),
            Line2D([], [], marker="s", linestyle="", color=C_IDLE, label="остальное"),
        ],
        loc="upper right", fontsize=7, framealpha=0.9,
    )

    # ---- Правая половина: дерево кучи на активном префиксе ----------------
    # Зафиксированные элементы (хвост) в дерево не попадают.
    size = n - len(frame.fixed)
    pos = {i: _node_xy(i) for i in range(size)}

    # Рёбра родитель → ребёнок по формулам 2i+1 и 2i+2 (рисуем первыми, zorder ниже).
    for i in range(size):
        for child in (2 * i + 1, 2 * i + 2):
            if child < size:
                x1, y1 = pos[i]
                x2, y2 = pos[child]
                tree.plot([x1, x2], [y1, y2], color=C_EDGE, lw=1.3, zorder=1)

    # Узлы: круги (scatter — идеальные окружности при любом aspect) + подписи.
    xs, ys, node_colors = [], [], []
    for i in range(size):
        x, y = pos[i]
        xs.append(x)
        ys.append(y)
        node_colors.append(C_ACTIVE if i in frame.active else C_TREE)
    tree.scatter(xs, ys, s=430, c=node_colors, edgecolors="#2f3b47",
                 linewidths=1.1, zorder=2)
    for i in range(size):
        x, y = pos[i]
        tree.text(x, y, str(frame.array[i]), ha="center", va="center",
                  fontsize=8, color="white", zorder=3,
                  fontweight="bold" if i in frame.active else "normal")
        tree.text(x, y - 0.16, f"i={i}", ha="center", va="center",
                  fontsize=5.5, color="#555555", zorder=3)

    tree.set_title("Дерево кучи (активный префикс, дети: 2i+1 и 2i+2)", fontsize=10)
    tree.set_xlim(-0.04, 1.04)
    d_max = max(int(math.log2(size)) if size > 1 else 0, 0)
    tree.set_ylim(-d_max - 0.45, 0.3)
    tree.set_xticks([])
    tree.set_yticks([])
    for side in tree.spines.values():
        side.set_visible(False)

    # ---- Заголовок шага и подвал -------------------------------------------
    fig.suptitle(
        f"Пирамидальная сортировка — кадр {idx + 1}/{total}: {frame.comment}",
        fontsize=11, y=0.985,
    )
    fig.text(
        0.5, 0.012,
        f"seed={SEED}, размер массива n={n}, кадр {idx + 1}/{total}, "
        f"событие: {frame.event}",
        ha="center", fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    return fig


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
# Проверка корректности против канонического heapsort
# ---------------------------------------------------------------------------


def verify_against_canonical(values: Sequence[int], traced_result: Sequence[int]) -> bool:
    """Сравнивает результат трассировщика с algorithms/heapsort.py на тех же данных.

    Канонический Heapsort импортируется только здесь (для проверки), трассировка
    его не использует и модуль не модифицирует.
    """
    from sorting_lab.algorithms.heapsort import Heapsort  # только для проверки

    reference = list(values)
    Heapsort().sort_range(reference, 0, len(reference))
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


def _render_all(frames: list[Frame], dpi: int) -> list[Image.Image]:
    """Рендерит всю ленту кадров в список PIL-изображений."""
    total = len(frames)
    return [_fig_to_pil(render_frame(frame, idx, total, N, dpi))
            for idx, frame in enumerate(frames)]


def main() -> None:
    rng = random.Random(SEED)
    values = rng.sample(range(VALUE_LO, VALUE_HI + 1), N)

    frames, traced_result = trace_heapsort(values)
    total = len(frames)
    duration = 700 if total <= 100 else 400  # >100 кадров — ускорить показ
    print(f"Число кадров: {total} (duration={duration} мс)")

    ok = verify_against_canonical(values, traced_result)
    if not ok:
        raise SystemExit("Трассировщик разошёлся с каноническим heapsort — прервано.")

    # Рендерим все кадры (при превышении 15 МБ пересоберём с dpi=90 ниже).
    print(f"Рендер кадров (dpi={DPI_BASE})...")
    images = _render_all(frames, DPI_BASE)

    # Индексы контрольных кадров.
    control = {
        "heap_initial": 0,
        "heap_build_done": next(i for i, f in enumerate(frames) if f.event == "build_done"),
        "heap_final": next(i for i, f in enumerate(frames) if f.event == "final"),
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

    # Если GIF > 15 МБ — уменьшаем dpi до 90 (по условию) и пересобираем всё.
    if size > 15 * 1024 * 1024:
        print("GIF больше 15 МБ — пересборка с dpi=90...")
        images = _render_all(frames, 90)
        size = save_gif(images)
        print(f"  новый размер GIF: {size} байт")

    save_controls(images)

    # FIRST/LAST кадры — подписи для самопроверки.
    print("FIRST кадр:", frames[0].comment)
    print("LAST  кадр:", frames[-1].comment)


if __name__ == "__main__":
    main()

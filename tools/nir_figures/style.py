"""Стиль научных рисунков НИР: имена, цвета, размеры, типографика.

Все правила — дословно из ТЗ §2.2:
- цвета: двоичный Powersort #2455A4, четырёхпутевой #00786B, TimSort
  #7748A6, Pdqsort #B45113, классические методы #586572;
- шрифт DejaVu Sans (кириллица), десятичная запятая, пробелы-разрядники,
  знак «×» для множителей;
- размеры в дюймах через mm/25.4: основные рисунки 166×75–90 мм,
  приложения — до 170 мм высоты;
- pdf.fonttype = 42 (векторный текст), svg.fonttype = "none";
- fig.canvas.draw() перед экспортом, проверка рамок через get_window_extent;
- белый фон, тонкая сетка только по значимым делениям, без декоративных
  плашек; легенда не закрывает данные.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless-бэкенд — до импорта pyplot

import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.figure import Figure

MM = 1 / 25.4  # миллиметр в дюймах

# ---------------------------------------------------------------------------
# Глобальные настройки matplotlib (применяются один раз при импорте).
# ---------------------------------------------------------------------------
rcParams["pdf.fonttype"] = 42  # TrueType-шрифт в PDF, текст извлекается
rcParams["svg.fonttype"] = "none"  # текст остаётся текстом в SVG
rcParams["font.family"] = "DejaVu Sans"
rcParams["font.size"] = 9
rcParams["axes.facecolor"] = "white"
rcParams["figure.facecolor"] = "white"
rcParams["axes.grid"] = True
rcParams["grid.color"] = "#cccccc"
rcParams["grid.linewidth"] = 0.5
rcParams["axes.edgecolor"] = "#444444"
rcParams["axes.linewidth"] = 0.8
rcParams["xtick.color"] = "#333333"
rcParams["ytick.color"] = "#333333"
rcParams["text.color"] = "#222222"
rcParams["axes.labelcolor"] = "#222222"
rcParams["savefig.dpi"] = 350  # PNG не ниже 350 dpi (ТЗ §2.2)

# ---------------------------------------------------------------------------
# Цвета (ТЗ §2.2, дословно).
# ---------------------------------------------------------------------------
COLOR_PS2 = "#2455A4"    # двоичный Powersort — синий
COLOR_PS4 = "#00786B"    # четырёхпутевой Powersort — бирюзовый
COLOR_TIMSORT = "#7748A6"  # TimSort — фиолетовый
COLOR_PDQSORT = "#B45113"  # Pdqsort — тёмно-оранжевый
COLOR_CLASSIC = "#586572"  # классические методы — серый
# Оттенок посветлее для оставшихся реализаций на полосах all_series (§2.2:
# 10 реализаций различаются цветом, маркером И типом линии; фирменные цвета
# пяти основных — без изменений).
COLOR_CLASSIC_ALT = "#9aa3ab"
COLOR_CONTROL = "#586572"  # контроль (merge_sort / introsort) — серый
COLOR_DECREASE = "#00786B"  # снижение отношения — бирюзовый круг
COLOR_INCREASE = "#C0623B"  # рост отношения — терракотовый ромб
COLOR_NEUTRAL = "#8a8f98"   # нейтральные соединительные отрезки
COLOR_ZERO = "#444444"      # нулевая/ориентирная линия

# ---------------------------------------------------------------------------
# Имена алгоритмов: служебные имена в CSV → подписи на рисунках (ТЗ §2.2:
# «Вход Массера», «Powersort, до 4 серий» — на рисунке, ps4/median3_killer —
# только в CSV).
# ---------------------------------------------------------------------------
ALGO_LABELS = {
    "adaptive_heapsort": "Adaptive Heapsort",
    "bitonic_sort": "Bitonic Sort",
    "heapsort": "Heapsort",
    "introsort": "Introsort",
    "merge_sort": "Merge sort",
    "pdqsort": "Pdqsort",
    "powersort": "Powersort",
    "smoothsort": "Smoothsort",
    "splitsort": "Splitsort",
    "timsort": "TimSort",
    "ps4": "Powersort, до 4 серий",
    "C2": "Powersort, 2",
    "C4": "Powersort, до 4",
}

# Порядок строк в рисунке adverse_inputs и имена алгоритмов там (ТЗ §3.1):
# сверху вниз группы; внутри группы — Pdqsort, TimSort, двоичный Powersort,
# четырёхпутевой Powersort, Introsort.
ADVERSE_GROUPS = [
    ("median3_killer", "Перестановка Массера", "контроль — среднее по 30 перемешиваниям"),
    ("organpipe", "Органная труба", "контроль — среднее по 30 перемешиваниям"),
    ("interleaving", "Чередование ключей серий",
     "контроль — одна пара массивов с раздельными диапазонами"),
]
ADVERSE_ALGOS = ["pdqsort", "timsort", "powersort", "ps4", "introsort"]
ADVERSE_ALGO_SHORT = {
    "pdqsort": "Pdqsort",
    "timsort": "TimSort",
    "powersort": "Powersort, 2",
    "ps4": "Powersort, до 4",
    "introsort": "Introsort",
}

# семейства входов: служебное имя → заголовок панели (ТЗ §4.2)
DATASET_LABELS = {
    "random_uniform": "Случайные ключи",
    "sorted_ascending": "По возрастанию",
    "zigzag": "Зигзаг",
    "organpipe": "Органная труба",
    "runs_geometric": "Геометрические серии",
    "median3_killer": "Вход Массера",
}
DATASET_ORDER = [
    "random_uniform",
    "sorted_ascending",
    "zigzag",
    "organpipe",
    "runs_geometric",
    "median3_killer",
]

# Состав основной версии сводок (ТЗ §4.2): Powersort, TimSort, Pdqsort и
# контроль (merge_sort для random/ascending/zigzag/runs_geometric;
# introsort для organpipe/killer).
MAIN_CURVES = ["powersort", "timsort", "pdqsort"]
CONTROL_BY_DATASET = {
    "random_uniform": "merge_sort",
    "sorted_ascending": "merge_sort",
    "zigzag": "merge_sort",
    "runs_geometric": "merge_sort",
    "organpipe": "introsort",
    "median3_killer": "introsort",
}
ALL_ALGOS = [
    "adaptive_heapsort",
    "bitonic_sort",
    "heapsort",
    "introsort",
    "merge_sort",
    "pdqsort",
    "powersort",
    "smoothsort",
    "splitsort",
    "timsort",
]

# Маркеры и стили линий: разные маркеры и типы линий обязательны (ТЗ §2.2).
CURVE_STYLES = {
    "powersort": dict(color=COLOR_PS2, marker="o", linestyle="-", linewidth=1.4, markersize=4),
    "timsort": dict(color=COLOR_TIMSORT, marker="s", linestyle="-", linewidth=1.4, markersize=4),
    "pdqsort": dict(color=COLOR_PDQSORT, marker="^", linestyle="-", linewidth=1.4, markersize=4),
    "merge_sort": dict(color=COLOR_CONTROL, marker="v", linestyle="--", linewidth=1.2, markersize=4),
    "introsort": dict(color=COLOR_CONTROL, marker="v", linestyle="--", linewidth=1.2, markersize=4),
    "bitonic_sort": dict(color=COLOR_CLASSIC, marker="P", linestyle="-", linewidth=1.2, markersize=4),
    "heapsort": dict(color=COLOR_CLASSIC, marker="X", linestyle="-", linewidth=1.2, markersize=4),
    "smoothsort": dict(color=COLOR_CLASSIC_ALT, marker="D", linestyle="-.", linewidth=1.2, markersize=4),
    "splitsort": dict(color=COLOR_CLASSIC_ALT, marker="p", linestyle=":", linewidth=1.6, markersize=4.5),
    "adaptive_heapsort": dict(color=COLOR_CLASSIC_ALT, marker="h", linestyle="--", linewidth=1.2, markersize=4),
}

# ---------------------------------------------------------------------------
# Типографика: десятичная запятая, пробелы-разрядники, знак × (ТЗ §2.2).
# ---------------------------------------------------------------------------


def fmt_num(value: float, decimals: int = 0) -> str:
    """Число с десятичной запятой и пробелами между разрядами.

    Примеры: fmt_num(93684.37, 2) → «93 684,37»; fmt_num(3.018, 3) → «3,018».
    """
    text = f"{value:,.{decimals}f}"
    text = text.replace(",", "\u2009")  # узкий неразрывный пробел — разрядник
    text = text.replace(".", ",")
    return text


def fmt_ratio(value: float, decimals: int = 3) -> str:
    """Коэффициент с множителем ×: fmt_ratio(3.018) → «3,018×»."""
    return fmt_num(value, decimals) + "×"


def fmt_pct(value: float, decimals: int = 1) -> str:
    """Процент со знаком и десятичной запятой: «−43,1 %» / «+1,8 %»."""
    sign = "−" if value < 0 else "+"
    return f"{sign}{fmt_num(abs(value), decimals)} %"


def fmt_thousand(value: float, decimals: int = 1) -> str:
    """Значение в тысячах с одной запятой: 93,7."""
    return fmt_num(value / 1000.0, decimals)


def new_figure(width_mm: float, height_mm: float, **kwargs) -> Figure:
    """Фигура заданного физического размера (мм → дюймы через mm/25.4)."""
    return plt.figure(figsize=(width_mm * MM, height_mm * MM), **kwargs)


def draw_and_save(fig: Figure, path, *, formats=("pdf", "svg", "png"),
                  stem: str | None = None, dpi: int = 350,
                  strict_frames: bool = True) -> list:
    """Сохранить фигуру: canvas.draw(), проверка рамок, экспорт в форматы.

    Перед экспортом выполняется fig.canvas.draw() (ТЗ §2.2); bbox_inches
    намеренно НЕ используется — физический размер задаётся размерами фигуры
    в мм. Проверка рамок (check_frames) выявляет тексты, выходящие за холст:
    такой текст matplotlib не вписывает в PDF, и он теряется. При
    strict_frames=True обнаружение проблем — ошибка сборки.
    """
    import os

    fig.canvas.draw()
    problems = check_frames(fig)
    if problems and strict_frames:
        raise RuntimeError(
            "рамки текстов вне холста (исправьте компоновку):\n  "
            + "\n  ".join(problems)
        )
    if stem is None:
        stem = os.path.splitext(str(path))[0]
    saved = []
    for fmt in formats:
        target = f"{stem}.{fmt}"
        fig.savefig(target, dpi=dpi, facecolor="white")
        saved.append(target)
    return saved


def _vert_overlap(a, b) -> float:
    """Доля вертикального перекрытия двух экранных рамок (0…1)."""
    overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
    if overlap <= 0:
        return 0.0
    return overlap / min(a.height, b.height)


def check_frames(fig: Figure, axes=None, tolerance_px: float = 2.0,
                 ignore_vert_fraction: float = 0.34) -> list[str]:
    """Проверка рамок текстов: выход за холст и пересечения подписей.

    Для каждого Text в figure вычисляются экранные рамки через
    get_window_extent(renderer); возвращаются описания проблем (пустой список
    — всё в порядке). Вызов — после fig.canvas.draw().

    Перекрытие двух подписей разных строк (одна полностью выше другой,
    вертикальное перекрытие < 34 % меньшей рамки) считается допустимым
    соседством: так колонка имён ставит заголовок группы над верхней и
    помету контроля под нижней строкой группы. Полное перекрытие или
    перекрытие по горизонтали — проблема.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    problems: list[str] = []
    fig_w, fig_h = fig.canvas.get_width_height()
    texts = []
    for ax in (axes if axes is not None else fig.axes):
        texts.extend(ax.texts)
        if ax.get_xlabel():
            texts.append(ax.xaxis.label)
        if ax.get_ylabel():
            texts.append(ax.yaxis.label)
        if ax.get_title():
            texts.append(ax.title)
    for t in texts:
        if not t.get_text():
            continue
        try:
            bb = t.get_window_extent(renderer=renderer)
        except Exception:  # noqa: BLE001 — пустые/неотрисованные тексты
            continue
        if bb.x0 < -tolerance_px or bb.y0 < -tolerance_px \
                or bb.x1 > fig_w + tolerance_px or bb.y1 > fig_h + tolerance_px:
            problems.append(f"выход за холст: {t.get_text()!r} {bb}")
    # взаимное перекрытие подписей внутри одной оси (заголовки/метки осей
    # не считаем — они разведены Layout-ом)
    for ax in (axes if axes is not None else fig.axes):
        inner = [t for t in ax.texts if t.get_text()]
        boxes = []
        for t in inner:
            try:
                boxes.append((t.get_text(), t.get_window_extent(renderer=renderer)))
            except Exception:  # noqa: BLE001
                continue
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                (na, ba), (nb, bb2) = boxes[i], boxes[j]
                if not ba.overlaps(bb2):
                    continue
                if _vert_overlap(ba, bb2) < ignore_vert_fraction:
                    continue  # допустимое соседство разных строк
                problems.append(f"перекрытие подписей: {na!r} × {nb!r}")
    return problems


def mm_distance(ax, p1, p2, fig: Figure) -> float:
    """Расстояние между двумя точками данных в мм после масштабирования.

    Точки переводятся экранными координатами через ax.transData.transform,
    пиксели — в миллиметры через 25.4/fig.dpi (ТЗ §4.2, проверка совпадений).
    """
    import numpy as np

    a = ax.transData.transform(p1)
    b = ax.transData.transform(p2)
    return float(np.hypot(*(a - b)) * 25.4 / fig.dpi)
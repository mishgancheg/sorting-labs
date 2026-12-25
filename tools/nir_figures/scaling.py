"""Сводки масштабируемости: scaling_loglog, scaling_ratio, all_series (ТЗ §4.2).

- scaling_loglog: 6 панелей 2×3 (по одному на семейство входов), X = n (лог),
  Y = C (лог), настоящие размеры на оси; основной состав — Powersort, TimSort,
  Pdqsort и контроль (merge_sort для random/ascending/zigzag/runs_geometric;
  introsort для organpipe/killer — контроль указан в заголовке панели).
- scaling_ratio: те же панели, Y = q = C/(n·lg n), обе оси логарифмические,
  ориентир q = 1.
- all_series.pdf: 6 семейств × 10 реализаций × 2 метрики (C и moves);
  на страницу «семейство × метрика» — широкие полосы с ОДИНАКОВЫМИ осями,
  не более трёх кривых в полосе, участники подписаны ПРЯМО у полос справа
  от линий короткими выносками; в конце страницы — таблица точных значений
  при 64 000 по всем десяти реализациям семейства. В финале — справочная
  страница-сводка «все десять в одном» (6 панелей 2×3; метрики C и moves).

Размер 40 000 (60 строк scaling.csv) на сводках НЕ рисуется — об этом
явно сообщается в подписи каждой сводки (ТЗ §4.2, п.5).
"""

from __future__ import annotations

import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter

from . import style
from .data import GRID
from .style import (ALL_ALGOS, ALGO_LABELS, CONTROL_BY_DATASET, CURVE_STYLES,
                    DATASET_LABELS, DATASET_ORDER, draw_and_save, fmt_num)

#: Круглые десятичные деления для оси Y (метрика C).
_Y_TICKS_C = [1e2, 2e2, 5e2, 1e3, 2e3, 5e3, 1e4, 2e4, 5e4,
              1e5, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7]
#: Круглые десятичные деления для оси Y (метрика q).
_Y_TICKS_Q = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]

#: Метрики страниц all_series: служебное имя → подпись.
#: Для moves нормировка «на n·lg n» не вводится — объём пересылок не имеет
#: естественного n·lg n-ориентира, поэтому обе метрики абсолютные.
ALL_SERIES_METRICS = [("C", "Число сравнений C"), ("moves", "Число пересылок moves")]
#: Метрики сводной страницы «все десять в одном» (2×3, одна метрика на
#: страницу — иначе 12 кривых в панели не читаемы).
OVERVIEW_METRICS = ["C", "moves"]


def _nice_log_fmt():
    """Формат делений: настоящие значения с запятой и разрядниками."""
    return FuncFormatter(lambda value, _pos: fmt_num(value))


def _set_y_ticks(ax, ratio: bool) -> None:
    """Деления Y: круглые десятичные значения внутри диапазона панели.

    Для q (ratio) значения меньше 1 подписываются с одной-двумя цифрами после
    запятой («0,1», «0,05»…), иначе fmt_num с нулём знаков превратил бы их
    в «0» и шкала стала бы нечитаемой.
    """
    lo, hi = ax.get_ylim()
    _set_y_ticks_range(ax, lo, hi, ratio=ratio)


def _set_y_ticks_range(ax, lo: float, hi: float, *, ratio: bool) -> None:
    """Деления Y по заданному диапазону [lo, hi] (до вызова set_ylim)."""
    candidates = _Y_TICKS_Q if ratio else _Y_TICKS_C
    ticks = [v for v in candidates if lo <= v <= hi]
    if len(ticks) < 2:
        ticks = [lo * 2, hi / 2]
    ax.yaxis.set_major_locator(FixedLocator(ticks))

    def _fmt(v, _pos, ratio=ratio):
        if ratio and abs(v) < 1.0:
            return fmt_num(v, 2 if abs(v) < 0.1 else 1)
        return fmt_num(v)

    ax.yaxis.set_major_formatter(FuncFormatter(_fmt))


def _panel_common(ax, dataset: str, *, ratio: bool, slide: bool) -> None:
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(GRID)
    ax.xaxis.set_major_formatter(_nice_log_fmt())
    ax.grid(True, which="major", color="#cccccc", linewidth=0.5)
    ax.tick_params(labelsize=6.6 if not slide else 7.4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    control = CONTROL_BY_DATASET[dataset]
    ax.set_title(f"{DATASET_LABELS[dataset]}  ·  контроль: {ALGO_LABELS[control]}",
                 fontsize=8.2 if not slide else 9.0, loc="left", color="#222222")


def _equal_groups(piv: pd.DataFrame, metric: str) -> list[list[str]]:
    """Классы точного совпадения рядов (векторы из 8 значений метрики).

    Ряды с одинаковыми значениями во всех 8 точках ведем ОДНОЙ линией
    (ТЗ §4.2, п.2). Совпадение проверяется по векторам, не по округлённым q.
    Возвращает связные компоненты отношения «векторы равны».
    """
    ns = piv.index.to_numpy().astype(float)
    if metric == "C":
        vecs = {a: piv[a].to_numpy() for a in piv.columns}
    elif metric == "moves":
        vecs = {a: piv[a].to_numpy() for a in piv.columns}
    else:  # q
        vecs = {a: piv[a].to_numpy() / (ns * np.log2(ns)) for a in piv.columns}
    parent = {a: a for a in piv.columns}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    algs = list(piv.columns)
    for i in range(len(algs)):
        for j in range(i + 1, len(algs)):
            if np.array_equal(vecs[algs[i]], vecs[algs[j]]):
                ra, rb = find(algs[i]), find(algs[j])
                if ra != rb:
                    parent[rb] = ra
    groups: dict[str, list[str]] = {}
    for a in algs:
        groups.setdefault(find(a), []).append(a)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def _family_bands(piv: pd.DataFrame, metric: str) -> list[list[str]]:
    """Полосы семейственной страницы: BAND_GROUPS + совпадающие ряды вместе.

    Каждая логическая полоса (BAND_GROUPS) раскрывается в список классов
    точного совпадения рядов (ТЗ §4.2, п.2): классы, целиком лежащие внутри
    полосы, идут отдельными линиями (участники подписаны у линии); классы,
    пересекающие границу полос, ведем ОДНОЙ линией в полосе первого
    участника, чтобы не терять ни одну реализацию. Класс, который не
    укладывается в три участника, режется по 3 (защита от редкого случая).
    """
    groups = _equal_groups(piv, metric)
    # алгоритм → индекс полосы, которой он назначен
    band_of: dict[str, int] = {}
    for bi, names in enumerate(BAND_GROUPS):
        for a in names:
            band_of[a] = bi
    rest = [a for a in piv.columns if a not in band_of]
    if rest:  # защита: реализация не названа ни в одной полосе
        last = len(BAND_GROUPS) - 1
        for a in rest:
            band_of[a] = last
    bands: list[list[str]] = [[] for _ in BAND_GROUPS]
    for group in groups:
        bi = min(band_of[a] for a in group)
        target = bands[bi]
        if len(target) + len(group) <= 3:
            target.extend(group)
        else:
            # Переполнение: добавляем по одному, остаток — в следующую полосу.
            for a in group:
                if len(target) < 3:
                    target.append(a)
                else:
                    nxt = bi + 1
                    while nxt < len(bands) and len(bands[nxt]) >= 3:
                        nxt += 1
                    if nxt == len(bands):
                        raise RuntimeError(
                            f"не удалось уложить ряды {group} в полосы ≤ 3 ({metric})")
                    bands[nxt].append(a)
                    bi = nxt
    return [b for b in bands if b]


def _band_series(piv: pd.DataFrame, group: list[str], metric: str,
                 floor: float = 1e-3) -> list[tuple[float, float]]:
    """Y-значения группы в одной точке сетки.

    Для группы из совпадающих рядов значения равны; берём первый ряд.
    Нули (например, moves = 0 у powersort на отсортированном входе)
    на лог-оси не отображаются — заменяем малой долей шага сетки; floor
    задаёт абсолютный предел снизу (вызывается до вычисления диапазона).
    """
    ns = [float(v) for v in piv.index]
    if metric == "C" or metric == "moves":
        ys = [float(v) for v in piv[group[0]]]
    else:  # q
        ys = [float(v) / (n * math.log2(n)) for n, v in zip(ns, piv[group[0]])]
    lo, hi = min(ys), max(ys)
    step = math.log2(hi) - math.log2(lo) if lo > 0 and hi > lo else 6.0
    floor_rel = max(lo * 2.0 ** (-max(step, 3.0)), floor)
    return [(n, y if y > 0 else floor_rel) for n, y in zip(ns, ys)]


def build_summary_figure(regular: pd.DataFrame, *, ratio: bool = False,
                         slide: bool = False) -> Figure:
    """Сводка 2×3: основной состав кривых + контроль."""
    width_mm, height_mm = (254.0, 178.0) if slide else (166.0, 182.0)
    fig = style.new_figure(width_mm, height_mm)
    # bottom=0.145/0.175 — место снизу под ОБЩУЮ внешнюю легенду (ТЗ §4.2:
    # «одна общая внешняя легенда» под всеми панелями); физический размер
    # фигуры задан в мм, bbox_inches не используется.
    gs = fig.add_gridspec(
        3, 2, hspace=0.42, wspace=0.22,
        left=0.115 if not slide else 0.075, right=0.985,
        top=0.845 if not slide else 0.80,
        bottom=0.175 if not slide else 0.20,
    )
    legend_handles: dict[str, object] = {}
    for i, ds in enumerate(DATASET_ORDER):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        _panel_common(ax, ds, ratio=ratio, slide=slide)
        algos = ["powersort", "timsort", "pdqsort", CONTROL_BY_DATASET[ds]]
        for algo in dict.fromkeys(algos):
            sub = regular[(regular["dataset"] == ds) & (regular["algorithm"] == algo)]
            assert len(sub) == 8, f"ряд ({ds}, {algo}): ожидалось 8 точек, {len(sub)}"
            sub = sub.sort_values("n")
            ns = [int(v) for v in sub["n"]]
            cs = [float(v) for v in sub["comparisons"]]
            ys = [c / (n * math.log2(n)) for n, c in zip(ns, cs)] if ratio else cs
            st = dict(CURVE_STYLES[algo])
            # Кривые без label у осей — легенда на Fig одна общая (ТЗ §4.2);
            # handle для неё строим сами.
            handle = plt.Line2D([], [], **{k: v for k, v in st.items()
                                           if k != "label"})
            legend_handles[algo] = handle
            ax.plot(ns, ys, **st)
        if ratio:
            ax.axhline(1.0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
        _set_y_ticks(ax, ratio)
        for t in ax.get_yticklabels():
            t.set_fontsize(6.2 if not slide else 7.0)
        if i >= 4:
            ax.set_xlabel("Размер входа n", fontsize=8.0 if not slide else 8.8)
        if i % 2 == 0:
            ax.set_ylabel("q = C / (n·lg n)" if ratio else "Число сравнений C",
                          fontsize=8.0 if not slide else 8.8)
    # ОБЩАЯ внешняя легенда ПОД всеми панелями (ТЗ §4.2): loc='lower
    # center', ncol=4, в запасе снизу (bottom осей 0.175/0.20) — не
    # обрезается при экспорте без bbox_inches='tight'. Контроль помечен.
    legend_items = []
    for algo in ("powersort", "timsort", "pdqsort", "merge_sort", "introsort"):
        label = ALGO_LABELS[algo]
        if algo in ("merge_sort", "introsort"):
            label += " (контроль)"
        legend_items.append((legend_handles[algo], label))
    handles = [h for h, _ in legend_items]
    fig.legend(handles, [lab for _, lab in legend_items],
               loc="lower center", ncol=4, frameon=False,
               fontsize=7.0 if not slide else 7.8,
               handlelength=2.2, columnspacing=1.6,
               bbox_to_anchor=(0.5, 0.012 if not slide else 0.015))
    title = ("Масштабируемость: число сравнений в единицах n·lg n"
             if ratio else "Масштабируемость: число сравнений C (лог-лог)")
    fig.text(0.02, 0.955 if not slide else 0.93, title,
             fontsize=11.0 if not slide else 11.5, fontweight="bold")
    fig.text(0.02, 0.905 if not slide else 0.865,
             "Состав: Powersort, TimSort, Pdqsort + контроль (merge_sort; introsort — "
             "для трубы и Массера). Размер 40 000 не показан.",
             fontsize=6.8 if not slide else 7.6, color="#555555")
    fig.text(0.02, 0.012,
             "Сетка размеров: 500·2^j, j = 0…7 (m/n = 1,024 в каждой точке). "
             "Линейно выглядящий график не доказывает линейную сложность.",
             fontsize=6.4 if not slide else 7.0, color="#555555")
    return fig


# ---------------------------------------------------------------------------
# all_series.pdf: страницы «семейство × метрика», сводка и таблица значений.
# ---------------------------------------------------------------------------

#: Логическая группировка реализаций в полосы семейственных страниц
#: (ТЗ §4.2: широкие полосы с одинаковыми осями, максимум три кривых в
#: полосе, участники подписаны у полос):
#:   1 — Powersort-2 / TimSort / Pdqsort (современные);
#:   2 — Adaptive Heapsort / Splitsort / Introsort;
#:   3 — Heapsort / Merge sort / Smoothsort (классические);
#:   4 — Bitonic Sort отдельно: у него особая константа (сеть, а не
#:       сравнение-слияние), в общий класс он не входит.
#: Совпадающие ряды внутри полосы объединяются в одну линию с подписью всех
#: участников (_equal_groups); если группа длиннее трёх — режется по 3.
#: Реализация, не названная ни в одной полосе, добавляется в последнюю.
BAND_GROUPS = [
    ["powersort", "timsort", "pdqsort"],
    ["adaptive_heapsort", "splitsort", "introsort"],
    ["heapsort", "merge_sort", "smoothsort"],
    ["bitonic_sort"],
]


def _metric_column(regular: pd.DataFrame, metric: str) -> str:
    """Имя колонки значений для метрики (pivot_table)."""
    return "comparisons" if metric == "C" else metric


def _draw_bands(fig: Figure, piv: pd.DataFrame, metric: str,
                groups: list[list[str]], lo: float, hi: float) -> None:
    """Нарисовать страницы семейства: ЧЕТЫРЕ широкие полосы (≤3 кривых в каждой).

    Реализация ТЗ §4.2 («широкие полосы с одинаковыми осями и максимум
    тремя кривыми в каждой; рядом с каждой полосой подпиши участников»):
    подпанели-полосы с sharex (одинаковая ось X = n: общий лог-диапазон и
    деления; общий диапазон Y — «одинаковые оси»), кривые в каждой полосе —
    по классам совпадения рядов; участники подписаны у линий справа (конец
    кривой → выноска → подпись в колонке справа), имена полос — слева.
    """
    from matplotlib.lines import Line2D

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w, fig_h = fig.canvas.get_width_height()
    n_bands = len(groups)
    top, bottom = 0.845, 0.155
    band_h = (top - bottom) / n_bands
    left, plot_w = 0.10, 0.415              # ось (без колонки подписей)
    label_x = left + plot_w + 0.012         # левый край колонки подписей
    col_right = 0.768                       # правый край колонки подписей
    x_lim_right = GRID[-1] * 1.45           # X-запас справа под выноски
    y_lo, y_hi = math.log2(lo), math.log2(hi)

    def y_fig(v: float) -> float:
        """Значение Y (данные) → доля высоты фигуры (общий Y всех полос)."""
        return bottom + (math.log2(v) - y_lo) / (y_hi - y_lo) * (top - bottom)

    # Вертикальные позиции подписей: если концы двух кривых совпадают
    # (совпадающие ряды в разных полосах), подписи сдвигаем по вертикали,
    # чтобы они не наезжали друг на друга (минимальный зазор 0.030).
    placed: list[float] = []

    def label_y(raw_y: float) -> float:
        y = raw_y
        for _ in range(4):
            moved = False
            for other in placed:
                if abs(y - other) < 0.030:
                    y = other + 0.030
                    moved = True
            if not moved:
                break
        placed.append(y)
        return min(y, 0.985)

    for gi, group in enumerate(groups):
        ax = fig.add_axes([left, bottom + (n_bands - 1 - gi) * band_h,
                           plot_w, band_h])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xlim(GRID[0] / 1.3, x_lim_right)
        ax.set_ylim(lo, hi)
        ax.set_xticks(GRID)
        ax.xaxis.set_major_formatter(_nice_log_fmt())
        ax.grid(True, which="major", color="#cccccc", linewidth=0.5)
        ax.tick_params(labelsize=6.4)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        if gi == n_bands - 1:
            ax.set_xlabel("Размер входа n", fontsize=7.6)
        if gi == 0:
            ax.set_ylabel({"C": "Число сравнений C",
                           "moves": "Число пересылок moves",
                           "q": "q = C / (n·lg n)"}[metric], fontsize=7.6)
        ys_data = _band_series(piv, group, metric)
        ns = [float(n) for n, _ in ys_data]
        ysv = [y for _, y in ys_data]
        ax.plot(ns, ysv, **dict(CURVE_STYLES[group[0]]))
        # Подпись участников — у линии справа: конец кривой → выноска →
        # подпись в колонке подписей (fig-координаты; рамка проверяется ниже).
        last_x, last_y = ns[-1], ysv[-1]
        x_pt, y_pt = ax.transData.transform((last_x, last_y))
        y_text = label_y(y_fig(last_y))
        x_col_px, y_col_px = fig.transFigure.transform((label_x, y_text))
        ax.add_line(Line2D([x_pt, x_col_px - 2], [y_pt, y_col_px],
                           color="#bbbbbb", linewidth=0.5, zorder=2))
        # Подпись участников: 1 строка → 2 строки (порозну) → 3 строки
        # (по участнику); при нехватке места кегль уменьшается до 5.0 —
        # колонка подписей ограничена таблицей справа.
        parts = [ALGO_LABELS[a] for a in group]
        mid = (len(parts) + 1) // 2
        variants = [(" = ".join(parts), 5.8)]
        if mid < len(parts):
            variants.append((" = ".join(parts[:mid]) + " =\n"
                             + " = ".join(parts[mid:]), 5.8))
        if len(parts) > 2:
            variants.append((" = ".join(f"{p} =" if i < len(parts) - 1 else p
                                        for i, p in enumerate(parts)), 5.8))
        variants += [(text_v, 5.0) for text_v, _ in list(variants)]
        t = None
        for text_v, fs in variants:
            t = fig.text(label_x, y_text, text_v, transform=fig.transFigure,
                         va="center", ha="left", fontsize=fs, color="#333333")
            bb = t.get_window_extent(renderer=renderer)
            if bb.x1 <= col_right * fig_w and bb.y0 >= 0 and bb.y1 <= fig_h:
                break
            t.remove()
            t = None
        if t is None:
            raise RuntimeError(f"подпись полосы не влезает в колонку: {parts!r}")
        # Метка полосы «П N» — у верхнего левого угла полосы (участники
        # подписаны справа у линии; дубль имён слева не нужен).
        tb = fig.text(left + 0.008,
                      bottom + (n_bands - gi) * band_h - 0.012,
                      f"П {gi + 1}", transform=fig.transFigure,
                      va="center", ha="left", fontsize=5.6, color="#888888")
        bb = tb.get_window_extent(renderer=renderer)
        if bb.x1 > (left + 0.05) * fig_w or bb.y1 > fig_h:
            raise RuntimeError(f"метка полосы не влезает: П {gi + 1}")


def _family_page(regular: pd.DataFrame, *, metric: str, dataset: str) -> Figure:
    """Страница «семейство × метрика» для all_series: 10 реализаций, полосы ≤ 3.

    Полосы — ЧЕТЫРЕ широкие подпанели (≤3 кривых в каждой, ТЗ §4.2) с
    одинаковыми осями (sharex, общий Y); совпадающие ряды ведем ОДНОЙ
    линией с общей подписью. Участники полосы подписаны ПРЯМО у линии —
    справа от конца кривой короткой выноской. В конце страницы (правая
    колонка) — таблица точных значений при 64 000 по всем десяти реализациям.
    """
    width_mm, height_mm = 166.0, 150.0
    fig = style.new_figure(width_mm, height_mm)

    sub = regular[regular["dataset"] == dataset]
    col = _metric_column(regular, metric)
    piv = sub.pivot_table(index="n", columns="algorithm", values=col).sort_index()
    groups = _family_bands(piv, metric)
    # y-границы общие для всех полос (данные вписываются с запасом).
    all_ys = [y for group in groups for _, y in _band_series(piv, group, metric)]
    lo, hi = min(all_ys), max(all_ys)
    pad = 1.6 if metric != "q" else 1.35
    lo, hi = lo / pad, hi * pad
    _draw_bands(fig, piv, metric, groups, lo, hi)

    fig.text(0.03, 0.945,
             f"{DATASET_LABELS[dataset]} — {dict(ALL_SERIES_METRICS).get(metric, metric)}",
             fontsize=10.5, fontweight="bold")
    # Подзаголовок — ТРЕМЯ строками (перенос по ширине): одна длинная строка
    # не влезала в холст 166 мм и обрезалась справа (bbox x2=473,5 > 470,55).
    fig.text(0.03, 0.912,
             "Все десять реализаций в ЧЕТЫРЕХ широких полосах "
             "(одинаковые оси,",
             fontsize=6.8, color="#555555")
    fig.text(0.03, 0.886,
             "не более трёх кривых в полосе, участники подписаны у линий); "
             "совпадающие",
             fontsize=6.8, color="#555555")
    fig.text(0.03, 0.860,
             "ряды — одна линия с общими участниками. Размер 40 000 не показан.",
             fontsize=6.8, color="#555555")
    _add_values_table(fig, regular, dataset=dataset, metric=metric)
    return fig


def _add_values_table(fig: Figure, regular: pd.DataFrame, *, dataset: str,
                      metric: str) -> None:
    """Таблица точных значений при n = 64 000 — правая колонка страницы.

    Ровно 10 строк (по одной на реализацию семейства), без дублей: значения
    при 64 000 зависят от набора данных, поэтому таблица даётся для каждого
    семейства отдельно (страницы семейств) и для базового random_uniform
    (итоговая страница).
    """
    sub = regular[(regular["dataset"] == dataset) & (regular["n"] == 64000)]
    assert len(sub) == 10, f"значения при 64 000: ожидалось 10 строк, {len(sub)}"
    rows = []
    for algo in ALL_ALGOS:  # фиксированный порядок, без дублей
        c = int(sub.loc[sub["algorithm"] == algo, "comparisons"].iloc[0])
        m = int(sub.loc[sub["algorithm"] == algo, "moves"].iloc[0])
        if metric == "moves":
            rows.append([ALGO_LABELS[algo], fmt_num(m)])
        else:
            q = c / (64000 * math.log2(64000))
            rows.append([ALGO_LABELS[algo],
                         fmt_num(c) if metric == "C" else f"{q:.3f}".replace(".", ",")])
    axv = fig.add_axes([0.795, 0.13, 0.195, 0.72])
    axv.axis("off")
    title = {"C": "C", "moves": "moves", "q": "q"}[metric]
    t = axv.table(cellText=rows, colLabels=["Реализация", title],
                  loc="upper center", cellLoc="right")
    t.auto_set_font_size(False)
    t.set_fontsize(5.4)
    t.scale(1.0, 1.35)
    # Колонка значений — узкая (только числа); широкая колонка «Реализация»
    # не нужна: auto_set_column_width растягивает её и режет заголовок.
    for (ri, ci), cell in t.get_celld().items():
        cell.set_edgecolor("#dddddd")
        cell.set_width(0.34 if ci == 1 else 0.66)
        if ri == 0:
            cell.set_text_props(fontweight="bold")
        if ci == 0:
            cell.set_text_props(ha="left")
    # Заголовок таблицы — отдельным fig.text ВЫШЕ таблицы (set_title
    # накладывается на первую строку и наезжает на колонку «Реализация»);
    # полная формулировка метрики — здесь же, справа.
    fig.text(0.795, 0.915, "Точные значения", fontsize=7.0, color="#333333")
    fig.text(0.795, 0.885, f"{title} при n = 64 000", fontsize=6.4,
             color="#555555")


def build_all_ten_page(regular: pd.DataFrame, *, metric: str) -> Figure:
    """ФИНАЛЬНАЯ страница-сводка «все десять в одном» (6 панелей 2×3).

    Справочная страница для проверки, а не для НИР: допустимо показать все
    десять кривых в одной панели. Подписано в заголовке, что это полная
    версия (ТЗ §4.2, последний пункт).
    """
    width_mm, height_mm = 166.0, 130.0
    fig = style.new_figure(width_mm, height_mm)
    gs = fig.add_gridspec(3, 2, hspace=0.50, wspace=0.20,
                          left=0.085, right=0.985, top=0.80, bottom=0.13)
    col = _metric_column(regular, metric)
    for i, ds in enumerate(DATASET_ORDER):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks([GRID[0], GRID[2], GRID[4], GRID[6]])
        ax.xaxis.set_major_formatter(_nice_log_fmt())
        ax.grid(True, which="major", color="#cccccc", linewidth=0.4)
        ax.tick_params(labelsize=5.4)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.set_title(DATASET_LABELS[ds], fontsize=7.0, color="#222222")
        sub = regular[(regular["dataset"] == ds) & (regular["n"].isin(GRID))]
        piv = sub.pivot_table(index="n", columns="algorithm", values=col).sort_index()
        for algo in ALL_ALGOS:
            ns = [float(v) for v in piv.index]
            ys = [float(v) for v in piv[algo]]
            st = dict(CURVE_STYLES[algo])
            st["linewidth"] = 0.9
            st["markersize"] = 2.4
            if algo == "adaptive_heapsort":
                st["linestyle"] = "--"  # одна штриховая — только у adaptive
            ax.plot(ns, ys, **st)
        if metric == "q":
            ax.axhline(1.0, color="#666666", linewidth=0.6, linestyle="--")
    handles = [plt.Line2D([], [], **{k: v for k, v in CURVE_STYLES[a].items()
                                    if k not in ("label",)},
                          label=ALGO_LABELS[a]) for a in ALL_ALGOS]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.4,
               frameon=False, bbox_to_anchor=(0.5, 0.005))
    metric_name = dict(ALL_SERIES_METRICS).get(metric, "q = C / (n·lg n)")
    fig.text(0.03, 0.945,
             "Полная версия: все десять реализаций (метрика "
             f"{metric_name})",
             fontsize=10.0, fontweight="bold")
    fig.text(0.03, 0.90,
             "Справочная страница для проверки (не для НИР): в одной панели "
             "намеренно все десять кривых. Размер 40 000 не показан.",
             fontsize=6.8, color="#555555")
    return fig


def build_values_page(regular: pd.DataFrame,
                      dataset: str = "random_uniform") -> Figure:
    """ИТОГОВАЯ страница-сводка точных значений при n = 64 000.

    Значения при 64 000 зависят от набора данных (это нормально), поэтому
    таблица приводится для одного базового набора (по умолчанию — случайные
    ключи): 10 строк × колонки (алгоритм, C, moves, q). В заголовке указано,
    что для других наборов см. страницы семейств.
    """
    width_mm, height_mm = 166.0, 120.0
    fig = style.new_figure(width_mm, height_mm)
    ax = fig.add_axes([0.10, 0.06, 0.80, 0.78])
    ax.axis("off")
    rows = []
    for algo in ALL_ALGOS:  # фиксированный порядок, ровно 10 строк
        row = regular[(regular["dataset"] == dataset) & (regular["n"] == 64000)
                      & (regular["algorithm"] == algo)]
        assert len(row) == 1, f"нет единственного ряда ({algo}, {dataset}, 64000)"
        c = int(row["comparisons"].iloc[0])
        m = int(row["moves"].iloc[0])
        q = c / (64000 * math.log2(64000))
        rows.append([ALGO_LABELS[algo], fmt_num(c), fmt_num(m),
                     f"{q:.3f}".replace(".", ",")])
    table = ax.table(cellText=rows,
                     colLabels=["Реализация", "C при 64 000",
                                "moves при 64 000", "q при 64 000"],
                     loc="center", cellLoc="right")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.45)
    for (ri, ci), cell in table.get_celld().items():
        cell.set_edgecolor("#cccccc")
        if ri == 0:
            cell.set_text_props(fontweight="bold")
        if ci == 0:
            cell.set_text_props(ha="left")
    fig.text(0.03, 0.94, "Точные значения при n = 64 000 (seed 42)",
             fontsize=10.5, fontweight="bold")
    fig.text(0.03, 0.895,
             f"При n = 64 000, {DATASET_LABELS[dataset]} (базовый набор); "
             "q = C/(n·lg n). Для других наборов — страницы семейств выше.",
             fontsize=7.2, color="#555555")
    return fig


def render_scaling(regular: pd.DataFrame, out_dir, *, ratio: bool = False,
                   formats=("pdf", "svg", "png")) -> list[str]:
    """Отрисовать scaling_loglog или scaling_ratio."""
    name = "scaling_ratio" if ratio else "scaling_loglog"
    fig = build_summary_figure(regular, ratio=ratio)
    paths = draw_and_save(fig, os.path.join(str(out_dir), name), formats=formats)
    plt.close(fig)
    return paths


def render_all_series(regular: pd.DataFrame, out_dir) -> list[str]:
    """Собрать all_series.pdf: 12 страниц семейство×метрика + 2 сводки + значения.

    Порядок страниц: 6 семейств × метрика C, затем 6 семейств × метрика
    moves; далее ФИНАЛЬНАЯ страница-сводка «все десять в одном» (метрика C),
    полная версия той же сводки (метрика moves) и итоговая таблица точных
    значений при 64 000 для базового набора random_uniform.
    """
    import fitz  # pymupdf — склейка страниц в один PDF

    pages = []
    tmp_dir = os.path.join(str(out_dir), "_all_series_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    for metric, _title in ALL_SERIES_METRICS:
        for ds in DATASET_ORDER:
            fig = _family_page(regular, metric=metric, dataset=ds)
            path = os.path.join(tmp_dir, f"{metric}_{ds}.pdf")
            fig.canvas.draw()
            fig.savefig(path, facecolor="white")
            plt.close(fig)
            pages.append(path)
    # ФИНАЛЬНАЯ страница-сводка «все десять в одном» (справочная, 2×3).
    for metric in OVERVIEW_METRICS:
        fig = build_all_ten_page(regular, metric=metric)
        path = os.path.join(tmp_dir, f"all_ten_{metric}.pdf")
        fig.canvas.draw()
        fig.savefig(path, facecolor="white")
        plt.close(fig)
        pages.append(path)
    # Итоговая таблица точных значений при 64 000 (базовый набор).
    fig = build_values_page(regular)
    path = os.path.join(tmp_dir, "values_64000.pdf")
    fig.canvas.draw()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    pages.append(path)

    out_path = os.path.join(str(out_dir), "all_series.pdf")
    doc = fitz.open()
    for p in pages:
        doc.insert_pdf(fitz.open(p))
    doc.save(out_path)
    doc.close()
    for p in pages:
        os.remove(p)
    os.rmdir(tmp_dir)
    return [out_path]
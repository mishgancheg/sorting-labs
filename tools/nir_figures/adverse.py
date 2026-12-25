"""Рисунок adverse_inputs — «Кому и насколько мешает определённый порядок ключей?»

ТЗ §3.1: единая горизонтальная ось отношений R_C (лог, основание 2, диапазон
0,125…4 с делениями 0,125×/0,25×/0,5×/1×/2×/4× и отчётливой линией 1);
три группы строк, расположенные СВЕРХУ ВНИЗ в порядке «Перестановка Массера»,
«Органная труба», «Чередование ключей серий»; внутри каждой группы — пять
алгоритмов в фиксированном порядке Pdqsort, TimSort, Powersort 2,
Powersort до 4, Introsort; тонкий отрезок от 1 до значения и маркер на конце
(снижение — бирюзовый круг, рост — терракотовый ромб); числовая колонка
коэффициентов справа (3 знака).

Размеры: печать — 166×90 мм; слайд — 16:9 с перекомпонованными подписями.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, Formatter

from . import style
from .style import (ADVERSE_ALGOS, ADVERSE_ALGO_SHORT, ADVERSE_GROUPS,
                    COLOR_DECREASE, COLOR_INCREASE, draw_and_save, fmt_ratio)

_TICKS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
_GAP = 1.35  # зазор между группами (в «строках») под заголовки и пометы


class _TickFormatter(Formatter):
    """Деления оси X: «0,125×», «0,25×», «0,5×», «1×», «2×», «4×» (ТЗ §3.1)."""

    def __call__(self, value, pos=None):
        text = f"{value:g}".replace(".", ",")
        return text + "×"


def _row_positions() -> tuple[dict, float]:
    """Y-координаты 15 строк: первая группа — СВЕРХУ (наибольший Y).

    Возвращает (y_of, total_h), где y_of[(семейство, алгоритм)] — координата
    строки в данных, total_h — полная высота раскладки.
    """
    y_of: dict = {}
    n_groups = len(ADVERSE_GROUPS)
    n_algos = len(ADVERSE_ALGOS)
    for gi, (ds, _, _) in enumerate(ADVERSE_GROUPS):
        block_top = (n_groups - 1 - gi) * (n_algos + _GAP) + (n_algos - 1)
        for ai, algo in enumerate(ADVERSE_ALGOS):
            y_of[(ds, algo)] = block_top - ai
    total_h = (n_groups - 1) * (n_algos + _GAP) + (n_algos - 1)
    return y_of, total_h


def build_adverse_figure(summary: pd.DataFrame, *, slide: bool = False,
                         show_title: bool = True) -> Figure:
    """Собрать фигуру adverse_inputs из агрегированной таблицы (15 отношений).

    show_title=False убирает suptitle/подзаголовок и нижнюю сноску —
    врезка для for_teacher.pdf (дубль заголовка листа — дефект приёмки
    п.5b); данные, оси и числовая колонка R₍C₎ остаются на месте.
    """
    width_mm, height_mm = (254.0, 142.9) if slide else (166.0, 90.0)
    fig = style.new_figure(width_mm, height_mm)
    gs = fig.add_gridspec(
        1, 3, width_ratios=[0.335, 1.0, 0.185], wspace=0.02,
        left=0.345 if not slide else 0.30, right=0.985,
        top=0.82 if slide else 0.855, bottom=0.175 if slide else 0.155,
    )
    axn = fig.add_subplot(gs[0, 0])   # колонка имён алгоритмов
    ax = fig.add_subplot(gs[0, 1])    # область построения
    axc = fig.add_subplot(gs[0, 2])   # числовая колонка R_C
    axn.axis("off")
    axc.axis("off")

    y_of, total_h = _row_positions()

    # --- ось X: лог base 2, 0,125…4, деления и отчётливая линия 1 -----------
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.125, 4.0)
    ax.set_ylim(-0.9, total_h + 0.6)
    ax.xaxis.set_major_locator(FixedLocator(_TICKS))
    ax.xaxis.set_major_formatter(_TickFormatter())
    ax.axvline(1.0, color="#333333", linewidth=1.6, zorder=1)

    # --- строки: тонкий отрезок от 1 до отношения + маркер -------------------
    for ds, _, _ in ADVERSE_GROUPS:
        for algo in ADVERSE_ALGOS:
            row = summary[(summary["dataset"] == ds) & (summary["algorithm"] == algo)]
            assert len(row) == 1, f"ожидалось одно отношение для ({ds}, {algo})"
            r = float(row["ratio"].iloc[0])
            y = y_of[(ds, algo)]
            color = COLOR_DECREASE if r < 1.0 else COLOR_INCREASE
            # Маркеры различимы и в монохроме (ТЗ §2.2): у снижения — круг
            # с БЕЛОЙ заливкой и цветной обводкой, у роста — ромб с
            # ЗАПОЛНЕННОЙ цветной заливкой (тёмный контур). В grayscale
            # круг остаётся светлым, ромб — тёмным: различие по яркости.
            if r < 1.0:
                marker, mfc, mec, mew = "o", "white", color, 1.1
            else:
                marker, mfc, mec, mew = "D", color, "#333333", 0.8
            ax.plot([1.0, r], [y, y], color="#9aa0a8", linewidth=0.9,
                    solid_capstyle="butt", zorder=2)
            ax.plot([r], [y], marker=marker, color=color,
                    markerfacecolor=mfc, markeredgecolor=mec,
                    markeredgewidth=mew,
                    markersize=5.4 if slide else 4.6, zorder=4)

    # --- колонки имён и коэффициентов: координаты фигуры ---------------------
    # Текст размещается через fig.transFigure с пересчётом Y из данных оси:
    # так подписи гарантированно остаются в пределах холста.
    fig.canvas.draw()  # позиции и трансформации осей вычислены
    pn = axn.get_position()
    pc = axc.get_position()
    y_lo, y_hi = ax.get_ylim()

    def fig_xy(bbox, x_frac, y_data):
        x = bbox.x0 + x_frac * bbox.width
        y = bbox.y0 + (y_data - y_lo) / (y_hi - y_lo) * bbox.height
        return x, y

    # Подпись «1 — без изменения» у верхней линии (не перекрывает заголовок).
    ax.text(1.0, total_h + 0.28, "1 — без изменения", ha="center", va="bottom",
            fontsize=8.0 if slide else 7.0, color="#333333")

    for ds, title, note in ADVERSE_GROUPS:
        ys = [y_of[(ds, a)] for a in ADVERSE_ALGOS]
        # Заголовок группы — над верхней строкой, помета контроля — под нижней.
        axn.text(*fig_xy(pn, 0.985, max(ys) + 0.62), title,
                 transform=fig.transFigure,
                 ha="right", va="bottom", fontsize=7.6 if slide else 6.9,
                 color="#222222", fontweight="bold")
        axn.text(*fig_xy(pn, 0.985, min(ys) - 0.62), note,
                 transform=fig.transFigure,
                 ha="right", va="top", fontsize=5.8 if slide else 5.4,
                 color="#666666", style="italic")
        for algo in ADVERSE_ALGOS:
            axn.text(*fig_xy(pn, 0.985, y_of[(ds, algo)]), ADVERSE_ALGO_SHORT[algo],
                     transform=fig.transFigure, ha="right", va="center",
                     fontsize=7.0 if slide else 6.4, color="#222222")
    axn.set_xlim(0, 1)
    axn.set_ylim(y_lo, y_hi)

    # --- числовая колонка коэффициентов справа (3 знака) ---------------------
    for ds, _, _ in ADVERSE_GROUPS:
        for algo in ADVERSE_ALGOS:
            row = summary[(summary["dataset"] == ds) & (summary["algorithm"] == algo)]
            r = float(row["ratio"].iloc[0])
            axc.text(*fig_xy(pc, 0.06, y_of[(ds, algo)]), fmt_ratio(r, 3),
                     transform=fig.transFigure, va="center", ha="left",
                     fontsize=7.8 if slide else 7.0,
                     color=COLOR_DECREASE if r < 1.0 else COLOR_INCREASE)
    axc.set_xlim(0, 1)
    axc.set_title("R₍C₎", fontsize=8.4 if slide else 7.6, pad=4, color="#333333")

    # --- оформление ----------------------------------------------------------
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=8.2 if slide else 7.4)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", which="major", color="#cccccc", linewidth=0.5, zorder=0)
    ax.set_xlabel("Отношение числа сравнений к контролю (лог, основание 2)",
                  fontsize=9.0 if slide else 8.0, labelpad=2 if slide else 14)

    # suptitle/подзаголовок и сноска не рисуются, когда show_title=False
    # (врезка for_teacher: заголовок листа на странице — единственный).
    if show_title:
        fig.text(0.02, 0.945 if not slide else 0.925,
                 "Как порядок ключей меняет число сравнений (n = 8 000)",
                 fontsize=11.5 if slide else 10.5, fontweight="bold")
        fig.text(0.02, 0.885 if not slide else 0.862,
                 "Слева от 1 — меньше сравнений, справа — больше; коэффициент до трёх знаков — в правой колонке",
                 fontsize=7.6 if slide else 6.8, color="#555555")
        # Сноска — ТРЕМЯ строками (перенос по ширине): исходная одна длинная
        # строка не влезала в холст 166 мм и обрезалась справа (bbox выходил
        # за x2=470,55). Все строки короче левого края подписи оси X (x≈278 px)
        # и размещены ниже тиков (низ тиков y≈35 px из 354) — пересечений нет.
        footnote_fs = 6.6 if slide else 6.1
        fig.text(0.02, 0.098 if not slide else 0.088,
                 "В первых двух группах — только порядок тех же значений",
                 fontsize=footnote_fs, color="#555555")
        fig.text(0.02, 0.072 if not slide else 0.064,
                 "(контроль — среднее по 30 перемешиваний); в третьей — две",
                 fontsize=footnote_fs, color="#555555")
        fig.text(0.02, 0.046 if not slide else 0.040,
                 "перестановки с одинаковыми длинами серий.",
                 fontsize=footnote_fs, color="#555555")
    return fig


def render_adverse(summary: pd.DataFrame, out_dir, *, slide: bool = False,
                   formats=("pdf", "svg", "png")) -> list[str]:
    """Отрисовать и сохранить рисунок; вернуть список путей к файлам."""
    fig = build_adverse_figure(summary, slide=slide)
    name = "adverse_inputs_slide" if slide else "adverse_inputs"
    stem = os.path.join(str(out_dir), name)
    paths = draw_and_save(fig, stem, formats=formats)
    plt.close(fig)
    return paths
"""Рисунок modern_sorts — «Какой метод делает меньше сравнений?» (ТЗ §4.1).

Панель А: четыре строки в порядке «Powersort, 2» / «Powersort, до 4» /
«TimSort» / «Pdqsort»; на каждой две точки (случайные ключи / геометрические
серии), соединённые тонким нейтральным отрезком; X линейный, в тысячах
сравнений (видимый диапазон 60–135 тыс.); точные средние у концов.
Цвет и форма кодируют семейство входов, имя алгоритма подписано слева.

Панель Б: ΔM и ΔC четырёхпутевого прототипа относительно двоичного, в %;
формула ΔZ = 100·(среднее4/среднее2 − 1), усредняются значения, не проценты;
общая нулевая линия, шкала −50…+10 %; у каждой точки знак и одна цифра
после запятой.

Прототип «Powersort, до 4» — экспериментальный (использует до четырёх
серий за одно слияние); отметка об этом есть на рисунке.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from . import style
from .statistics_nir import MODERN_ROWS, pairwise_delta
from .style import (COLOR_PDQSORT, COLOR_PS2, COLOR_PS4, COLOR_TIMSORT,
                    draw_and_save, fmt_num, fmt_pct)

_FAMILIES = [
    ("random_uniform", "Случайные ключи", "#B45113", "o"),
    ("runs_geometric", "Геометрические серии", "#2455A4", "s"),
]
_ROW_COLORS = {
    "Powersort, 2": COLOR_PS2,
    "Powersort, до 4": COLOR_PS4,
    "TimSort": COLOR_TIMSORT,
    "Pdqsort": COLOR_PDQSORT,
}


def build_modern_figure(pilot: pd.DataFrame, *, slide: bool = False) -> Figure:
    """Собрать фигуру modern_sorts из pilot.csv (средние по 30 массивам)."""
    width_mm, height_mm = (254.0, 142.9) if slide else (166.0, 90.0)
    fig = style.new_figure(width_mm, height_mm)
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.32, 1.12], wspace=0.30,
        left=0.175 if not slide else 0.15, right=0.985,
        top=0.80 if not slide else 0.78, bottom=0.235 if not slide else 0.19,
    )
    ax = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])

    # --- Панель А: точечный график средних ----------------------------------
    y_of = {label: float(len(MODERN_ROWS) - 1 - i) for i, (label, _) in enumerate(MODERN_ROWS)}
    for ds, fam_label, color, marker in _FAMILIES:
        for label, col in MODERN_ROWS:
            mean = float(pilot.loc[pilot["dataset"] == ds, col].mean())
            y = y_of[label]
            if label == MODERN_ROWS[0][0]:  # отрезок рисуем один раз на строку
                others = [float(pilot.loc[pilot["dataset"] == d2, c].mean())
                          for d2, _, _, _ in _FAMILIES for lab2, c in MODERN_ROWS if lab2 == label]
                ax.plot([v / 1000.0 for v in sorted(others)], [y, y],
                        color="#9aa0a8", linewidth=0.9, zorder=1)
            ax.plot([mean / 1000.0], [y], marker=marker, color=color,
                    markersize=5.6 if slide else 4.8, markeredgecolor="white",
                    markeredgewidth=0.6, zorder=3)
    # Точные средние у концов: у левой точки — справа от маркера,
    # у правой — слева; значения Pdqsort на разных строках расходятся
    # менее чем на 5 тыс., поэтому подписи разнесены по вертикали (±0,20:
    # при ±0,16 рамки подписей соприкасались, зазор был ~2 pt).
    for ds, fam_label, color, marker in _FAMILIES:
        for label, col in MODERN_ROWS:
            mean = float(pilot.loc[pilot["dataset"] == ds, col].mean())
            y = y_of[label]
            is_left = ds == "random_uniform"
            dy = 0.0 if label != "Pdqsort" else (0.20 if is_left else -0.20)
            ax.annotate(
                fmt_num(mean, 1), (mean / 1000.0, y + dy),
                xytext=(8 if is_left else -8, 0),
                textcoords="offset points",
                ha="left" if is_left else "right", va="center",
                fontsize=6.2 if not slide else 6.8, color="#444444", zorder=4,
            )
    ax.set_xlim(52, 137)
    ax.set_ylim(-0.7, len(MODERN_ROWS) - 0.3 + 0.55)
    ax.set_yticks([])
    ax.set_xticks([60, 70, 80, 90, 100, 110, 120, 130])
    ax.set_xticklabels([fmt_num(v) for v in (60, 70, 80, 90, 100, 110, 120, 130)],
                       fontsize=7.4 if not slide else 8.0)
    ax.set_xlabel("Среднее число сравнений, тыс.",
                  fontsize=8.4 if not slide else 9.0)
    ax.set_title("А. Среднее число сравнений", fontsize=8.6 if not slide else 9.6,
                 loc="left")
    ax.grid(axis="x", which="major", color="#cccccc", linewidth=0.5)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    handles = [plt.Line2D([], [], marker=m, color="none", markerfacecolor=c,
                          markersize=5.5, markeredgecolor="white", label=lab)
               for _, lab, c, m in _FAMILIES]
    # Легенда семейств — в верхней части панели: у нижнего края она
    # перекрывала подписи средних у правого конца строки Pdqsort.
    ax.legend(handles=handles, fontsize=7.2 if not slide else 7.8, loc="upper right",
              frameon=False, handlelength=1.2, bbox_to_anchor=(1.0, 1.02))
    # Имена алгоритмов — в колонке слева от оси X (координаты figure).
    fig.canvas.draw()
    pos_a = ax.get_position()
    y_lo_a, y_hi_a = ax.get_ylim()
    for label in dict.fromkeys(l for l, _ in MODERN_ROWS):
        y_frac = pos_a.y0 + (y_of[label] - y_lo_a) / (y_hi_a - y_lo_a) * pos_a.height
        fig.text(0.012, y_frac, label, ha="left", va="center",
                 fontsize=7.8 if slide else 7.0, color=_ROW_COLORS[label],
                 fontweight="bold", transform=fig.transFigure)

    # --- Панель Б: ΔM и ΔC четырёхпутевого против двоичного ------------------
    delta = pairwise_delta(pilot)
    groups = [("ΔM — объём слияний", "delta_M", 3.0),
              ("ΔC — число сравнений", "delta_C", 1.0)]
    for ds, fam_label, color, marker in _FAMILIES:
        row = delta[delta["dataset"] == ds].iloc[0]
        for gi, (gname, key, y0) in enumerate(groups):
            value = float(row[key])
            # Точки двух семейств на одной строке разнесены по вертикали.
            y_pt = y0 + (0.17 if ds == "random_uniform" else -0.17)
            axb.plot([value], [y_pt], marker=marker, color=color,
                     markersize=5.6 if slide else 4.8, markeredgecolor="white",
                     markeredgewidth=0.6, zorder=3)
            # Подпись ВЫНЕСЕНА ВЫШЕ точки короткой выноской и стоит выше
            # маркеров (zorder=6): при малом положительном отклонении («+1,8»
            # у ΔC) текст не перебивается маркером и нулевой линией (ТЗ §4.1);
            # полупрозрачная белая подложка не даёт нулевой линии просвечивать.
            # Положительные значения прижаты к правому краю шкалы — подпись
            # уходит влево от точки, отрицательные — вправо (иная сторона
            # от нулевой линии), чтобы текст не выходил за холст.
            dx, ha = (-5, "right") if value > 0 else (5, "left")
            axb.annotate(fmt_pct(value, 1), (value, y_pt),
                         xytext=(dx, 11), textcoords="offset points",
                         ha=ha, va="bottom",
                         fontsize=6.8 if not slide else 7.4, color="#333333",
                         zorder=6,
                         arrowprops=dict(arrowstyle="-", color="#777777",
                                         linewidth=0.7, shrinkA=0, shrinkB=2),
                         bbox=dict(boxstyle="round,pad=0.18",
                                   facecolor="white", alpha=0.85,
                                   edgecolor="none"))
    axb.axvline(0.0, color="#333333", linewidth=1.2, zorder=2)
    axb.set_yticks([3.0, 1.0])
    axb.set_yticklabels([g[0] for g in groups], fontsize=7.6 if not slide else 8.2)
    axb.set_ylim(0.2, 3.8)
    axb.set_xlim(-50, 10)
    axb.set_xticks([-50, -40, -30, -20, -10, 0, 10])
    axb.set_xticklabels([f"−{abs(v)}" if v < 0 else (f"+{v}" if v > 0 else "0")
                         for v in (-50, -40, -30, -20, -10, 0, 10)],
                        fontsize=7.2 if not slide else 7.8)
    axb.set_xlabel("Изменение, %", fontsize=8.4 if not slide else 9.0)
    axb.set_title("Б. Эффект четырёхпутевого слияния",
                  fontsize=7.2 if not slide else 9.6, loc="left")
    axb.grid(axis="x", which="major", color="#cccccc", linewidth=0.5)
    for spine in ("top", "right", "left"):
        axb.spines[spine].set_visible(False)
    axb.tick_params(axis="y", length=0)

    fig.text(0.02, 0.935 if not slide else 0.92,
             "Сравнение алгоритмов при 8 000 ключей (30 массивов каждого типа)",
             fontsize=10.5 if not slide else 11.5, fontweight="bold")
    fig.text(0.02, 0.885 if not slide else 0.86,
             "«Powersort, до 4» — экспериментальный прототип (до четырёх серий за слияние)",
             fontsize=7.0 if not slide else 8.0, color="#555555")
    fig.text(0.02, 0.045,
             "Снижение объёма слияний не означает столь же большого снижения сравнений.",
             fontsize=6.4 if not slide else 7.0, color="#555555")
    return fig


def render_modern(pilot: pd.DataFrame, out_dir, *, slide: bool = False,
                  formats=("pdf", "svg", "png")) -> list[str]:
    """Отрисовать и сохранить рисунок; вернуть список путей к файлам."""
    fig = build_modern_figure(pilot, slide=slide)
    name = "modern_sorts_slide" if slide else "modern_sorts"
    stem = os.path.join(str(out_dir), name)
    paths = draw_and_save(fig, stem, formats=formats)
    plt.close(fig)
    return paths
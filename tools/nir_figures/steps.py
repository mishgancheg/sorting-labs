"""Рисунок size_thresholds — «Где именно возникает скачок и почему виден пик
при 40 000?» (ТЗ §3.2, три панели).

Панель А: q(n) = C(n)/(n·lg n) по точной формуле §7.1 на отрезке
28 000 ≤ n ≤ 65 536 (X линейный), поверх — 5 замеров Bitonic Sort из
jumps.csv; выноска «Ширина сети удвоилась» между 32 768 и 32 769; отметки
q = 7,353 при 40 000 и q = 4,424 при 64 000.
Панель Б: Bitonic Sort 1 000–1 050, Y — абсолютные сравнения (в тысячах),
линия по формуле, точки из steps.csv, подпись перехода 29 183 → 68 608
и множителя 2,351×.
Панель В: Merge sort 1 000–1 050 из jumps.csv (51 замер на возрастающем
массиве), подпись 5 120 → 6 144 и 1,200×.
Двойные оси Y и разрывы осей запрещены; у Б и В собственные оси Y.

Макеты: печать — A4-вариант (А на всю ширину сверху, Б и В рядом снизу)
и слайд 16:9 (А слева на 57 % ширины, Б и В друг под другом справа).
"""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from . import style
from .statistics_nir import bitonic_comparisons, bitonic_q
from .style import COLOR_CLASSIC, COLOR_PS2, draw_and_save, fmt_num

_A_NS = np.arange(28000, 65537)  # целые n, 28 000…65 536 включительно


def _panel_a(fig, rect, jumps: pd.DataFrame, *, slide: bool) -> None:
    """Панель А: нормированный пик Bitonic Sort, формула + 5 замеров."""
    ax = fig.add_axes(rect)
    q_curve = [bitonic_q(n) for n in _A_NS]
    ax.plot(_A_NS, q_curve, color=COLOR_PS2, linewidth=1.0, zorder=2)
    marks = jumps[jumps["algorithm"] == "bitonic_sort"].sort_values("n")
    ns = [int(v) for v in marks["n"]]
    qs = [float(v) for v in marks["q"]]
    # Маркеры — замеры; ступень подчёркнута отдельными отрезками до и после
    # порога 32 768/32 769 и соединением соседних значений (ТЗ §3.2).
    for n0, n1 in ((32000, 32768), (32769, 40000), (40000, 64000)):
        i0, i1 = ns.index(n0), ns.index(n1)
        ax.plot([ns[i0], ns[i1]], [qs[i0], qs[i1]], color=COLOR_CLASSIC,
                linewidth=0.8, zorder=3)
    ax.plot(ns, qs, marker="o", markersize=4.6, color=COLOR_CLASSIC,
            markeredgecolor="white", markeredgewidth=0.6, zorder=4,
            label="Замеры Bitonic Sort (jumps.csv)")
    ax.plot([], [], color=COLOR_PS2, linewidth=1.0, label="Расчёт по формуле q(n)")

    # Выноска «Ширина сети удвоилась» на 32 768/32 769.
    ax.annotate(
        "Ширина сети\nудвоилась", xy=(32768.5, 6.6), xytext=(28400, 8.1),
        fontsize=7.4 if not slide else 8.0, color="#333333",
        arrowprops=dict(arrowstyle="->", color="#666666", linewidth=0.8),
        ha="left", va="center",
    )
    # Отметки q при 40 000 и 64 000.
    ax.annotate("q = 7,353 при n = 40 000", xy=(40000, 7.353),
                xytext=(41800, 8.6), fontsize=7.2 if not slide else 7.8,
                color="#333333",
                arrowprops=dict(arrowstyle="->", color="#666666", linewidth=0.8))
    ax.annotate("q = 4,424 при n = 64 000", xy=(64000, 4.424),
                xytext=(52500, 3.1), fontsize=7.2 if not slide else 7.8,
                color="#333333",
                arrowprops=dict(arrowstyle="->", color="#666666", linewidth=0.8))
    # Подписи 32 768 и 32 769 у оси X (одно деление у порога).
    ax.set_xticks([28000, 32768, 32769, 40000, 49152, 57344, 65536])
    ax.set_xticklabels(
        [fmt_num(v) for v in (28000, 32768)] + ["32 769", fmt_num(40000),
         fmt_num(49152), fmt_num(57344), fmt_num(65536)],
        fontsize=6.8 if not slide else 7.4,
    )
    ax.tick_params(axis="x", pad=1.5)
    ax.set_xlim(28000, 65536)
    ax.set_ylim(0, 10)
    ax.set_ylabel("q = C / (n·lg n)", fontsize=8.4 if not slide else 9.0)
    ax.set_title("А. Почему при 40 000 виден пик: нормировка q сети",
                 fontsize=9.0 if not slide else 9.6, loc="left")
    ax.legend(fontsize=7.0 if not slide else 7.6, loc="upper right",
              frameon=False, handlelength=1.6)
    ax.grid(True, which="major", color="#cccccc", linewidth=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _panel_b(fig, rect, steps: pd.DataFrame, *, slide: bool) -> None:
    """Панель Б: Bitonic Sort около 1 024 — тысяча сравнений, формула + точки."""
    ax = fig.add_axes(rect)
    ns = np.arange(1000, 1051)
    ax.plot(ns, [bitonic_comparisons(n) / 1000 for n in ns],
            color=COLOR_PS2, linewidth=1.0, zorder=2, label="Линия по формуле")
    sub = steps[steps["dataset"] == "random_uniform"].sort_values("n")
    ax.plot([int(v) for v in sub["n"]], [int(v) / 1000 for v in sub["C"]],
            marker="o", markersize=4.4, color=COLOR_CLASSIC, linestyle="none",
            markeredgecolor="white", markeredgewidth=0.6, zorder=4,
            label="Замеры steps.csv")
    # Переход 29 183 → 68 608 и множитель 2,351×.
    ax.annotate("29 183 → 68 608\n(×2,351)", xy=(1024.5, 34), xytext=(1002, 52),
                fontsize=7.4 if not slide else 8.0, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#666666", linewidth=0.8))
    ax.axvline(1025, color="#999999", linewidth=0.7, linestyle=":", zorder=1)
    ax.set_xlim(1000, 1050)
    ax.set_ylim(20, 72)
    # Деления без 1020/1030: метки 1020 и 1025 слипались бы (ТЗ §3.2:
    # «не ставь две подписи соседних целых чисел друг над другом»).
    ax.set_xticks([1000, 1010, 1025, 1040, 1050])
    ax.set_xticklabels([fmt_num(v) for v in (1000, 1010, 1025, 1040, 1050)],
                       fontsize=6.8 if not slide else 7.4)
    if not slide:
        ax.set_xlabel("Размер входа n", fontsize=8.0)
    ax.set_ylabel("Сравнения, тыс.", fontsize=8.4 if not slide else 9.0)
    ax.set_title("Б. Bitonic Sort около 1 024", fontsize=9.0 if not slide else 9.6,
                 loc="left")
    ax.legend(fontsize=6.8 if not slide else 7.4, loc="upper left", frameon=False,
              handlelength=1.6)
    ax.grid(True, which="major", color="#cccccc", linewidth=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _panel_c(fig, rect, jumps: pd.DataFrame, *, slide: bool) -> None:
    """Панель В: Merge sort около 1 024 — все 51 замер на возрастающем входе."""
    ax = fig.add_axes(rect)
    sub = jumps[jumps["algorithm"] == "merge_sort"].sort_values("n")
    ns = [int(v) for v in sub["n"]]
    cs = [int(v) for v in sub["C"]]
    ax.plot(ns, [c / 1000 for c in cs], color=COLOR_PS2, linewidth=1.0,
            marker="o", markersize=2.6, markeredgecolor="none", zorder=2,
            label="Merge sort, возрастающий вход")
    ax.annotate("5 120 → 6 144\n(×1,200)", xy=(1024.5, 5.6), xytext=(1003, 4.6),
                fontsize=7.4 if not slide else 8.0, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#666666", linewidth=0.8))
    ax.axvline(1025, color="#999999", linewidth=0.7, linestyle=":", zorder=1)
    ax.set_xlim(1000, 1050)
    ax.set_ylim(4.4, 6.6)
    ax.set_xticks([1000, 1010, 1025, 1040, 1050])
    ax.set_xticklabels([fmt_num(v) for v in (1000, 1010, 1025, 1040, 1050)],
                       fontsize=6.8 if not slide else 7.4)
    ax.set_xlabel("Размер входа n", fontsize=8.0 if not slide else 8.6)
    ax.set_ylabel("Сравнения, тыс.", fontsize=8.4 if not slide else 9.0)
    ax.set_title("В. Merge sort около 1 024", fontsize=9.0 if not slide else 9.6,
                 loc="left")
    ax.legend(fontsize=6.8 if not slide else 7.4, loc="lower right", frameon=False,
              handlelength=1.6)
    ax.grid(True, which="major", color="#cccccc", linewidth=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def build_steps_figure(jumps: pd.DataFrame, steps: pd.DataFrame, *,
                       slide: bool = False,
                       show_title: bool = True) -> Figure:
    """Собрать фигуру size_thresholds (макет A4 или слайд 16:9).

    show_title=False убирает suptitle/подзаголовок — врезка для
    for_teacher.pdf (дубль заголовка листа — дефект приёмки п.5b);
    панели А/Б/В остаются подписаны своими буквами.
    """
    if slide:
        width_mm, height_mm = 254.0, 142.9
        fig = style.new_figure(width_mm, height_mm)
        # А слева на 57 % ширины; Б и В друг под другом справа.
        # Панели опущены ниже подзаголовка, чтобы заголовки не перекрывались.
        _panel_a(fig, [0.065, 0.155, 0.505, 0.615], jumps, slide=True)
        _panel_b(fig, [0.645, 0.50, 0.335, 0.27], steps, slide=True)
        _panel_c(fig, [0.645, 0.155, 0.335, 0.27], jumps, slide=True)
        fig.text(0.02, 0.945, "Сколько стоит один дополнительный элемент: "
                 "скачок битонической сети при переходе степени двойки",
                 fontsize=11.5, fontweight="bold")
        fig.text(0.02, 0.905, "При 40 000 сеть уже расширена: граница проходит между 32 768 и 32 769; "
                 "рост абсолютного C между этими размерами — 2,246×",
                 fontsize=7.8, color="#555555")
    else:
        width_mm, height_mm = 166.0, 130.0  # высота в пределах 170 мм (приложения)
        fig = style.new_figure(width_mm, height_mm)
        # A4-макет: А на всю ширину сверху; Б и В стоят рядом снизу.
        _panel_a(fig, [0.10, 0.545, 0.865, 0.315], jumps, slide=False)
        _panel_b(fig, [0.10, 0.135, 0.40, 0.30], steps, slide=False)
        _panel_c(fig, [0.565, 0.135, 0.40, 0.30], jumps, slide=False)
        # suptitle/подзаголовок не рисуются, когда show_title=False
        # (врезка for_teacher: заголовок листа на странице — единственный).
        if show_title:
            fig.text(0.035, 0.955, "Сколько стоит один дополнительный элемент",
                     fontsize=10.5, fontweight="bold")
            fig.text(0.035, 0.92, "Скачок битонической сети при переходе степени двойки; "
                     "граница — между 32 768 и 32 769",
                     fontsize=7.0, color="#555555")
    return fig


def render_steps(jumps: pd.DataFrame, steps: pd.DataFrame, out_dir, *,
                 slide: bool = False, formats=("pdf", "svg", "png")) -> list[str]:
    """Отрисовать и сохранить рисунок; вернуть список путей к файлам."""
    fig = build_steps_figure(jumps, steps, slide=slide)
    name = "size_thresholds_slide" if slide else "size_thresholds"
    stem = os.path.join(str(out_dir), name)
    paths = draw_and_save(fig, stem, formats=formats)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return paths
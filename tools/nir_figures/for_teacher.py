"""for_teacher.pdf — ровно две страницы A4 (ТЗ §2.1, §3).

На каждой странице: вопрос (из ТЗ §3), сам график, пояснение контроля
и один измеренный вывод. Страница 1 — adverse_inputs, страница 2 —
size_thresholds. Верстка — через matplotlib: figure размера A4 с
вложенными осями-областями, график встраивается как готовая фигура.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.image import imread  # noqa: F401  (не используется; оставлено для ясности)

from . import style
from .style import MM

A4_W_MM, A4_H_MM = 210.0, 297.0


def _page(title_lines, figure_lines, plot_rect, control_text, conclusion_text,
          plot_png: str | None = None) -> "plt.Figure":
    """Страница A4: вопрос, график (PNG-врезка), пояснение контроля, вывод."""
    import numpy as np

    fig = style.new_figure(A4_W_MM, A4_H_MM)
    fig.text(0.07, 0.955, "НИР по сортировкам — лист для преподавателя",
             fontsize=10, color="#777777")
    y = 0.925
    for i, line in enumerate(title_lines):
        fig.text(0.07, y, line, fontsize=13 if i == 0 else 10.5,
                 fontweight="bold" if i == 0 else "normal",
                 color="#111111" if i == 0 else "#555555")
        y -= 0.032 if i == 0 else 0.024
    # Вопрос
    fig.text(0.07, y - 0.008, "Вопрос:", fontsize=11, fontweight="bold", color="#2455A4")
    y -= 0.036
    for line in figure_lines:
        fig.text(0.07, y, line, fontsize=10, color="#222222")
        y -= 0.024
    # График
    if plot_png is not None:
        ax_img = fig.add_axes(plot_rect)
        ax_img.axis("off")
        img = plt.imread(plot_png)
        ax_img.imshow(img)
    # Пояснение контроля
    yb = plot_rect[1] - 0.035
    fig.text(0.07, yb, "Пояснение контроля:", fontsize=10.5, fontweight="bold",
             color="#00786B")
    yy = yb - 0.026
    for line in control_text:
        fig.text(0.07, yy, line, fontsize=9.2, color="#333333")
        yy -= 0.021
    # Измеренный вывод
    fig.text(0.07, yy - 0.012, "Измеренный вывод:", fontsize=10.5,
             fontweight="bold", color="#B45113")
    yy2 = yy - 0.036
    for line in conclusion_text:
        fig.text(0.07, yy2, line, fontsize=9.2, color="#333333")
        yy2 -= 0.021
    return fig


def build_teacher_pdf(out_dir, adverse_png: str, steps_png: str,
                      adverse_figure=None, steps_figure=None) -> str:
    """Собрать for_teacher.pdf из двух отрендеренных PNG рисунков.

    Обе страницы встраивают врезки БЕЗ внутреннего suptitle: заголовки
    листов («Лист 1. Как порядок ключей меняет число сравнений», «Лист 2.
    Сколько стоит один дополнительный элемент») уже формулируют вопрос,
    и дубль suptitle встроенного графика — дефект приёмки (п.5b).
    Врезки перерисовываются из переданных фигур с параметром
    show_title=False (панели А/Б/В и подписи осей остаются на месте);
    уникальная информация suptitle («(n = 8 000)», «граница — между
    32 768 и 32 769») уже присутствует в тексте листов дословно,
    поэтому в figure_lines ничего не добавляется. Если фигура
    не передана, врезается соответствующий PNG как есть.
    """
    import fitz

    pages_dir = os.path.join(str(out_dir), "_teacher_tmp")
    os.makedirs(pages_dir, exist_ok=True)
    paths = []

    # Врезки обеих страниц: те же фигуры, но с убранным suptitle/подзаголовком.
    def _inset(fig, name: str, fallback: str) -> str:
        if fig is None:
            return fallback
        path = os.path.join(pages_dir, name)
        fig.savefig(path, dpi=350, facecolor="white")
        return path

    adverse_inset_png = _inset(adverse_figure, "adverse_inputs_inset.png",
                               adverse_png)
    steps_inset_png = _inset(steps_figure, "size_thresholds_inset.png",
                             steps_png)

    # --- Страница 1: adverse_inputs -----------------------------------------
    fig1 = _page(
        title_lines=["Лист 1. Как порядок ключей меняет число сравнений"],
        figure_lines=[
            "Кому и насколько мешает определённый порядок ключей?",
            "Число сравнений специального входа относительно контроля того же",
            "алгоритма при n = 8 000; линия 1 — без изменения, лог-шкала (осн. 2).",
        ],
        plot_rect=[0.05, 0.415, 0.90, 0.40],
        control_text=[
            "• «Перестановка Массера» и «Органная труба»: контроль — среднее по 30",
            "  перемешиваний тех же ключей (сначала усреднены знаменатели, затем одно деление).",
            "• «Чередование ключей серий»: контроль — одна пара массивов с раздельными",
            "  диапазонами (seed = fixed); серии по 64 ключей, длины серий фиксированы.",
        ],
        conclusion_text=[
            "• Introsort на перестановке Массера: R_C = 3,018× (+201,8 %) — лимит 24",
            "  разбиения исчерпан, остаток уходит в кучу (379 219 сравнений).",
            "• Pdqsort на той же перестановке: R_C = 0,979× (−2,1 %) — совокупность",
            "  приёмов (медиана трёх медиан, перебалансировка) гасит вход.",
        ],
        plot_png=adverse_inset_png,
    )
    p1 = os.path.join(pages_dir, "page1.pdf")
    fig1.canvas.draw()
    fig1.savefig(p1, facecolor="white")
    plt.close(fig1)
    paths.append(p1)

    # --- Страница 2: size_thresholds ----------------------------------------
    fig2 = _page(
        title_lines=["Лист 2. Сколько стоит один дополнительный элемент"],
        figure_lines=[
            "Где именно возникает скачок и почему виден пик при 40 000?",
            "Битоническая сеть: C(n) = n − 1 + (m/2)·K(K+1)/2, m = 2^K, K = ⌈lg n⌉;",
            "панель А — нормировка q = C/(n·lg n), панели Б и В — абсолютные сравнения.",
        ],
        plot_rect=[0.05, 0.415, 0.90, 0.40],
        control_text=[
            "• Линия в панели А построена по точной формуле; маркеры — 5 реальных замеров",
            "  Bitonic Sort из jumps.csv (seed = 42, random_uniform).",
            "• Панель Б: точки — замеры steps.csv; для каждого размера C совпадает на",
            "  всех шести семействах (проверено программно).",
            "• Панель В: все 51 замер Merge sort на возрастающем массиве (jumps.csv).",
        ],
        conclusion_text=[
            "• Граница удвоения ширины сети — между 32 768 и 32 769: рост абсолютного C",
            "  равен 2,246×; пик q = 9,133 виден только при 32 769.",
            "• При 40 000 q = 7,353 — первая показанная точка после расширения сети;",
            "  к 64 000 q падает до 4,424, хотя абсолютное C продолжает расти.",
        ],
        plot_png=steps_inset_png,
    )
    p2 = os.path.join(pages_dir, "page2.pdf")
    fig2.canvas.draw()
    fig2.savefig(p2, facecolor="white")
    plt.close(fig2)
    paths.append(p2)

    out_path = os.path.join(str(out_dir), "for_teacher.pdf")
    doc = fitz.open()
    for p in paths:
        doc.insert_pdf(fitz.open(p))
    doc.save(out_path)
    doc.close()
    for p in paths:
        os.remove(p)
    if steps_inset_png != steps_png and os.path.exists(steps_inset_png):
        os.remove(steps_inset_png)
    if (adverse_inset_png != adverse_png
            and os.path.exists(adverse_inset_png)):
        os.remove(adverse_inset_png)
    os.rmdir(pages_dir)
    return out_path
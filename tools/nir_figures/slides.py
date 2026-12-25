"""Слайды для защиты: 3 горизонтальные версии 16:9 первых трёх рисунков.

ТЗ §2.2: ширина от 1 920 пикселей (при dpi 350 и ширине 254 мм получается
254/25.4·350 ≈ 3 500 px — с запасом), подписи перекомпонованы под экран
(slide=True в модулях рисунков).
"""

from __future__ import annotations

import os

from . import adverse, modern, steps
from .style import draw_and_save

SLIDE_DPI = 350  # 254 мм × 350 dpi / 25.4 ≈ 3 500 px ≥ 1 920 px


def render_slides(summary, pilot, jumps, steps_table, out_dir) -> list[str]:
    """Отрисовать три слайда 16:9 в каталог out_dir; вернуть пути PNG."""
    paths = []
    paths += adverse.render_adverse(summary, out_dir, slide=True, formats=("png",))
    paths += modern.render_modern(pilot, out_dir, slide=True, formats=("png",))
    paths += steps.render_steps(jumps, steps_table, out_dir, slide=True,
                                formats=("png",))
    return paths
"""Общий conftest корня репозитория.

Добавляет каталоги ``src`` (пакет sorting_lab) и ``tools`` (пакет
nir_figures) в sys.path, чтобы ``python -m pytest -q`` из корня собирал
и запускал и старые тесты (tests/), и новые тесты рисунков НИР
(tools/nir_figures/tests/) без ручного PYTHONPATH.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
for _sub in ("src", "tools"):
    _p = str(_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
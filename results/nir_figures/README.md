# tools/nir_figures — генератор рисунков НИР

Собирает пять научных рисунков (PDF + SVG + PNG ≥ 350 dpi), `for_teacher.pdf`
(две страницы A4), `all_series.pdf`, слайды 16:9 и таблицы-спутники.
**Повторная сборка идёт только из CSV — сортировки не выполняются.**

## Команды воспроизведения

```bash
# 1) Эталонный прогон измерений (новый пустой каталог; ~заново получает CSV)
python reference_nir.py --project . --out runs/reproduction_01
python accept_nir.py runs/reproduction_01        # приёмка чисел — должна пройти

# 2) Полный прогон (introsort.csv, repeated.csv, properties.csv) — фоном,
#    рисункам не нужен:
python reference_nir.py --project . --out runs/full_01 --full

# 3) Сборка рисунков (эта команда):
PYTHONPATH=src python -m tools.nir_figures.build \
    --scaling results/scaling.csv \
    --experiment runs/reproduction_01 \
    --out results/nir_figures --slides

# 4) Тесты:
PYTHONPATH=src:tools python -m pytest -q
```

Замечание: `introsort.csv` создаётся только режимом `--full`; в базовом
прогоне его нет, и рисунки его не используют.

## Версии

| Компонент | Версия |
|---|---|
| Python | 3.12.0 |
| matplotlib | 3.10.9 |
| numpy | 1.26.4 |
| pandas | 2.2.3 |
| платформа | macOS-26.2-arm64-arm-64bit |

Эталонный прогон (environment.json): Python 3.12.0,
macOS-26.2-arm64-arm-64bit.

## Файлы вывода

- `captions.md` — 6 КБ
- `data/adverse.csv` — 13 КБ
- `data/adverse_summary.csv` — 1 КБ
- `data/control.csv` — 2 КБ
- `data/control_summary.csv` — 0 КБ
- `data/jumps.csv` — 3 КБ
- `data/modern_summary.csv` — 0 КБ
- `data/overlap_report.csv` — 2 КБ
- `data/pilot.csv` — 6 КБ
- `data/scaling.csv` — 58 КБ
- `data/steps.csv` — 1 КБ
- `data/thresholds.csv` — 3 КБ
- `print/adverse_inputs.pdf` — 33 КБ
- `print/adverse_inputs.png` — 249 КБ
- `print/adverse_inputs.svg` — 25 КБ
- `print/all_series.pdf` — 443 КБ
- `print/for_teacher.pdf` — 756 КБ
- `print/modern_sorts.pdf` — 29 КБ
- `print/modern_sorts.png` — 188 КБ
- `print/modern_sorts.svg` — 28 КБ
- `print/scaling_loglog.pdf` — 36 КБ
- `print/scaling_loglog.png` — 560 КБ
- `print/scaling_loglog.svg` — 113 КБ
- `print/scaling_ratio.pdf` — 36 КБ
- `print/scaling_ratio.png` — 340 КБ
- `print/scaling_ratio.svg` — 87 КБ
- `print/size_thresholds.pdf` — 28 КБ
- `print/size_thresholds.png` — 276 КБ
- `print/size_thresholds.svg` — 47 КБ
- `slides/adverse_inputs_slide.png` — 311 КБ
- `slides/modern_sorts_slide.png` — 232 КБ
- `slides/size_thresholds_slide.png` — 381 КБ

## Данные и происхождение чисел

- `results/scaling.csv` — 540 строк: 10 реализаций × 6 семейств × 9 размеров
  (сетка 500·2^j, j = 0…7, плюс 40 000), seed 42. На сводках 40 000 не
  рисуется (явно сообщается в подписи); проверок сетки (480/60, q-колонка)
  команда `build` выполняет в `data.read_scaling`.
- `runs/reproduction_01/` — adverse (305 строк, 320 запусков), pilot (60),
  control (30), thresholds (60), jumps (56), steps (24). Пересчётом не
  являются: все числа взяты из CSV; формулы §7.1/§7.3 используются только
  для кривой-ориентира панели А/Б и для проверок в тестах.
- Таблицы `data/`: `adverse_summary.csv` (15 отношений, формула §6.5),
  `modern_summary.csv` (средние §8.5), `control_summary.csv` (§9.1),
  `overlap_report.csv` (совпадающие/близкие ряды по векторам из 8 значений C).

## Статус тестов

`PYTHONPATH=src:tools python -m pytest -q` — все тесты репозитория и новые
тесты `tools/nir_figures/tests/test_nir_figures.py` (см. README отчёта
сборки; проверка сетки 540 — только в новой команде, старый
`bench.comparison.plot_scaling` сохранён без изменений).

## Расхождения и ограничения

- «Powersort, до 4 серий» (`ps4`, `C4`) — экспериментальный прототип,
  в реестр не входит; в `scaling.csv` его рядов нет (и не будет).
- Размер 40 000 на сводках scale-графиков намеренно не показан.
- `for_teacher.pdf` содержит растровые врезки рисунков (PNG 350 dpi) —
  при печати A4 достаточно; векторные версии — в `print/`.
- Числовые эталоны ТЗ используются только в проверках (тесты, accept_nir);
  рисунки строятся из данных, без подгонки.

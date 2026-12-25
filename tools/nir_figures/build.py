"""CLI-команда сборки рисунков НИР (ТЗ §11.1): python -m tools.nir_figures.build.

Повторная сборка выполняется только из сохранённых CSV — новые сортировки
не запускаются. Команда:

    PYTHONPATH=src python -m tools.nir_figures.build \
        --scaling results/scaling.csv \
        --experiment runs/reproduction_01 \
        --out results/nir_figures [--slides]

Структура вывода (ТЗ §11.2):
    results/nir_figures/print/  — 5 рисунков × 3 формата + for_teacher.pdf
                                  + all_series.pdf
    results/nir_figures/slides/ — три PNG 16:9 (только с --slides)
    results/nir_figures/data/   — копии CSV + adverse_summary.csv,
                                  modern_summary.csv, control_summary.csv,
                                  overlap_report.csv
    captions.md, README.md      — в корне --out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import data as dmod
from . import slides as slides_mod
from . import statistics_nir as stats
from .adverse import render_adverse
from .for_teacher import build_teacher_pdf
from .modern import render_modern
from .scaling import render_all_series, render_scaling
from .steps import render_steps

#: CSV эксперимента, копируемые в data/ без изменений.
EXPERIMENT_CSVS = [
    "adverse.csv", "pilot.csv", "control.csv", "thresholds.csv",
    "jumps.csv", "steps.csv",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Сборка рисунков НИР по сохранённым CSV (без новых сортировок)")
    parser.add_argument("--scaling", required=True, type=Path,
                        help="Путь к results/scaling.csv (540 строк)")
    parser.add_argument("--experiment", required=True, type=Path,
                        help="Каталог эксперимента (runs/reproduction_01)")
    parser.add_argument("--out", required=True, type=Path,
                        help="Каталог вывода (results/nir_figures)")
    parser.add_argument("--slides", action="store_true",
                        help="Дополнительно собрать три слайда 16:9")
    args = parser.parse_args(argv)

    exp: Path = args.experiment
    out_print = args.out / "print"
    out_data = args.out / "data"
    out_print.mkdir(parents=True, exist_ok=True)
    out_data.mkdir(parents=True, exist_ok=True)

    # --- 1. Чтение и проверки данных (сетка 540 — только здесь, ТЗ §11.1) ---
    regular = dmod.read_scaling(args.scaling)
    extra = dmod.read_extra(args.scaling)
    adverse_frame = dmod.read_adverse(exp / "adverse.csv")
    pilot = dmod.read_pilot(exp / "pilot.csv")
    control = dmod.read_control(exp / "control.csv")
    thresholds = dmod.read_thresholds(exp / "thresholds.csv")
    jumps = dmod.read_jumps(exp / "jumps.csv")
    steps_table = dmod.read_steps(exp / "steps.csv")

    # --- 2. Агрегаты и таблицы-спутники в data/ -----------------------------
    adverse_summary = stats.adverse_summary(adverse_frame)
    adverse_summary.to_csv(out_data / "adverse_summary.csv", index=False,
                           encoding="utf-8")
    modern_summary = stats.modern_summary(pilot)
    modern_summary.to_csv(out_data / "modern_summary.csv", index=False,
                          encoding="utf-8")
    control_summary = stats.control_summary(pilot, control)
    control_summary.to_csv(out_data / "control_summary.csv", index=False,
                           encoding="utf-8")
    overlap = stats.overlap_report(regular)
    overlap.to_csv(out_data / "overlap_report.csv", index=False, encoding="utf-8")
    for name in EXPERIMENT_CSVS:
        shutil.copyfile(exp / name, out_data / name)
    shutil.copyfile(args.scaling, out_data / "scaling.csv")

    # --- 3. Печать: пять рисунков × три формата ------------------------------
    print_dir = out_print
    render_adverse(adverse_summary, print_dir)
    render_steps(jumps, steps_table, print_dir)
    render_modern(pilot, print_dir)
    render_scaling(regular, print_dir, ratio=False)
    render_scaling(regular, print_dir, ratio=True)

    # --- 4. for_teacher.pdf и all_series.pdf ---------------------------------
    # Для врезок обеих страниц строим adverse_inputs и size_thresholds ещё
    # раз и передаём фигуры с show_title=False: suptitle врезки дублирует
    # заголовок листа — дефект приёмки (п.5b) устранён перерисовкой, а не
    # кропом пикселей. Панели А/Б/В и все подписи осей остаются на месте.
    from .adverse import build_adverse_figure
    from .steps import build_steps_figure
    adverse_fig = build_adverse_figure(adverse_summary, show_title=False)
    steps_fig = build_steps_figure(jumps, steps_table, slide=False,
                                   show_title=False)
    build_teacher_pdf(print_dir,
                      str(print_dir / "adverse_inputs.png"),
                      str(print_dir / "size_thresholds.png"),
                      adverse_figure=adverse_fig, steps_figure=steps_fig)
    plt.close(adverse_fig)
    plt.close(steps_fig)
    render_all_series(regular, print_dir)

    # --- 5. Слайды (по флагу) -------------------------------------------------
    slide_paths = []
    if args.slides:
        slides_dir = args.out / "slides"
        slides_dir.mkdir(parents=True, exist_ok=True)
        slide_paths = slides_mod.render_slides(
            adverse_summary, pilot, jumps, steps_table, slides_dir)

    # --- 6. README и captions --------------------------------------------------
    _write_readme(args, regular, extra, adverse_summary, modern_summary,
                  control_summary, overlap, slide_paths)
    _write_captions(args.out)
    print("Готово:", args.out)
    return 0


def _write_captions(out: Path) -> None:
    """captions.md — подписи из ТЗ (§3.1, §3.2, §4.1) и проверяемые выводы."""
    text = """# Подписи к рисункам НИР

Подписи даны для замены старых в НИР (ТЗ §3.1, §3.2, §4.1 «Предлагаемая
подпись»), пояснения контрольных выборок и по одному проверяемому выводу
на рисунок. Служебные имена CSV (`median3_killer`, `ps4`) на рисунках
заменены человеческими («Вход Массера», «Powersort, до 4 серий»).

## adverse_inputs — «Как порядок ключей меняет число сравнений»

**Подпись (ТЗ §3.1).** Число сравнений относительно контроля при 8 000
ключей. Для входа Массера и «органной трубы» контроль усреднён по 30
перемешиваний тех же ключей. В третьем опыте сопоставлены две перестановки
с одинаковыми длинами серий.

**Контроль.** Первые две группы: 30 независимых перемешиваний одного и того
же специального массива (seed 0…29), знаменатель — среднее 30 счётчиков,
затем ОДНО деление C_case/среднее. Третья группа: фиксированная пара
массивов (seed = fixed) — обе перестановки 0…7 999 из 125 серий по 64.

**Проверяемый вывод.** Introsort на перестановке Массера: R_C = 379 219 /
(3 769 429/30) = 3,018× (+201,8 %); Pdqsort на том же входе: 0,979× (−2,1 %).

## size_thresholds — «Сколько стоит один дополнительный элемент»

**Подпись (ТЗ §3.2).** Влияние размера массива на стоимость битонической
сети и сортировки слиянием. В панели А показано число сравнений, делённое
на n·lg n, в Б и В — абсолютное число сравнений. Для сети линия построена
по формуле, отмеченные точки проверены на стенде.

**Контроль.** Линия А — точная формула C(n) = n − 1 + (m/2)·K(K+1)/2;
маркеры — 5 замеров jumps.csv. Панель Б — точки steps.csv (C совпадает на
всех шести семействах для каждого размера). Панель В — все 51 замер
Merge sort на возрастающем массиве (jumps.csv).

**Проверяемый вывод.** Переход сети — между 32 768 и 32 769 (абсолютный
рост C в 2,246×, q: 4,067 → 9,133); пик при 40 000 (q = 7,353) — первая
показанная точка после удвоения ширины сети; у Merge sort 5 120 → 6 144
(×1,200) за счёт дополнительного слияния при n = 1 025.

## modern_sorts — «Как меняется результат при переходе от случайных ключей к сериям»

**Подпись (ТЗ §4.1).** Сравнение алгоритмов при 8 000 ключей на 30 массивах
каждого типа. Справа показано изменение объёма слияний и числа сравнений у
четырёхпутевого прототипа относительно двоичного Powersort.

**Контроль.** 30 массивов каждого семейства (seed 0…29), всем методам —
копии одного и того же массива; C2 прототипа совпадает со штатным
powersort в каждой строке. ΔZ = 100·(среднее Z₄/среднее Z₂ − 1) —
усредняются значения, не проценты. «Powersort, до 4» — экспериментальный
прототип (до четырёх серий за одно слияние).

**Проверяемый вывод.** ΔM = −43,1 % и ΔC = +1,8 % на геометрических сериях
(суммы 1 060 779/1 863 261 и 2 027 093/1 991 966); на случайных ключах
−37,2 % и +2,8 %. Снижение объёма слияний не равно ускорению.

## scaling_loglog / scaling_ratio — сводные графики (ТЗ §4.2)

**Подпись.** Рост числа сравнений при удвоении размера (лог-лог); нормировка
q = C/(n·lg n) с ориентиром q = 1. Основной состав: Powersort, TimSort,
Pdqsort и контроль (merge_sort; introsort — для «органной трубы» и входа
Массера). Размер 40 000 на сводках не показан (нарушает m/n = 1,024);
он сохранён в исходной таблице и показан на рисунке size_thresholds.
Полный набор десяти реализаций — all_series.pdf.

**Проверяемый вывод.** На «По возрастанию» adaptive_heapsort = powersort =
splitsort = timsort (векторы C совпадают во всех 8 точках); на «органной
трубе» adaptive_heapsort = powersort.

## all_series.pdf

**Подпись.** Шесть семейств × десять реализаций × обе метрики; на страницу
«семейство × метрика» — широкие полосы с одинаковыми осями (не более трёх
кривых в полосе), участники подписаны у полос; в конце страницы — точные
значения при 64 000. Отдельные страницы-дополнения содержат все десять
реализаций в одном файле (метрика C и метрика q).
"""
    (out / "captions.md").write_text(text, encoding="utf-8")


def _write_readme(args, regular, extra, adverse_summary, modern_summary,
                  control_summary, overlap, slide_paths) -> None:
    """README.md — команды воспроизведения, версии, файлы, тесты, ограничения."""
    import matplotlib
    import numpy
    import pandas as pd

    versions = {
        "Python": platform.python_version(),
        "matplotlib": matplotlib.__version__,
        "numpy": numpy.__version__,
        "pandas": pd.__version__,
        "платформа": platform.platform(),
    }
    env = {}
    env_path = Path(args.experiment) / "environment.json"
    if env_path.exists():
        env = json.loads(env_path.read_text(encoding="utf-8"))

    files_lines = []
    for p in sorted(args.out.rglob("*")):
        if p.is_file() and p.name not in ("README.md",):
            files_lines.append(f"- `{p.relative_to(args.out).as_posix()}`"
                               f" — {p.stat().st_size / 1024:.0f} КБ")

    readme = f"""# tools/nir_figures — генератор рисунков НИР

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
PYTHONPATH=src python -m tools.nir_figures.build \\
    --scaling results/scaling.csv \\
    --experiment runs/reproduction_01 \\
    --out results/nir_figures --slides

# 4) Тесты:
PYTHONPATH=src:tools python -m pytest -q
```

Замечание: `introsort.csv` создаётся только режимом `--full`; в базовом
прогоне его нет, и рисунки его не используют.

## Версии

| Компонент | Версия |
|---|---|
{chr(10).join(f"| {k} | {v} |" for k, v in versions.items())}

Эталонный прогон (environment.json): Python {env.get('python', '—')},
{env.get('platform', '—')}.

## Файлы вывода

{chr(10).join(files_lines)}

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
"""
    (args.out / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
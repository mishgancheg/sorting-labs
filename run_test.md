cd /Users/immelman4ik/new_sorts/sorting-labs


---


полное сравнение 

# Все 10 алгоритмов × все 14 наборов, n = 20 000, 2 повтора (~2 минуты)
PYTHONPATH=src python3 -m sorting_lab.bench.comparison

# Свой размер и повторы
PYTHONPATH=src python3 -m sorting_lab.bench.comparison --sizes 5000,20000 --repeats 5

# Только выбранные алгоритмы и генераторы
PYTHONPATH=src python3 -m sorting_lab.bench.comparison \
  --algorithms timsort,pdqsort,introsort \
  --generators random_uniform,median3_killer,few_unique \
  --sizes 10000,40000 --repeats 3

---


PYTHONPATH=src python3 -m sorting_lab.bench.comparison --scaling

# Со своими размерами
PYTHONPATH=src python3 -m sorting_lab.bench.comparison --scaling --sizes 1000,8000,64000 --repeats 2

---

PYTHONPATH=src python3 -m sorting_lab.bench.experiment --output-dir claudedocs/sorting-results

эксперимент Миши

5 алгоритмов × 57 кейсов (базовые, разворот инверсий по disorder, разворот серий по teeth, «локальные vs распределённые инверсии» с одинаковым числом инверсий 1024). Результат: runs.csv + 3 SVG-графика (зависимость сравнений от размера, от числа инверсий, от числа серий).



---

GPU-эталон (torch.sort CPU vs MPS)


PYTHONPATH=src python3 -m sorting_lab.bench.gpu_bench
# Свои размеры:
PYTHONPATH=src python3 -m sorting_lab.bench.gpu_bench --sizes 10000,100000,1000000 --repeats 5

---

КОНКРЕТНО ТЕСТЫ (ВСЕ)

PYTHONPATH=src python3 -m pytest -q          # весь набор (310 тестов, ~10 сек)
PYTHONPATH=src python3 -m pytest tests/test_bench_comparison.py -q   # только стенд


---
КОНКРЕТНО ВИЗУАЛИЗАЦИЯ

PYTHONPATH=src python3 visualizations/animate_heapsort.py     # GIF heapsort (56 кадров)
PYTHONPATH=src python3 visualizations/animate_smoothsort.py   # GIF smoothsort (34 кадра)

---

Доступные имена для фильтров
Алгоритмы (10): adaptive_heapsort, bitonic_sort, heapsort, introsort, merge_sort, pdqsort, powersort, smoothsort, splitsort, timsort
Генераторы (14): block_shuffled, few_unique, k_displaced, median3_killer, nearly_sorted, organpipe, random_uniform, rotated_sorted, runs_geometric, sawtooth, sorted_ascending, sorted_descending, twofaced, zigzag
Генераторы с параметрами (nearly_sorted(disorder), few_unique(values), rotated_sorted(r), sawtooth(teeth), block_shuffled(blocks), k_displaced(k), twofaced(mask_share), runs_geometric(mean_run)) в CLI берутся с параметрами по умолчанию; программно — можно передать любые значения (см. run_comparison(dataset_factories=[("name", lambda n, s: ...)])).
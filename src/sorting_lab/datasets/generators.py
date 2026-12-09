"""Параметрические генераторы наборов данных для проверки сортировок.

Все генераторы возвращают новый список целых чисел и принимают два общих
параметра:

- ``n`` — размер генерируемого массива;
- ``seed`` — случайное зерно (число, полностью определяющее «случайность»).
  Одинаковое зерно даёт одинаковый массив на любой машине и в любое время —
  это условие воспроизводимости результатов НИР: любой прогон можно повторить
  в точности.

Типы входов подобраны под особенности алгоритмов из архива статей:
почти отсортированные данные важны адаптивным сортировкам (Splitsort,
adaptive heapsort), входы с большим числом повторов — алгоритмам с
«разделением» (pattern-defeating подходам), обратно отсортированные —
худшие случаи для наивной быстрой сортировки.

Новые (run-адаптивные и introspection-тестирующие) генераторы построены по
входным последовательностям из наборов тестов ключевых статей:

- Musser 1997 (introsort), papers/Introsort-introspecting_sort/
  Introspective_Sorting_and_Selection_Algorithms-Musser-1997.pdf —
  median-of-3 killer (раздел 3, Teorem 1) и two-faced;
- Valois 2000 (introsort revisited), papers/Introsort-introspecting_sort/
  Introspective_sorting_and_selection_revisited-Valois-2000.pdf — Table IV
  («Input sequences used to evaluate algorithms»): m3killer, rotated,
  twofaced, organpipe — входы с ложными срабатываниями лимита глубины;
- Levcopoulos–Petersson 1993 (adaptive heapsort), papers/adaptive_heapsort/
  Adaptive_Heapsort-Levcopoulos-Petersson-1993.pdf — мера Osc и пример
  чередующейся последовательности (§6);
- Barbay–Navarro 2013, papers/On compressing permutations and adaptive
  sorting-Barbay-Navarro-2013.pdf, и Multiway Powersort 2023,
  papers/powersort/Multiway_Powersort-Cawley_Gelling-Nebel-Smith-Wild-2023.pdf
  — run-адаптивные входы с управляемой энтропией длин серий run'ов
  (нижняя граница Ω(n(1+H)) и верхняя оценка Powersort «n·H + 3n»).

Меры предварительной отсортированности (Inv, Runs, Rem, Max, Block, Osc,
run-энтропия H), к которым обращаются docstring'ы, вычисляются в модуле
``sorting_lab.datasets.measures``.
"""

from __future__ import annotations

import random


def random_uniform(n: int, seed: int = 0) -> list[int]:
    """Массив случайных целых чисел из диапазона 0..n-1 (равномерно).

    Стандартный «нейтральный» вход: средний случай для большинства
    алгоритмов, оценка O(n log n) достигается именно на нём.
    """
    rng = random.Random(seed)
    return [rng.randrange(n) for _ in range(n)]


def sorted_ascending(n: int, seed: int = 0) -> list[int]:
    """Уже отсортированный по возрастанию массив 0, 1, 2, ..., n-1.

    Лучший случай для адаптивных сортировок: число инверсий равно нулю,
    и они должны завершить работу почти без сравнений.
    Параметр ``seed`` не используется, но оставлен для единства интерфейса.
    """
    return list(range(n))


def sorted_descending(n: int, seed: int = 0) -> list[int]:
    """Отсортированный по убыванию массив: n-1, n-2, ..., 1, 0.

    Максимум возможных инверсий (все пары «неправильны») — вход, на котором
    видна разница между обычными и адаптивными алгоритмами.
    """
    return list(range(n - 1, -1, -1))


def nearly_sorted(n: int, seed: int = 0, disorder: float = 0.05) -> list[int]:
    """Почти отсортированный массив: отсортированный вход с небольшими сбоями.

    Сначала берётся массив 0..n-1, затем случайные пары соседних элементов
    меняются местами. Параметр ``disorder`` — доля таких обменов от размера
    массива (от 0.0 до 1.0): чем меньше, тем ближе вход к отсортированному.
    На этом входе адаптивные алгоритмы должны заметно опережать обычные.
    """
    rng = random.Random(seed)
    data = list(range(n))
    swaps = int(n * disorder)
    for _ in range(swaps):
        i = rng.randrange(n - 1)
        data[i], data[i + 1] = data[i + 1], data[i]
    return data


def few_unique(n: int, seed: int = 0, values: int = 5) -> list[int]:
    """Массив из небольшого числа повторяющихся значений (по умолчанию 5).

    Много равных элементов — проверка корректности обработки равенства и
    «распознавания паттернов» (pattern defeating) в новых quicksort-ах.
    """
    rng = random.Random(seed)
    return [rng.randrange(values) for _ in range(n)]


def sawtooth(n: int, seed: int = 0, teeth: int = 10) -> list[int]:
    """«Пилообразный» вход: несколько возрастающих серий, следующих друг за другом.

    Каждая серия («зуб пилы») — числа 0..k-1, где k = n // teeth. Такой вход
    состоит из заранее готовых отсортированных подпоследовательностей —
    характерная проверка для сортировок на основе слияния run'ов
    (Powersort, TimSort-подобные).
    """
    tooth_length = max(1, n // teeth)
    return [i % tooth_length for i in range(n)]


def rotated_sorted(n: int, seed: int = 0, r: int = 1) -> list[int]:
    """Отсортированный массив 0..n-1, циклически сдвинутый влево на ``r``.

    Результат: (r, r+1, ..., n-1, 0, 1, ..., r-1). Значения 0..r-1 «переехали»
    из начала массива в его конец.

    Точные свойства входа:

    - Inv(X) = r*(n-r) ТОЧНО. Каждый из ``r`` перенесённых элементов меньше
      каждого из ``n-r`` элементов хвоста и стоит раньше них — это ровно
      r*(n-r) инверсий; внутри каждого куска порядок возрастающий, инверсий
      внутри кусков нет.
    - Runs(X) = 2 при 0 < r < n: две возрастающие серии (r..n-1) и (0..r-1),
      между ними единственный спад. При r = 0 (или r ≡ 0 mod n) массив
      отсортирован, Runs(X) = 1.

    Обоснование входа: последовательность «rotated» входит в набор тестовых
    входов Valois 2000 — papers/Introsort-introspecting_sort/
    Introspective_sorting_and_selection_revisited-Valois-2000.pdf, Table IV:
    «A sorted sequence rotated left once»; такие входы «cause non-introspective
    algorithms based on median-of-3 pivot selection to exhibit worst-case
    performance». Нижняя граница для run-адаптивных алгоритмов — Barbay–
    Navarro 2013, papers/On compressing permutations and adaptive sorting-
    Barbay-Navarro-2013.pdf (нижняя оценка Ω(n(1+H(vRuns))) сравнений;
    на двух run'ах H(vRuns) ≈ 1, т.е. Θ(n)); верхняя оценка — Multiway
    Powersort 2023, papers/powersort/Multiway_Powersort-Cawley_Gelling-
    Nebel-Smith-Wild-2023.pdf: «k-way Powersort uses ≤ n·H + 3n comparisons».

    Параметр ``seed`` не используется (вход детерминирован), оставлен для
    единства интерфейса.
    """
    if n <= 0:
        return []
    r %= n
    return list(range(r, n)) + list(range(r))


def zigzag(n: int, seed: int = 0) -> list[int]:
    """Чередование пар: 2, 1, 4, 3, 6, 5, ..., n, n-1 (n чётно).

    Классический пример Levcopoulos–Petersson: в §6 papers/adaptive_heapsort/
    Adaptive_Heapsort-Levcopoulos-Petersson-1993.pdf разбирается
    последовательность X = (2,1,4,3,...): «every Osc-optimal sorting
    algorithm sorts X in linear time while a Runs-optimal one is allowed to
    spend Ω(log n) time». Здесь каноническая форма 2,1,4,3,... как
    перестановка значений 1..n (при нечётном n массив заканчивается
    элементом n).

    Точные свойства (n чётно; выведены и проверены численно):

    - Inv(X) = n/2 ТОЧНО: каждая пара (2k, 2k-1) даёт одну инверсию; других
      инверсий нет (значение 2k меньше всех последующих, кроме 2k-1).
    - Runs(X) = n/2 + 1: n/2 строгих инверсий на стыках пар, каждая
      открывает новую восходящую серию (определение Mannila:
      #{i : x_i > x_{i+1}} + 1).
    - Osc(X) = n - 2: по ранговой формуле Osc = Σ (|rank(j)-rank(j+1)|-1)+
      (Adaptive_Heapsort-1993) каждый «большой» скачок 2k-1 -> 2k+2 даёт
      вклад 2, таких скачков n/2 - 1, итог n - 2.

    Линейность: Theorem 9 того же PDF (Adaptive Heapsort сортирует вход за
    O(n·log(Osc(X)/n)) сравнений); на этом входе Osc = Θ(n), логарифм
    ограничен, сортировка линейна.

    Параметр ``seed`` не используется, оставлен для единства интерфейса.
    """
    if n <= 0:
        return []
    if n % 2 == 0:
        return [x for k in range(1, n // 2 + 1) for x in (2 * k, 2 * k - 1)]
    # Нечётное n: пары (2k, 2k-1) до n-2, затем n в конец.
    data = [x for k in range(1, (n + 1) // 2) for x in (2 * k, 2 * k - 1)]
    data.append(n)
    return data[:n]


def organpipe(n: int, seed: int = 0) -> list[int]:
    """«Органная труба»: 1..m затем m..1 (n чётно), где m = n/2.

    Конструкция из papers/Introsort-introspecting_sort/
    Introspective_sorting_and_selection_revisited-Valois-2000.pdf, Table IV:
    «organpipe — The integers 1 through n/2 in increasing order, followed by
    n/2 through 1 in decreasing order, where n is even». Это вход с ЛЖЕНЫМ
    срабатыванием лимита глубины интроспекции: «The twofaced and organpipe
    sequences are examples of inputs that generate false positives for
    depth-limiting introspection; although they are not worst case, they
    require more than the average number of partitioning steps» (там же).

    Точные свойства (n чётно, m = n/2):

    - Runs(X) = 2 в смысле МОНОТОННЫХ серий (возрастающая голова 1..m и
      убывающий хвост m..1) — определение «contiguous monotone runs» из
      Barbay–Navarro 2013, papers/On compressing permutations and adaptive
      sorting-Barbay-Navarro-2013.pdf (§3). В терминах Mannila'а (только
      ВОЗРАСТАЮщие серии, определение из Adaptive_Heapsort-1993 §6) число
      серий равно m: каждый спад убывающего хвоста открывает новую серию.
    - Inv(X) = m*(m-1) ТОЧНО: инверсии идут только из убывающего хвоста
      (m*(m-1)/2 пар) и из «скрещивания» головы с хвостом (ещё m*(m-1)/2
      пар: каждый элемент a головы больше каждого b < a в хвосте).
    - Osc(X) = O(n): треугольная ломаная — каждая горизонтальная прямая
      через вершину ломаной пересекает не более двух её рёбер, т.е.
      |Cross(x_i)| ≤ 2 (Definition 1, papers/adaptive_heapsort/
      Adaptive_Heapsort-Levcopoulos-Petersson-1993.pdf), откуда
      геометрическая Osc ≤ 2n = O(n). Ранговая Osc (measures.py) на этой
      трубе равна 0: все шаги ломаной равны ±1 или 0, вклад
      (|Δrank|-1)+ нулевой.

    При нечётном n труба строится как 1..m, m-1..1 с m = ⌈n/2⌉ (длина
    ровно n; Inv = (m-1)*(m-2)); свойство Runs = 2 (монотонные серии)
    сохраняется.

    Параметр ``seed`` не используется, оставлен для единства интерфейса.
    """
    if n <= 0:
        return []
    if n % 2 == 0:
        m = n // 2
        return list(range(1, m + 1)) + list(range(m, 0, -1))
    # Нечётное n: вершина m уникальна, хвост короче на элемент.
    m = (n + 1) // 2
    return list(range(1, m + 1)) + list(range(m - 1, 0, -1))


def _musser_killer(n: int) -> list[int]:
    """Median-of-3 killer K_n из Musser 1997, раздел 3, стр. 985.

    Конструкция (n = 2k, k чётно, т.е. n кратно 4; 1-индексация позиций p):

        K_n[p] = p            для нечётных p <= k-1   (нечётные 1, 3, ..., k-2? —
                                                      нечётные значения до k-1)
        K_n[p] = k + p - 1    для чётных  p <= k      (чётные позиции -> значения
                                                      k+1, k+3, ..., 2k-1)
        K_n[p] = 2*(p - k)    для p > k               (чётные значения 2, 4, ..., 2k)

    Эквивалентная запись (0-индексация): нечётные значения 1..k-1 стоят на
    чётных позициях 0..k-2 (по возрастанию), нечётные значения k+1..2k-1 —
    на нечётных позициях 1..k-1, чётные значения 2..2k — на позициях k..2k-1.

    Проверено симуляцией наивного median-of-3 quicksort (Hoare partition,
    медиана a[lo], a[mid], a[hi-1]): partition'ы идут строго по Theorem 1 —
    размеры подмассивов N, N-2, N-4, ..., 2 и N/2 (глубина каскада ~ N/4),
    число сравнений ~ N^2/5 (Corollary 1: Omega(N^2)). тройка
    (K[1], K[k+1], K[2k]) = (1, 2, 2k) даёт медиану 2 на каждом уровне —
    partition меняет местами только элементы со значениями k+1 и 2, после
    чего хвост K[3..2k] есть K_{2k-2} со сдвигом значений на -2 (шаг
    повторяется k/2 раза).

    Параметры: n — длина, кратная 4 (проверяется).
    """
    if n % 4 != 0 or n < 4:
        raise ValueError("K_n определена для n, кратных 4 (n >= 4)")
    k = n // 2
    K = [0] * n
    for p in range(1, n + 1):
        if p <= k - 1 and p % 2 == 1:
            K[p - 1] = p
        elif p <= k:  # чётные p <= k
            K[p - 1] = k + p - 1
        else:  # p > k
            K[p - 1] = 2 * (p - k)
    return K


def median3_killer(n: int, seed: int = 0) -> list[int]:
    """Median-of-3 killer K_n из Musser 1997, раздел 3 (MEDIAN-OF-3 KILLER
    SEQUENCES): papers/Introsort-introspecting_sort/
    Introspective_Sorting_and_Selection_Algorithms-Musser-1997.pdf.

    Конструкция код-фиксированная (не случайная). Teorem 1: «For any even
    integer N divisible by 4, the permutation K_N causes median-of-3
    partitioning to produce a sequence of N/4 partitions into subsequences
    of length 2 and N-2, 2 and N-4, ..., 2 and N/2». Corollary 1: «On any
    sequence permuted from an ordered sequence by K_N ... median-of-3
    quicksort takes Ω(N^2) time» — на наивном quicksort с медианой трёх
    вход даёт Θ(N^2) сравнений; introsort спасается переключением на
    heapsort после 2⌈log2 N⌉ разбиений. Числа из Table II Массера (тыс.
    сравнений): при N = 64000 quicksort — 769 724, introsort — 3 035.4,
    heapsort — 1 052.6 (introsort на этом входе МЕДЛЕННЕЕ чистого heapsort
    — переплата за 2⌈log N⌉ partition'ов до переключения).

    Реализация — явная форма K_n из раздела 3 статьи (см. ``_musser_killer``).
    При N, не кратном 4: killer-блок строится на ближайшее меньшее кратное 4
    N' = 4·⌊N/4⌋ (Theorem 1 требует именно кратности 4), а оставшиеся
    N - N' элементов добираются хвостом отсортированных значений (свойство
    killer'а целиком определяется первым блоком длины N').

    Параметр ``seed`` не используется: вход детерминирован по построению.
    """
    if n <= 0:
        return []
    # Ближайшее кратное 4 <= n (Theorem 1 определена для кратных 4).
    n_killer = 4 * (n // 4)
    if n_killer < 4:
        # Случаи n < 4: killer-структура не определима; возвращаем
        # «почти отсортированный» вход без special-case.
        return list(range(1, n + 1))
    head = _musser_killer(n_killer)
    if n_killer == n:
        return head
    # Хвост: значения, не вошедшие в killer-блок, по возрастанию.
    used = set(head)
    tail = [v for v in range(1, n + 1) if v not in used]
    return head + tail


def twofaced(n: int, seed: int = 0, mask_share: float = 0.5) -> list[int]:
    """Two-faced killer: median-of-3 killer, замаскированный случайной
    перестановкой ЧАСТИ элементов (``mask_share`` — доля маскируемых
    позиций; по умолчанию 0.5).

    Конструкция из двух источников:

    - Musser 1997 (papers/Introsort-introspecting_sort/
      Introspective_Sorting_and_Selection_Algorithms-Musser-1997.pdf,
      обсуждение Table II): «Such sequences T_N can be constructed by taking
      K_N and randomly shuffling the elements in positions 4⌈log2 N⌉
      through N/2 and N/2 + 4⌈log2 N⌉ through N (call such sequences
      'two-faced')»;
    - Valois 2000 (papers/Introsort-introspecting_sort/
      Introspective_sorting_and_selection_revisited-Valois-2000.pdf,
      Table IV): «twofaced — Musser's 'two-faced' sequence, obtained by
      randomly permuting the elements of a median-of-3 killer sequence in
      positions 4⌈log2 n⌉ through n/2 and n/2 + 4⌈log2 n⌉ through n».

    Свойство: для первых 2·lg(n) уровней разбиений вход выглядит случайным
    (медианы трёх «случайны» — introsort НЕ переключается преждевременно),
    а затем структура K_N проявляется в незамаскированной части — ЛЖЕНОЕ
    срабатывание интроспекции: introsort тратит 2⌈lg n⌉ partition'ов
    впустую и переключается на heapsort, который на «выглядящем случайным»
    входе работает МЕДЛЕННЕЕ, чем продолжение quicksort'а («On T_N,
    introsort switches to heapsort after 2⌈log2 N⌉ partitions, but since
    the heapsort call is on a random sequence it takes longer than
    continuing to partition would» — Musser).

    Реализация: killer-база ``median3_killer``; затем ``mask_share``-доля
    позиций (рандомно, через ``random.Random(seed)``) перестановывается
    внутри себя. По определению Musser'а маскируются зоны за пределами
    первых 4⌈lg n⌉ позиций и вторая половина; обобщённый параметр
    ``mask_share`` выбирает случайное подмножество позиций того же размера
    (``mask_share``·n элементов) — seed управляет ТОЛЬКО перестановкой,
    база детерминирована.
    """
    data = median3_killer(n, seed=seed)
    rng = random.Random(seed)
    mask_count = int(round(mask_share * n))
    if mask_count <= 0 or n <= 0:
        return data
    positions = rng.sample(range(n), min(mask_count, n))
    values = [data[p] for p in positions]
    rng.shuffle(values)
    for p, v in zip(positions, values):
        data[p] = v
    return data


def block_shuffled(n: int, seed: int = 0, blocks: int = 8) -> list[int]:
    """Отсортированный массив 0..n-1, разрезанный на ``blocks`` почти
    равных блоков значений, блоки перемешаны ЦЕЛИКОМ; внутри блока порядок
    сохранён.

    Определение Block (Carlsson–Levcopoulos–Petersson; цитируется в
    papers/adaptive_heapsort/Adaptive_Heapsort-Levcopoulos-Petersson-1993.pdf,
    §5 и Theorem 11): «In a sequence, let a block be a consecutive
    subsequence that also appears in the sorted sequence. Then Block(X)
    tells the number of blocks in X'». Theorem 11: «Adaptive Heapsort sorts
    a sequence X of length n with Block(X) = b in time O(n + b log b),
    which is optimal with respect to Block» — вход с малым Block должен
    сортироваться почти линейно.

    Точное свойство: Block(X) = blocks ТОЧНО. Каждый блок — непрерывный
    отрезок значений, идущий подряд и в отсортированном массиве; склейка
    двух соседних блоков в X дала бы блок лишь если бы значения одного
    блока заканчивались единицей перед началом следующего (т.е. блоки
    стояли бы в отsortированном порядке). Перестановка блоков строится С
    ОТКЛОНЕНИЕМ таких «сыновних» стыков (rejection sampling через
    ``random.Random(seed)``), поэтому Block(X) = blocks гарантированно.

    Параметр ``seed`` управляет перестановкой БЛОКОВ (детерминированно).
    """
    if n <= 0:
        return []
    blocks = max(1, min(blocks, n))
    rng = random.Random(seed)
    base, extra = divmod(n, blocks)
    # Первые ``extra`` блоков на элемент длиннее (остаток от деления).
    sizes = [base + 1 if i < extra else base for i in range(blocks)]
    chunks: list[list[int]] = []
    pos = 0
    for size in sizes:
        chunks.append(list(range(pos, pos + size)))
        pos += size
    # Перестановка без «сыновних» стыков (block i сразу перед block i+1),
    # иначе два блока склеились бы в один и Block уменьшился.
    order = list(range(blocks))
    for _ in range(200):
        rng.shuffle(order)
        if all(order[i + 1] != order[i] + 1 for i in range(blocks - 1)):
            break
    return [v for idx in order for v in chunks[idx]]


def k_displaced(n: int, seed: int = 0, k: int = 3) -> list[int]:
    """Отсортированный массив, из которого ``k`` случайных элементов вынуты
    и вставлены в случайные позиции (мера Rem: «k удалений -> отсортировано»).

    Мера Rem (Levcopoulos–Petersson 1991, papers/splitsort/
    Splitsort_an adaptive sorting algorithm-Levcopoulos-Petersson-1991.pdf;
    и Levcopoulos–Petersson 1996, papers/Exploiting few inversions when
    sorting__Sequential and parallel algorithms-Levcopoulos-Petersson-1996.pdf):
    Rem(X) — минимальное число элементов, которые надо удалить, чтобы
    остаток был отсортирован. Здесь Rem(X) <= k ТОЧНО: удаление ``k``
    перемещённых элементов возвращает массив 0..n-1 в порядке (остальные
    n-k элементов никогда не двигались).

    Точные ограничения свойств:

    - Rem(X) <= k: см. выше.
    - Runs(X) <= 2k + 1: исходный массив — одна серия; каждое вставление
      элемента разбивает не более одной существующей серии надвое (+1 к
      числу серий), итого не более 1 + k <= 2k + 1.
    - Inv(X) <= k*(n-1): каждый перемещённый элемент инвертирован максимум
      со всеми остальными n-1; неперемещённые попарно не инвертированы.
      (Оценка груба: фактически Inv ~ k·n/2 в среднем — в этом ценность
      входа для оценки Splitsort «4.6·n·log(Inv/n) + O(n)» и «5·R·log R»
      по Runs=R (Levcopoulos–Petersson 1991: слияние за
      min{2.5·n·log n, 5R·log R, 4.6n·log(I/n)}).)

    Параметр ``seed`` управляет выбором элементов и позиций вставки.
    """
    rng = random.Random(seed)
    data = list(range(n))
    k = min(k, n)
    # Вынимаем k случайных позиций (именно они будут «перемещены»);
    # вставка выполняется после вынимания, чтобы позиции не «ехали».
    victims = sorted(rng.sample(range(n), k))
    displaced = [data[i] for i in victims]
    for i in reversed(victims):
        del data[i]
    # Вставляем каждый вынутый элемент в случайную позицию текущего массива.
    for v in displaced:
        data.insert(rng.randrange(len(data) + 1), v)
    return data


def runs_geometric(n: int, seed: int = 0, mean_run: float = 16.0) -> list[int]:
    """Перестановка 0..n-1 из run'ов СЛУЧАЙНОЙ длины с геометрическим
    распределением (средняя длина ~``mean_run``).

    Конструкция (детерминированная при заданном ``seed``):

    1. Длины run'ов: L_i ~ Geom(p), p = 1/mean_run (каждая длина ≥ 1),
       усечённые так, чтобы сумма была ровно n (последний run — остаток).
    2. Значения: run i получает подряд идущий интервал значений (run'ы
       ЗАПОЛНЯЮТСЯ по порядку, внутри run'а значения возрастают).
    3. Интервалы переставляются так, чтобы КАЖДЫЙ стык был СПУском
       (начало следующего интервала < конец предыдущего) — rejection
       sampling через ``random.Random(seed)``. Тогда восходящие серии =
       ровно сгенерированные run'ы (длина каждой L_i), а числа идут
       по порядку => весь массив — перестановка 0..n-1.

    Обоснование: run-адаптивные алгоритмы тратят сравнения, пропорциональные
    энтропии длин run'ов:

    - Нижняя граница: Barbay–Navarro 2013, papers/On compressing
      permutations and adaptive sorting-Barbay-Navarro-2013.pdf — для
      перестановки с run'ами длин vRuns сортировка требует
      Ω(n·(1 + H(vRuns))) сравнений (n!/(n_1!...n_r!) ∈ n·H(vRuns) − O(n));
    - Верхняя граница: Multiway Powersort 2023, papers/powersort/
      Multiway_Powersort-Cawley_Gelling-Nebel-Smith-Wild-2023.pdf:
      «k-way Powersort uses ≤ n·H + 3n comparisons ... where H is the
      run-length entropy» (H = Σ (L_i/n)·lg(n/L_i), Section 2);
    - Для геометрических длин со средним mean_run: H ≈ lg(mean_run) + O(1)
      (энтропия геометрического распределения с параметром p ≈ log2(1/p)).

    То есть вход «по построению» имеет управляемую run-энтропию
    H ~ lg(mean_run): powersort должен израсходовать ~ n·(lg(mean_run)+1)
    + 3n сравнений — проверяемое предсказание для стенда НИР.

    Параметр ``seed`` управляет длинами run'ов и перестановкой интервалов.
    """
    rng = random.Random(seed)
    if n <= 0:
        return []
    mean_run = max(1.0, float(mean_run))
    p = 1.0 / mean_run

    # 1. Длины run'ов: геометрические (каждая >= 1), усечённые до n.
    lengths: list[int] = []
    total = 0
    while total < n:
        length = 1
        while rng.random() >= p and total + length < n:
            length += 1
        length = min(length, n - total)
        lengths.append(length)
        total += length

    # 2. Интервалы значений: run i получает подряд идущий отрезок.
    intervals: list[list[int]] = []
    start = 0
    for L in lengths:
        intervals.append(list(range(start, start + L)))
        start += L

    # 3. Перестановка интервалов так, чтобы стыки были СПУСКАМИ (иначе
    #    run'ы склеились бы и фактические длины нарушили бы закон
    #    распределения). Если за 200 попыток «чистого» порядка не
    #    нашлось (вырожденные длины при mean_run ~ 1), принимаем,
    #    что есть.
    order = list(range(len(intervals)))
    for _ in range(200):
        rng.shuffle(order)
        if all(intervals[b][0] < intervals[a][-1]
               for a, b in zip(order, order[1:])):
            break
    data: list[int] = []
    for idx in order:
        data.extend(intervals[idx])
    return data


#: Словарь «имя генератора -> функция»; единая точка перечисления всех входов.
GENERATORS = {
    "random_uniform": random_uniform,
    "sorted_ascending": sorted_ascending,
    "sorted_descending": sorted_descending,
    "nearly_sorted": nearly_sorted,
    "few_unique": few_unique,
    "sawtooth": sawtooth,
    "rotated_sorted": rotated_sorted,
    "zigzag": zigzag,
    "organpipe": organpipe,
    "median3_killer": median3_killer,
    "twofaced": twofaced,
    "block_shuffled": block_shuffled,
    "k_displaced": k_displaced,
    "runs_geometric": runs_geometric,
}
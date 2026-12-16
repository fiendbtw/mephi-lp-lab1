"""Перечисление ВСЕХ допустимых паттернов резки.

Паттерн a = (a_0..a_5) допустим для трубы длины L, если
    sum_i (l_i + w) * a_i <= L + w,   sum_i a_i >= 1,   a_i — целые >= 0.
Это в точности условие «sum l_i a_i + w*(k-1) <= L», где k = число деталей:
на k деталей нужно k-1 пропилов.

ВАЖНО: немаксимальные паттерны сознательно НЕ отбрасываются —
при ограничениях-равенствах на спрос они могут быть необходимы.
"""
from typing import List, Sequence, Tuple

import pandas as pd


def enumerate_patterns(order_lengths_mm: Sequence[int],
                       pipe_len_mm: int,
                       kerf_mm: int) -> List[Tuple[int, ...]]:
    """Полный перебор с отсечением по остатку вместимости (целая арифметика)."""
    n = len(order_lengths_mm)
    weights = [l + kerf_mm for l in order_lengths_mm]
    capacity = pipe_len_mm + kerf_mm
    a = [0] * n
    result: List[Tuple[int, ...]] = []

    def rec(i: int, rest: int, count: int) -> None:
        if i == n:
            if count > 0:                    # пустой паттерн не нужен
                result.append(tuple(a))
            return
        w = weights[i]
        for k in range(rest // w + 1):       # отсечение: больше не влезет
            a[i] = k
            rec(i + 1, rest - k * w, count + k)
        a[i] = 0

    rec(0, capacity, 0)
    return result


def build_pattern_table(pipe_lengths_mm: Sequence[int],
                        order_lengths_mm: Sequence[int],
                        kerf_mm: int) -> pd.DataFrame:
    """Таблица паттернов: столбцы будущей матрицы A и коэффициенты цели."""
    rows = []
    pid = 0
    for t, L in enumerate(pipe_lengths_mm):
        pats = enumerate_patterns(order_lengths_mm, L, kerf_mm)
        pats.sort()                          # детерминированный порядок столбцов
        for a in pats:
            used = sum(l * ai for l, ai in zip(order_lengths_mm, a))
            parts = sum(a)
            waste = L - used                 # полный отход, мм/труба  -> ЦЕЛЬ
            kerf_loss = kerf_mm * (parts - 1)
            row = {"pattern_id": pid, "pipe_type": t}
            row.update({f"a_{i}": a[i] for i in range(len(a))})
            row.update({
                "parts": parts,
                "used_mm": used,
                "waste_mm": waste,
                "kerf_loss_mm": kerf_loss,
                "trim_mm": waste - kerf_loss,   # обрезок без стружки
            })
            rows.append(row)
            pid += 1

    df = pd.DataFrame(rows)
    # физические инварианты — если хоть один нарушен, данные не пишем
    assert (df["waste_mm"] >= 0).all(), "отрицательный отход — ошибка в переборе"
    assert (df["trim_mm"] >= 0).all(), "отрицательный обрезок — ошибка учёта реза"
    assert (df["parts"] >= 1).all()
    return df
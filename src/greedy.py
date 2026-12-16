import numpy as np


def greedy_reference_plan(A: np.ndarray,          # (m, n_orders), шт/труба
                          waste_mm: np.ndarray,   # (m,), мм/труба
                          parts: np.ndarray,      # (m,), шт/труба
                          pipe_type: np.ndarray,  # (m,), индекс типа
                          pipe_lengths_mm: np.ndarray,
                          demand: np.ndarray):
    remaining = np.asarray(demand, dtype=np.int64).copy()
    usage = np.zeros(len(pipe_lengths_mm), dtype=np.int64)
    score = waste_mm / parts                      # мм лома на деталь
    plan = []

    while remaining.sum() > 0:
        fits = np.all(A <= remaining, axis=1)     # без перепроизводства
        if not fits.any():
            raise RuntimeError("жадный план зашёл в тупик: проверьте длины деталей")
        masked = np.where(fits, score, np.inf)
        # np.lexsort: ПОСЛЕДНИЙ ключ — главный
        best = int(np.lexsort((pipe_lengths_mm[pipe_type], -parts, masked))[0])
        remaining -= A[best]
        usage[pipe_type[best]] += 1
        plan.append(best)

    return usage, np.array(plan, dtype=np.int64)
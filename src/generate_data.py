"""Генерация данных варианта 19 (seed = 10016).

Запуск:  python -m src.generate_data

Порядок обращений к ГСЧ (зафиксирован, воспроизводим):
  1) длины 6 деталей   — выборка без повторов из сетки 1500..4200 мм
  2) спрос 6 позиций   — целые 50..200 шт
  3) цены 5 типов труб — руб/м ~ U(190, 250)
  4) запас склада      — целые 0..2 трубы поверх жадного плана
Шаг «перечисление паттернов» случайности не содержит.
"""
import json
import platform

import numpy as np
import pandas as pd

from . import config as C
from .greedy import greedy_reference_plan
from .patterns import build_pattern_table


def main() -> None:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)

    L = np.array(C.PIPE_LENGTHS_MM, dtype=np.int64)

    # --- 1..3: случайные параметры ---
    l = np.sort(rng.choice(C.ORDER_LENGTH_GRID_MM, size=C.N_ORDERS, replace=False)).astype(np.int64)
    d = rng.integers(C.DEMAND_MIN, C.DEMAND_MAX + 1, size=C.N_ORDERS).astype(np.int64)
    price_per_m = rng.uniform(C.PRICE_PER_M_MIN, C.PRICE_PER_M_MAX, size=len(L))
    price = np.round(price_per_m * L / 1000.0, 2)

    assert l.max() <= L.min(), "деталь не влезает ни в одну трубу"

    # --- 4: паттерны (детерминированы данными) ---
    pat = build_pattern_table(tuple(L), tuple(l), C.KERF_MM)
    assert len(pat) <= C.MAX_PATTERNS, "слишком много паттернов, сузьте сетку длин"

    a_cols = [f"a_{i}" for i in range(C.N_ORDERS)]
    A = pat[a_cols].to_numpy(dtype=np.int64)
    waste = pat["waste_mm"].to_numpy(dtype=np.int64)
    parts = pat["parts"].to_numpy(dtype=np.int64)
    ptype = pat["pipe_type"].to_numpy(dtype=np.int64)

    # --- 5: склад от опорного жадного плана ---
    usage, plan = greedy_reference_plan(A, waste, parts, ptype, L, d)
    slack = rng.integers(C.STOCK_SLACK_MIN, C.STOCK_SLACK_MAX + 1, size=len(L)).astype(np.int64)
    s = np.maximum(usage + slack, C.STOCK_FLOOR)

    # --- независимая проверка опорного плана (без солвера) ---
    x_ref = np.bincount(plan, minlength=len(pat)).astype(np.int64)
    assert np.array_equal(A.T @ x_ref, d), "жадный план не выполняет заказ точно"
    assert np.array_equal(np.bincount(ptype, weights=x_ref, minlength=len(L)).astype(np.int64), usage)
    assert (usage <= s).all()
    greedy_waste_mm = int(waste @ x_ref)

    need_mm = int(l @ d)
    have_mm = int(L @ s)
    assert have_mm >= need_mm, "склад не покрывает заказ даже по длине"

    # --- запись данных ---
    pipes = pd.DataFrame({
        "pipe_type": np.arange(len(L)),
        "length_mm": L,
        "length_m": L / 1000.0,
        "price_rub": price,
        "price_per_m_rub": np.round(price_per_m, 2),
        "stock_qty": s,
    })
    orders = pd.DataFrame({
        "order_id": np.arange(C.N_ORDERS),
        "length_mm": l,
        "length_m": l / 1000.0,
        "demand_qty": d,
    })
    pipes.to_csv(C.DATA_DIR / "pipes.csv", index=False)
    orders.to_csv(C.DATA_DIR / "orders.csv", index=False)
    pat.to_csv(C.DATA_DIR / "patterns.csv", index=False)

    meta = {
        "student": C.STUDENT, "group": C.GROUP,
        "N": C.N, "Q": C.Q, "Y": C.Y,
        "variant": C.VARIANT, "seed": C.SEED,
        "task": "Минимизация отходов при резке труб (усреднённая ЛП-постановка)",
        "units": "внутри кода — целые мм; в отчёте — метры",
        "kerf_mm": C.KERF_MM,
        "kerf_rule": "на k деталей k-1 пропилов: sum((l_i+w)*a_i) <= L+w",
        "pattern_policy": "оставлены все допустимые паттерны, включая немаксимальные",
        "stock_rule": "s_t = max(жадный_план_t + U{0..2}, 10)",
        "rng_call_order": ["order_lengths", "demand", "price_per_m", "stock_slack"],
        "greedy_usage": usage.tolist(),
        "stock_slack": slack.tolist(),
        "greedy_waste_m": greedy_waste_mm / 1000.0,
        "n_patterns": int(len(pat)),
        "patterns_per_type": pat.groupby("pipe_type").size().tolist(),
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
    }
    (C.DATA_DIR / "params.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # --- лог прямо в терминал ---
    print(f"Вариант {C.VARIANT} | seed {C.SEED} | пропил {C.KERF_MM} мм\n")
    print("ТРУБЫ (склад):")
    print(pipes.to_string(index=False), "\n")
    print("ЗАКАЗ:")
    print(orders.to_string(index=False), "\n")
    print("Паттернов по типам труб:", meta["patterns_per_type"], "| всего:", len(pat))
    print("Жадный опорный план, труб по типам:", usage.tolist())
    print(f"Отход жадного плана: {greedy_waste_mm/1000:.3f} м")
    print(f"Длина заказанных деталей: {need_mm/1000:.3f} м | металла на складе: {have_mm/1000:.3f} м")
    print(f"\nФайлы записаны в {C.DATA_DIR}")


if __name__ == "__main__":
    main()
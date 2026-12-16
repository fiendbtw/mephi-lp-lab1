"""Теневые цены, прогноз vs факт и диапазоны устойчивости правых частей.

    python -m src.shadow_prices
    python -m src.shadow_prices --backend scipy

Обязательный эксперимент 5 ТЗ + вопрос 6 к защите
("на сколько можно изменить ресурс, чтобы цена оставалась действительной").
"""
import argparse

import numpy as np
import pandas as pd

from . import config as C
from .data_io import load_instance
from .model import build_model
from .solve import solve

RANGE_SEARCH_UP = 300.0     # насколько далеко ищем границу диапазона, шт
AFFINE_TOL = 1e-6           # допуск проверки линейности, мм


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР-1: теневые цены и диапазоны")
    ap.add_argument("--backend", choices=["highspy", "scipy"], default="highspy")
    ap.add_argument("--algorithm", choices=["simplex", "ipm"], default="simplex")
    args = ap.parse_args()

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    inst = load_instance()
    model = build_model(inst)
    log = C.OUT_DIR / "highs_shadow_prices.log"
    res = solve(model, args.algorithm, args.backend, log)
    if not res.ok:
        raise RuntimeError("базовая задача не решена")

    obj0 = res.objective
    d0 = inst.d.astype(float)
    s0 = inst.stock.astype(float)
    n_i, n_t = inst.n_orders, inst.n_types

    # значения строк пересчитываем независимо, а не берём из объекта солвера
    produced = inst.A.T @ res.x
    used = np.array([res.x[inst.pipe_type == t].sum() for t in range(n_t)])
    row_value = np.concatenate([produced, used])
    rhs = np.concatenate([d0, s0])
    dual = res.row_dual                       # = dZ/d(rhs), мм на единицу
    is_eq = np.concatenate([np.ones(n_i, bool), np.zeros(n_t, bool)])
    slack = np.where(is_eq, 0.0, rhs - row_value)
    active = np.abs(rhs - row_value) <= 1e-7

    def obj_at(kind: str, idx: int, delta: float):
        d = d0.copy(); s = s0.copy()
        if kind == "demand":
            d[idx] += delta
            if d[idx] < 0:
                return None
        else:
            s[idx] += delta
            if s[idx] < 0:
                return None
        r = solve(build_model(inst, demand=d, stock=s), args.algorithm, "scipy")
        return r.objective if r.ok else None

    def affine_ok(kind, idx, delta, slope):
        v = obj_at(kind, idx, delta)
        return v is not None and abs(v - (obj0 + slope * delta)) <= AFFINE_TOL

    def find_range(kind, idx, slope):
        """Границы интервала, на котором Z(delta) = Z0 + slope*delta."""
        bounds = (-float(rhs[idx]), RANGE_SEARCH_UP)
        out = []
        for bound in bounds:
            tiny = bound * 1e-9
            if not affine_ok(kind, idx, tiny, slope):
                out.append(0.0)          # цена не работает даже локально в эту сторону
                continue
            if affine_ok(kind, idx, bound, slope):
                out.append(bound)
                continue
            lo, hi = 0.0, bound
            for _ in range(60):
                mid = (lo + hi) / 2.0
                if affine_ok(kind, idx, mid, slope):
                    lo = mid
                else:
                    hi = mid
            out.append(lo)
        return out

    print(f"Вариант {C.VARIANT} | seed {C.SEED} | базовая цель {obj0:.6f} мм "
          f"({obj0/1000:.6f} м)\n")
    print("=== ТЕНЕВЫЕ ЦЕНЫ (dZ/drhs, мм на единицу правой части) ===")

    rows, probes, ranges = [], [], []
    for k in range(model.m):
        kind = "demand" if k < n_i else "stock"
        idx = k if k < n_i else k - n_i
        unit = "мм/деталь" if kind == "demand" else "мм/трубу"
        meaning = (f"предельный отход ещё одной детали {inst.l[idx]/1000:g} м"
                   if kind == "demand"
                   else f"выигрыш от ещё одной трубы {inst.L[idx]/1000:g} м на складе")
        lo, hi = find_range(kind, idx, dual[k])
        rows.append({
            "row": model.row_names[k], "kind": "equality" if is_eq[k] else "inequality",
            "rhs": rhs[k], "row_value": row_value[k], "slack": slack[k],
            "active": bool(active[k]), "dual_mm_per_unit": dual[k],
            "saving_mm_per_unit": -dual[k], "unit": unit,
            "rhs_range_low": rhs[k] + lo, "rhs_range_high": rhs[k] + hi,
            "meaning": meaning,
        })
        ranges.append({"row": model.row_names[k], "rhs": rhs[k],
                       "dual": dual[k], "delta_low": lo, "delta_high": hi,
                       "rhs_low": rhs[k] + lo, "rhs_high": rhs[k] + hi})
        for delta in (+1.0, -1.0):
            v = obj_at(kind, idx, delta)
            fact = (v - obj0) if v is not None else np.nan
            pred = dual[k] * delta
            probes.append({"row": model.row_names[k], "delta": delta,
                           "status": "optimal" if v is not None else "infeasible",
                           "fact_mm": fact, "prediction_mm": pred,
                           "error_mm": fact - pred,
                           "matches": bool(v is not None and abs(fact - pred) <= 1e-6),
                           "inside_range": bool(lo - 1e-9 <= delta <= hi + 1e-9)})

    sp = pd.DataFrame(rows)
    print(sp[["row", "rhs", "row_value", "slack", "active",
              "dual_mm_per_unit", "rhs_range_low", "rhs_range_high"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

    pr = pd.DataFrame(probes)
    print("\n=== ПРОГНОЗ vs ФАКТ при изменении на 1 штуку ===")
    print(pr.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    bad = pr[(~pr["matches"]) & pr["inside_range"] & (pr["status"] == "optimal")]
    if len(bad):
        print("\nВНИМАНИЕ: прогноз не совпал внутри диапазона — проверь знак двойственных!")
        print(bad.to_string(index=False))
    else:
        print("\nВсе точки внутри диапазонов устойчивости совпали с прогнозом "
              "(знаки двойственных подтверждены численно).")

    # --- денежная оценка дефицитного ресурса ---
    print("\n=== ЭКОНОМИЧЕСКАЯ ИНТЕРПРЕТАЦИЯ ===")
    ppm = inst.price / (inst.L / 1000.0)
    for t in range(n_t):
        k = n_i + t
        if abs(dual[k]) > 1e-9:
            gain_mm = -dual[k]
            gain_rub = gain_mm / 1000.0 * ppm[t]
            headroom = ranges[k]["delta_high"]
            print(f"  {model.row_names[k]}: +1 труба {inst.L[t]/1000:g} м экономит "
                  f"{gain_mm:.4f} мм лома = {gain_rub:.2f} руб по цене {ppm[t]:.2f} руб/м; "
                  f"сама труба стоит {inst.price[t]:.2f} руб.")
            print(f"    цена действительна до +{headroom:.4f} шт; "
                  f"максимальная экономия на этом интервале: "
                  f"{gain_mm*headroom:.4f} мм = {gain_mm*headroom/1000*ppm[t]:.2f} руб.")
        else:
            print(f"  {model.row_names[k]}: теневая цена 0 — ресурс не дефицитен, "
                  f"свободно {slack[k]:.4f} шт; наращивать бессмысленно.")
    for i in range(n_i):
        print(f"  demand_{i} ({inst.l[i]/1000:g} м): предельный отход "
              f"{dual[i]:+.4f} мм/деталь"
              + ("  <-- ОТРИЦАТЕЛЬНЫЙ: короткая деталь заполняет обрезки и СНИЖАЕТ отход"
                 if dual[i] < -1e-9 else ""))

    # --- пошаговые таблицы для графиков ---
    bind = [n_i + t for t in range(n_t) if abs(dual[n_i + t]) > 1e-9]
    steps = []
    targets = (bind[:1] + [int(np.argmax(d0 * inst.l))])
    for k in targets:
        kind = "demand" if k < n_i else "stock"
        idx = k if k < n_i else k - n_i
        lo, hi = ranges[k]["delta_low"], ranges[k]["delta_high"]
        grid = np.unique(np.concatenate([
            np.linspace(max(lo, -rhs[k]), hi, 25),
            np.linspace(hi, hi + max(5.0, 0.4 * abs(hi)), 12),
            [0.0],
        ]))
        for delta in grid:
            v = obj_at(kind, idx, float(delta))
            steps.append({"row": model.row_names[k], "delta": float(delta),
                          "rhs": rhs[k] + delta,
                          "objective_mm": v if v is not None else np.nan,
                          "tangent_mm": obj0 + dual[k] * delta,
                          "inside_range": bool(lo - 1e-9 <= delta <= hi + 1e-9)})
    st = pd.DataFrame(steps)

    sp.to_csv(C.OUT_DIR / "shadow_prices.csv", index=False)
    pr.to_csv(C.OUT_DIR / "shadow_price_probes.csv", index=False)
    pd.DataFrame(ranges).to_csv(C.OUT_DIR / "shadow_price_ranges.csv", index=False)
    st.to_csv(C.OUT_DIR / "shadow_price_steps.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(targets), figsize=(12, 4.2))
        axes = np.atleast_1d(axes)
        for ax, k in zip(axes, targets):
            sub = st[st.row == model.row_names[k]]
            ax.plot(sub.rhs, sub.objective_mm / 1000.0, "o-", ms=3,
                    label="фактический оптимум")
            ax.plot(sub.rhs, sub.tangent_mm / 1000.0, "--",
                    label=f"прогноз по теневой цене {dual[k]:+.3f} мм/шт")
            ax.axvspan(ranges[k]["rhs_low"], ranges[k]["rhs_high"],
                       alpha=0.15, color="green", label="диапазон устойчивости")
            ax.axvline(rhs[k], color="grey", lw=1)
            ax.set_xlabel(f"{model.row_names[k]}, шт")
            ax.set_ylabel("Отход, м")
            ax.set_title(model.row_names[k])
            ax.legend(fontsize=8)
        fig.suptitle(f"ЛР-1, вариант {C.VARIANT}: теневые цены и границы их применимости")
        fig.tight_layout()
        fig.savefig(C.OUT_DIR / "shadow_price_ranges.png", dpi=150)
        print(f"\nГрафик: {C.OUT_DIR / 'shadow_price_ranges.png'}")
    except Exception as exc:
        print("график не построен:", exc)

    print(f"Таблицы: {C.OUT_DIR / 'shadow_prices.csv'}, shadow_price_probes.csv, "
          f"shadow_price_ranges.csv, shadow_price_steps.csv")


if __name__ == "__main__":
    main()
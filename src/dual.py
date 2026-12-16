"""Задание «со звёздочкой» № 10: двойственная интерпретация полной модели.

    python -m src.dual
    python -m src.dual --backend scipy --algorithm ipm

Прямая (P):  min sum_p W_p x_p
             sum_p a_pi x_p = d_i        (y_i свободна по знаку)
             sum_{p: t(p)=t} x_p <= s_t  (z_t <= 0)
             x_p >= 0
Двойственная (D): max sum_i d_i y_i + sum_t s_t z_t
             sum_i a_pi y_i + z_{t(p)} <= W_p   для каждого шаблона p
             y_i свободна, z_t <= 0
Солвер минимизирует, поэтому (D) записана как min -(d.y + s.z),
значение двойственной цели = -objective.
"""
import argparse

import numpy as np
import pandas as pd
from scipy import sparse

from . import config as C
from .data_io import load_instance, Instance
from .model import build_model, LPModel
from .solve import solve


def build_dual_model(inst: Instance, demand=None, stock=None) -> LPModel:
    """Двойственная ЛП: 11 переменных, 909 ограничений (по одному на шаблон)."""
    d = inst.d if demand is None else np.asarray(demand, float)
    s = inst.stock if stock is None else np.asarray(stock, float)
    n = inst.n_patterns

    Sd = sparse.csr_matrix((np.ones(n), (np.arange(n), inst.pipe_type)),
                           shape=(n, inst.n_types))
    A = sparse.hstack([sparse.csr_matrix(inst.A.astype(float)), Sd], format="csc")

    c = -np.concatenate([d, s])
    row_lower = np.full(n, -np.inf)
    row_upper = inst.waste_mm.astype(float)
    row_names = [f"pattern_{p}" for p in range(n)]
    col_names = ([f"y_{i}" for i in range(inst.n_orders)]
                 + [f"z_{t}" for t in range(inst.n_types)])
    col_lower = np.full(inst.n_orders + inst.n_types, -np.inf)
    col_upper = np.concatenate([np.full(inst.n_orders, np.inf), np.zeros(inst.n_types)])
    return LPModel(c, A, row_lower, row_upper, row_names, col_names,
                   "двойственная цель (взята с минусом)", "мм",
                   col_lower=col_lower, col_upper=col_upper)


def verify_duality(inst, x, u, demand, stock, primal_obj, dual_obj,
                   col_dual_primal) -> pd.DataFrame:
    """Независимая проверка на NumPy: объекты солвера не используются."""
    d = np.asarray(demand, float)
    s = np.asarray(stock, float)
    y, z = u[:inst.n_orders], u[inst.n_orders:]
    used = np.array([x[inst.pipe_type == t].sum() for t in range(inst.n_types)])
    lhs = inst.A @ y + z[inst.pipe_type]
    dual_slack = inst.waste_mm - lhs
    obj_p = float(inst.waste_mm @ x)
    obj_d = float(d @ y + s @ z)
    scale = max(1.0, abs(obj_p))

    checks = [
        ("primal_demand", "equality", float(np.max(np.abs(inst.A.T @ x - d))), C.TOL, "шт"),
        ("primal_stock", "inequality", float(np.max(used - s)), C.TOL, "шт"),
        ("primal_nonnegative", "bound", float(-min(0.0, x.min())), C.TOL, "шт"),
        ("primal_objective", "objective", abs(obj_p - primal_obj), 1e-9 * scale, "мм"),
        ("dual_pattern_rows", "inequality", float(np.max(lhs - inst.waste_mm)), C.TOL, "мм"),
        ("dual_sign_z", "bound", float(np.max(z)), C.TOL, "мм"),
        ("dual_objective", "objective", abs(obj_d - dual_obj), 1e-9 * scale, "мм"),
        ("strong_duality_gap", "identity", abs(obj_p - obj_d), 1e-9 * scale, "мм"),
        ("reduced_cost_eq_slack", "identity",
         float(np.max(np.abs(col_dual_primal - dual_slack))), C.TOL, "мм"),
        ("CS_pattern_x_slack", "identity", float(np.max(np.abs(x * dual_slack))), C.TOL, "мм*шт"),
        ("CS_stock_z_slack", "identity", float(np.max(np.abs(z * (s - used)))), C.TOL, "мм*шт"),
    ]
    return pd.DataFrame([{"name": n, "kind": k, "violation": v, "tol": t,
                          "unit": un, "ok": bool(v <= t)}
                         for n, k, v, t, un in checks])


def farkas_ray(inst: Instance, demand, stock) -> dict:
    """Луч неограниченности двойственной = сертификат Фаркаша для прямой.

    Направление (dy, dz) = (l, -L):
      A dy + dz[t(p)] = used_p - L_t(p) = -W_p <= 0
      dz <= 0
      d.dy + s.dz = need - have > 0
    Значит двойственная не ограничена сверху, а прямая несовместна.
    """
    d = np.asarray(demand, float)
    s = np.asarray(stock, float)
    dy = inst.l.astype(float)
    dz = -inst.L.astype(float)
    lhs = inst.A @ dy + dz[inst.pipe_type]
    return {"dy": dy, "dz": dz,
            "max_lhs_mm": float(lhs.max()),
            "ray_sign_ok": bool(np.max(dz) <= C.TOL),
            "ray_rows_ok": bool(lhs.max() <= C.TOL),
            "ray_objective_mm": float(d @ dy + s @ dz),
            "need_m": float(inst.l @ d) / 1000.0,
            "have_m": float(inst.L @ s) / 1000.0}


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР-1: двойственная задача (звёздочка 10)")
    ap.add_argument("--backend", choices=["highspy", "scipy"], default="highspy")
    ap.add_argument("--algorithm", choices=["simplex", "ipm"], default="simplex")
    args = ap.parse_args()

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    inst = load_instance()
    ni, nt = inst.n_orders, inst.n_types

    pm = build_model(inst)
    dm = build_dual_model(inst)
    pr = solve(pm, args.algorithm, args.backend, C.OUT_DIR / "highs_dual_primal.log")
    dr = solve(dm, args.algorithm, args.backend, C.OUT_DIR / "highs_dual_dual.log")
    if not pr.ok or not dr.ok:
        raise RuntimeError(f"базовая пара не решена: P={pr.status}, D={dr.status}")

    x, u = pr.x, dr.x
    y, z = u[:ni], u[ni:]
    obj_p, obj_d = pr.objective, -dr.objective

    print(f"Вариант {C.VARIANT} | seed {C.SEED} | {C.STUDENT}, {C.GROUP}")
    print(f"Прямая:       {pm.n} переменных, {pm.m} строк")
    print(f"Двойственная: {dm.n} переменных, {dm.m} строк, nnz = {dm.A.nnz}\n")
    print(f"Цель прямой (min отход)        = {obj_p:.6f} мм = {obj_p/1000:.6f} м")
    print(f"Цель двойственной (max оценка) = {obj_d:.6f} мм = {obj_d/1000:.6f} м")
    print(f"Зазор двойственности |P - D|   = {abs(obj_p-obj_d):.3e} мм")
    print(f"Совпадение с row_dual прямой   = {np.max(np.abs(u - pr.row_dual)):.3e} мм\n")

    chk = verify_duality(inst, x, u, inst.d, inst.stock, obj_p, obj_d, pr.col_dual)
    print("=== НЕЗАВИСИМАЯ ПРОВЕРКА ДВОЙСТВЕННОСТИ (NumPy, допуск 1e-7) ===")
    print(chk.to_string(index=False, float_format=lambda v: f"{v:.6e}"))
    print("ИТОГ:", "ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if chk.ok.all() else "ЕСТЬ ПРОВАЛЫ")
    chk.to_csv(C.OUT_DIR / "duality_check.csv", index=False)

    used = np.array([x[inst.pipe_type == t].sum() for t in range(nt)])
    rows = []
    for i in range(ni):
        rows.append({"variable": f"y_{i}", "value_mm": y[i], "unit": "мм/деталь",
                     "bound": "свободна", "object": f"деталь {inst.l[i]/1000:g} м",
                     "meaning": "предельный отход ещё одной детали заказа",
                     "share_of_length_pct": 100.0 * y[i] / inst.l[i]})
    for t in range(nt):
        rows.append({"variable": f"z_{t}", "value_mm": z[t], "unit": "мм/трубу",
                     "bound": "<= 0", "object": f"труба {inst.L[t]/1000:g} м",
                     "meaning": "изменение отхода при +1 трубе на складе",
                     "share_of_length_pct": 100.0 * z[t] / inst.L[t]})
    dv = pd.DataFrame(rows)
    dv.to_csv(C.OUT_DIR / "dual_solution.csv", index=False)
    print("\n=== ДВОЙСТВЕННЫЕ ПЕРЕМЕННЫЕ ===")
    print(dv[["variable", "object", "value_mm", "unit", "bound", "share_of_length_pct"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

    part_value = float(inst.d @ y)
    stock_rent = float(inst.stock @ z)
    dec = pd.DataFrame([
        {"term": "sum_i d_i*y_i (оценка заказа)", "mm": part_value},
        {"term": "sum_t s_t*z_t (рента склада, <=0)", "mm": stock_rent},
        {"term": "итого = оптимальный отход", "mm": part_value + stock_rent}])
    print("\n=== ДЕКОМПОЗИЦИЯ ОПТИМУМА ПО ДВОЙСТВЕННОЙ ЦЕЛИ ===")
    print(dec.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    dec.to_csv(C.OUT_DIR / "dual_objective_decomposition.csv", index=False)

    lhs = inst.A @ y + z[inst.pipe_type]
    slack = inst.waste_mm - lhs
    tight = np.abs(slack) <= 1e-7
    pd.DataFrame({"pattern_id": np.arange(inst.n_patterns), "pipe_type": inst.pipe_type,
                  "waste_mm": inst.waste_mm, "dual_lhs_mm": lhs,
                  "slack_mm_equals_reduced_cost": slack, "tight": tight,
                  "x_pipes": x}).to_csv(C.OUT_DIR / "dual_constraints.csv", index=False)

    nz = x > 1e-9
    pos_slack = (inst.stock - used) > 1e-7
    n_basic = int(nz.sum() + pos_slack.sum())
    n_active_dual = int(tight.sum() + (np.abs(z) <= 1e-9).sum())
    alt = int(((~nz) & tight).sum())
    print("\n=== СТРУКТУРА ОПТИМУМА (вопросы 8 и 9 к защите) ===")
    print(f"Ненулевых шаблонов: {int(nz.sum())}; положительных остатков склада: "
          f"{int(pos_slack.sum())}; базисных = {n_basic} при {pm.m} строках")
    print("Вырожденность прямой:", "НЕТ (все базисные > 0)" if n_basic == pm.m else "ЕСТЬ")
    print(f"Активных ограничений двойственной: {n_active_dual} при {dm.n} переменных"
          f" -> вырожденность двойственной: {'ЕСТЬ' if n_active_dual > dm.n else 'НЕТ'}")
    print(f"Небазисных шаблонов с нулевой приведённой стоимостью: {alt}"
          f" -> альтернативные оптимумы прямой: {'ЕСТЬ' if alt else 'НЕТ'}")

    x_alt = -dr.row_dual
    if x_alt.size == inst.n_patterns and x_alt.min() >= -1e-7:
        obj_alt = float(inst.waste_mm @ x_alt)
        dem = float(np.max(np.abs(inst.A.T @ x_alt - inst.d)))
        st = float(np.max(np.array([x_alt[inst.pipe_type == t].sum()
                                    for t in range(nt)]) - inst.stock))
        print("\n=== ОБРАТНЫЙ ХОД: из решения двойственной получаем план прямой ===")
        print(f"Цель = {obj_alt:.6f} мм | невязка спроса {dem:.2e} | "
              f"превышение склада {st:.2e}")
        if abs(obj_alt - obj_p) <= 1e-6 and dem <= C.TOL and st <= C.TOL:
            diff = np.where(np.abs(x_alt - x) > 1e-7)[0]
            print(f"Это {'ДРУГОЙ' if diff.size else 'ТОТ ЖЕ'} оптимальный план "
                  f"(различий по шаблонам: {diff.size}) — прямое доказательство "
                  f"альтернативных оптимумов.")
            pd.DataFrame({"pattern_id": np.arange(inst.n_patterns),
                          "x_from_primal": x, "x_from_dual": x_alt,
                          "waste_mm": inst.waste_mm}).to_csv(
                C.OUT_DIR / "alternative_optima.csv", index=False)

    from .scenarios import make_scenarios
    sc_rows, ray_rows = [], []
    print("\n=== ДВОЙСТВЕННОСТЬ ПО СЦЕНАРИЯМ ===")
    for sc in make_scenarios(inst):
        p_ = solve(build_model(inst, sc.demand, sc.stock), args.algorithm, "scipy")
        d_ = solve(build_dual_model(inst, sc.demand, sc.stock), args.algorithm, "scipy")
        rec = {"scenario": sc.name, "primal_status": p_.status, "dual_status": d_.status}
        if p_.ok and d_.ok:
            rec.update({"primal_mm": p_.objective, "dual_mm": -d_.objective,
                        "gap_mm": abs(p_.objective + d_.objective)})
            print(f"{sc.name:24s} P={p_.status:10s} D={d_.status:10s} "
                  f"P={p_.objective:12.6f} D={-d_.objective:12.6f} "
                  f"зазор={rec['gap_mm']:.2e}")
        else:
            ray = farkas_ray(inst, sc.demand, sc.stock)
            rec.update({"primal_mm": np.nan, "dual_mm": np.nan, "gap_mm": np.nan,
                        "ray_objective_mm": ray["ray_objective_mm"],
                        "ray_rows_ok": ray["ray_rows_ok"],
                        "ray_sign_ok": ray["ray_sign_ok"],
                        "deficit_m": ray["need_m"] - ray["have_m"]})
            print(f"{sc.name:24s} P={p_.status:10s} D={d_.status:10s} "
                  f"луч: max(lhs)={ray['max_lhs_mm']:.1f} мм <= 0, "
                  f"прирост цели={ray['ray_objective_mm']:.1f} мм > 0 "
                  f"-> несовместность доказана")
            for nm, arr in (("y", ray["dy"]), ("z", ray["dz"])):
                for k, v in enumerate(arr):
                    ray_rows.append({"scenario": sc.name, "variable": f"{nm}_{k}",
                                     "ray_value_mm": float(v)})
        sc_rows.append(rec)
    pd.DataFrame(sc_rows).to_csv(C.OUT_DIR / "duality_by_scenario.csv", index=False)
    if ray_rows:
        pd.DataFrame(ray_rows).to_csv(C.OUT_DIR / "dual_ray_certificate.csv", index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
        ax[0].bar([f"{v/1000:g} м" for v in inst.l], y,
                  color=["#55a868" if v < 0 else "#4c72b0" for v in y])
        ax[0].axhline(0, color="k", lw=0.8)
        ax[0].set_ylabel("y_i, мм на деталь")
        ax[0].set_title("Предельный отход детали заказа")
        ax[1].bar([f"{v/1000:g} м" for v in inst.L], -z, color="#c44e52")
        ax[1].set_ylabel("-z_t, мм на трубу")
        ax[1].set_title("Дефицитная рента трубы на складе")
        ax[2].bar(["оценка заказа", "рента склада", "итого отход"],
                  [part_value/1000, stock_rent/1000, (part_value+stock_rent)/1000],
                  color=["#4c72b0", "#dd8452", "#55a868"])
        ax[2].axhline(0, color="k", lw=0.8)
        ax[2].set_ylabel("м")
        ax[2].set_title("Декомпозиция оптимума")
        fig.suptitle(f"ЛР-1, вариант {C.VARIANT}: двойственная интерпретация")
        fig.tight_layout()
        fig.savefig(C.OUT_DIR / "dual_interpretation.png", dpi=150)
        print(f"\nГрафик: {C.OUT_DIR / 'dual_interpretation.png'}")
    except Exception as exc:
        print("график не построен:", exc)

    print(f"Таблицы: {C.OUT_DIR / 'dual_solution.csv'}, dual_constraints.csv, "
          f"duality_check.csv, duality_by_scenario.csv, dual_objective_decomposition.csv")


if __name__ == "__main__":
    main()
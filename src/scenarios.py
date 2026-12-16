"""Сценарный анализ (обязательные эксперименты 3, 4, 5 ТЗ).

    python -m src.scenarios
    python -m src.scenarios --backend scipy --algorithm ipm

Сценарии меняют ТОЛЬКО правые части (спрос d и наличие s).
Матрица A и вектор цели c не меняются — поэтому цели сценариев сравнимы.
"""
import argparse
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .data_io import load_instance, Instance
from .model import build_model
from .solve import solve, explain_status

DEFICIT_SHARE = 0.8      # "уменьшить ресурс на 20%"
DEMAND_GROWTH = 1.2      # "увеличить спрос на 20%"


@dataclass
class Scenario:
    name: str
    kind: str            # base | deficit | stress
    title: str
    demand: np.ndarray
    stock: np.ndarray


def make_scenarios(inst: Instance) -> list:
    d0 = inst.d.astype(float)
    s0 = inst.stock.astype(float)

    def cut_stock(t: int) -> np.ndarray:
        s = s0.copy()
        s[t] = math.floor(DEFICIT_SHARE * s0[t])   # вниз -> не слабее 20%
        return s

    def grow_demand(i: int) -> np.ndarray:
        d = d0.copy()
        d[i] = math.ceil(DEMAND_GROWTH * d0[i])    # вверх -> не слабее 20%
        return d

    # пробное решение (scipy) нужно только чтобы найти активный ресурс
    base = solve(build_model(inst), backend="scipy")
    used = np.bincount(inst.pipe_type, weights=base.x, minlength=inst.n_types)
    binding = [t for t in range(inst.n_types) if s0[t] - used[t] < 1e-7]
    t_bind = binding[0] if binding else int(np.argmax(used))
    free = [t for t in range(inst.n_types) if t not in binding and used[t] > 0]
    t_free = free[0] if free else (t_bind + 1) % inst.n_types
    t_big = int(np.argmax(used))                   # самый используемый тип
    i_max = int(np.argmax(d0 * inst.l))            # самая "тяжёлая" позиция заказа

    s_stress = cut_stock(t_bind)
    s_stress[t_big] = math.floor(DEFICIT_SHARE * s0[t_big])

    return [
        Scenario("S0_base", "base", "базовый: данные варианта без изменений", d0, s0),
        Scenario("S1_deficit_binding", "deficit",
                 f"дефицит: склад {inst.L[t_bind]/1000:g}-м труб -20% "
                 f"({int(s0[t_bind])} -> {int(cut_stock(t_bind)[t_bind])} шт), "
                 f"ресурс активен в базовом плане", d0, cut_stock(t_bind)),
        Scenario("S2_deficit_free", "deficit",
                 f"дефицит: склад {inst.L[t_free]/1000:g}-м труб -20% "
                 f"({int(s0[t_free])} -> {int(cut_stock(t_free)[t_free])} шт), "
                 f"ресурс НЕ активен в базовом плане", d0, cut_stock(t_free)),
        Scenario("S3_deficit_demand", "deficit",
                 f"дефицит: спрос на детали {inst.l[i_max]/1000:g} м +20% "
                 f"({int(d0[i_max])} -> {int(grow_demand(i_max)[i_max])} шт)",
                 grow_demand(i_max), s0),
        Scenario("S4_stress_two_stocks", "stress",
                 f"стресс: склад {inst.L[t_bind]/1000:g}-м и {inst.L[t_big]/1000:g}-м труб "
                 f"одновременно -20%", d0, s_stress),
        Scenario("S5_stress_demand_stock", "stress",
                 f"стресс: весь спрос +20% И склад {inst.L[t_bind]/1000:g}-м труб -20%",
                 np.ceil(DEMAND_GROWTH * d0), cut_stock(t_bind)),
    ]


def independent_check(inst: Instance, x: np.ndarray, demand, stock) -> dict:
    """Независимая проверка на NumPy: объект солвера не используется."""
    x = np.asarray(x, float)
    produced = inst.A.T @ x
    used = np.array([x[inst.pipe_type == t].sum() for t in range(inst.n_types)])
    demand_viol = float(np.max(np.abs(produced - np.asarray(demand, float))))
    stock_viol = float(np.max(used - np.asarray(stock, float)))
    obj = float(inst.waste_mm @ x)
    ok = (np.isfinite(x).all() and x.min() >= -C.TOL
          and demand_viol <= C.TOL and stock_viol <= C.TOL)
    return {"check_ok": bool(ok), "demand_violation": demand_viol,
            "stock_violation": stock_viol, "objective_recalc_mm": obj,
            "pipes": float(x.sum()), "used": used}


def length_certificate(inst: Instance, demand, stock) -> dict:
    """Сертификат несовместности (Фаркаш) через суммарную длину металла.

    Умножаем равенства спроса на l_i, ограничения склада на (-L_t) и складываем:
        sum_p x_p * (sum_i l_i a_pi - L_t(p)) >= sum_i l_i d_i - sum_t L_t s_t
    Слева стоит -sum_p waste_p * x_p <= 0, справа need - have.
    Если need > have, получаем 0 >= положительное число — противоречие.
    """
    need = float(inst.l @ np.asarray(demand, float))
    have = float(inst.L @ np.asarray(stock, float))
    combined_coef = inst.A @ inst.l - inst.L[inst.pipe_type]   # = -waste_mm
    return {"need_m": need / 1000.0, "have_m": have / 1000.0,
            "deficit_m": (need - have) / 1000.0,
            "proves_infeasible": bool(need - have > C.TOL),
            "max_combined_coef_mm": float(combined_coef.max()),
            "rhs_mm": need - have}


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР-1: сценарный анализ")
    ap.add_argument("--backend", choices=["highspy", "scipy"], default="highspy")
    ap.add_argument("--algorithm", choices=["simplex", "ipm"], default="simplex")
    args = ap.parse_args()

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    inst = load_instance()
    scenarios = make_scenarios(inst)

    base_model = build_model(inst)
    base_log = C.OUT_DIR / "highs_scenario_S0.log"
    base = solve(base_model, args.algorithm, args.backend, base_log)
    if not base.ok:
        raise RuntimeError("базовый сценарий не решён — дальше идти нельзя")
    y = base.row_dual[:inst.n_orders]        # мм на деталь
    z = base.row_dual[inst.n_orders:]        # мм на трубу склада
    obj0 = base.objective

    print(f"Вариант {C.VARIANT} | seed {C.SEED} | сценариев: {len(scenarios)}")
    print(f"Базовая цель: {obj0:.6f} мм = {obj0/1000:.6f} м\n")

    rows, plan_rows, cert_rows = [], [], []
    for sc in scenarios:
        model = build_model(inst, demand=sc.demand, stock=sc.stock)
        log = C.OUT_DIR / f"highs_scenario_{sc.name}.log"
        res = solve(model, args.algorithm, args.backend, log)

        dd = sc.demand - inst.d
        ds = sc.stock - inst.stock
        pred = float(y @ dd + z @ ds)        # прогноз по теневым ценам базиса

        rec = {"scenario": sc.name, "kind": sc.kind, "title": sc.title,
               "status": res.status, "iterations": res.iterations,
               "time_ms": res.wall_time * 1000.0,
               "prediction_mm": pred,
               "metal_have_m": float(inst.L @ sc.stock) / 1000.0,
               "metal_need_m": float(inst.l @ sc.demand) / 1000.0}

        print("=" * 78)
        print(f"{sc.name} [{sc.kind}] — {sc.title}")
        print(f"  статус: {res.status} — {explain_status(res)}")

        if res.ok:
            chk = independent_check(inst, res.x, sc.demand, sc.stock)
            fact = res.objective - obj0
            rec.update({"objective_mm": res.objective,
                        "objective_m": res.objective / 1000.0,
                        "delta_fact_mm": fact,
                        "prediction_error_mm": fact - pred,
                        "pipes": chk["pipes"],
                        "check_ok": chk["check_ok"],
                        "demand_violation": chk["demand_violation"],
                        "stock_violation": chk["stock_violation"],
                        "objective_recalc_mm": chk["objective_recalc_mm"]})
            for t in range(inst.n_types):
                rec[f"used_t{t}"] = chk["used"][t]
            print(f"  цель = {res.objective/1000:.6f} м | Δфакт = {fact:+.4f} мм | "
                  f"Δпрогноз = {pred:+.4f} мм | ошибка прогноза = {fact-pred:+.4f} мм")
            print(f"  труб: {chk['pipes']:.4f} | по типам: "
                  + ", ".join(f"{inst.L[t]/1000:g} м: {chk['used'][t]:.3f}/{int(sc.stock[t])}"
                              for t in range(inst.n_types)))
            print(f"  независимая проверка: {'ПРОЙДЕНА' if chk['check_ok'] else 'ПРОВАЛ'} "
                  f"(спрос {chk['demand_violation']:.2e}, склад {chk['stock_violation']:.2e})")
            nz = np.where(res.x > 1e-9)[0]
            for p in nz:
                plan_rows.append({"scenario": sc.name, "pattern_id": int(p),
                                  "pipe_type": int(inst.pipe_type[p]),
                                  "pipe_length_m": inst.L[inst.pipe_type[p]] / 1000.0,
                                  "x_pipes": res.x[p],
                                  "waste_per_pipe_mm": int(inst.waste_mm[p]),
                                  "waste_total_mm": res.x[p] * inst.waste_mm[p]})
        else:
            cert = length_certificate(inst, sc.demand, sc.stock)
            rec.update({"objective_mm": np.nan, "objective_m": np.nan,
                        "delta_fact_mm": np.nan, "prediction_error_mm": np.nan,
                        "certificate_deficit_m": cert["deficit_m"],
                        "certificate_proves": cert["proves_infeasible"]})
            print(f"  металла на складе: {cert['have_m']:.3f} м, "
                  f"требуется на детали: {cert['need_m']:.3f} м")
            if cert["proves_infeasible"]:
                print(f"  СЕРТИФИКАТ НЕСОВМЕСТНОСТИ: не хватает {cert['deficit_m']:.3f} м "
                      f"металла даже при нулевом отходе.")
                print(f"  Конфликтуют: все 6 равенств спроса и ограничения склада "
                      f"(множители l_i и -L_t). Проверка: max коэффициент левой части "
                      f"{cert['max_combined_coef_mm']:.1f} мм <= 0, "
                      f"правая часть {cert['rhs_mm']:.1f} мм > 0 — противоречие.")
                for i in range(inst.n_orders):
                    cert_rows.append({"scenario": sc.name, "row": f"demand_{i}",
                                      "multiplier_mm": float(inst.l[i]),
                                      "rhs": float(sc.demand[i])})
                for t in range(inst.n_types):
                    cert_rows.append({"scenario": sc.name, "row": f"stock_{t}",
                                      "multiplier_mm": -float(inst.L[t]),
                                      "rhs": float(sc.stock[t])})
            else:
                print("  металла достаточно — несовместность структурная (геометрия резки).")
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(C.OUT_DIR / "scenarios.csv", index=False)
    pd.DataFrame(plan_rows).to_csv(C.OUT_DIR / "scenario_plans.csv", index=False)
    if cert_rows:
        pd.DataFrame(cert_rows).to_csv(C.OUT_DIR / "infeasibility_certificate.csv", index=False)

    print("\n" + "=" * 78)
    print("СВОДКА (отход в метрах):")
    show = df[["scenario", "kind", "status", "objective_m", "delta_fact_mm",
               "prediction_mm", "prediction_error_mm"]].copy()
    print(show.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels, vals, colors = [], [], []
        for r in rows:
            labels.append(r["scenario"].replace("_", "\n", 1))
            if r["status"] == "optimal":
                vals.append(r["objective_m"])
                colors.append({"base": "#4c72b0", "deficit": "#dd8452",
                               "stress": "#c44e52"}[r["kind"]])
            else:
                vals.append(0.0)
                colors.append("#bbbbbb")
        bars = ax.bar(labels, vals, color=colors)
        for bar, r in zip(bars, rows):
            if r["status"] == "optimal":
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                        f"{r['objective_m']:.3f}", ha="center", fontsize=9)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, 0.15, "infeasible",
                        ha="center", fontsize=9, rotation=90, color="#555555")
        ax.axhline(obj0 / 1000.0, ls="--", lw=1, color="#4c72b0",
                   label=f"базовый уровень {obj0/1000:.3f} м")
        ax.set_ylabel("Суммарный отход, м")
        ax.set_title(f"ЛР-1, вариант {C.VARIANT}: отход по сценариям")
        ax.legend()
        fig.tight_layout()
        fig.savefig(C.OUT_DIR / "scenarios_objective.png", dpi=150)
        print(f"\nГрафик: {C.OUT_DIR / 'scenarios_objective.png'}")
    except Exception as exc:
        print("график не построен:", exc)

    print(f"Таблицы: {C.OUT_DIR / 'scenarios.csv'}, scenario_plans.csv, "
          f"infeasibility_certificate.csv")


if __name__ == "__main__":
    main()
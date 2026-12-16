"""Независимая проверка решения на NumPy (ТЗ п.1.2.6; ЛР-1, эксперимент 2).

Принципы, которые делают проверку именно НЕЗАВИСИМОЙ:
  1) на вход подаётся только вектор x (числа из CSV) и исходные данные варианта;
     объект солвера и его методы не используются нигде;
  2) матрица выпуска и коэффициенты цели ПЕРЕСЧИТЫВАЮТСЯ из длин в целых мм,
     а не берутся из готовых колонок patterns.csv — иначе мы повторили бы
     ошибку данных вместо того, чтобы её поймать;
  3) все сравнения выполняются с допуском 1e-7 (ТЗ), нарушения показываются
     в единицах соответствующего ограничения (шт, мм).

Запуск отдельно от решателя:
    python -m src.verify
    python -m src.verify --solution out/solution.csv --objective waste
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from .data_io import Instance, load_instance


@dataclass
class Check:
    name: str
    kind: str        # equality / inequality / bound / objective / identity
    violation: float # >0 означает нарушение; <=0 — запас
    tol: float
    unit: str
    ok: bool
    detail: str


def verify_solution(inst: Instance, x, objective_value=None,
                    objective: str = "waste", tol: float = C.TOL) -> dict:
    x = np.asarray(x, dtype=float)
    if x.shape != (inst.n_patterns,):
        raise ValueError(f"ожидается вектор длины {inst.n_patterns}, получено {x.shape}")

    checks = []

    def add(name, kind, violation, unit, detail, tolerance=None):
        t = tol if tolerance is None else tolerance
        checks.append(Check(name, kind, float(violation), float(t), unit,
                            bool(violation <= t), detail))

    # --- 0. конечность и неотрицательность переменных ---
    add("x_finite", "bound", 0.0 if np.isfinite(x).all() else np.inf, "шт",
        "все значения x конечны")
    add("x_nonnegative", "bound", -float(x.min()), "шт",
        f"min x = {x.min():.6g}; требование x >= 0")

    # --- 1. спрос: A^T x = d, пересчёт выпуска из целых штук ---
    produced = inst.A.T.astype(float) @ x
    for i in range(inst.n_orders):
        add(f"demand_{i}", "equality", abs(produced[i] - inst.d[i]), "шт",
            f"выпущено {produced[i]:.9f} из {inst.d[i]} шт "
            f"(деталь {inst.l[i]/1000:.2f} м)")

    # --- 2. наличие: sum_p x[t,p] <= s_t ---
    used = np.bincount(inst.pipe_type, weights=x, minlength=inst.n_types)
    for t in range(inst.n_types):
        add(f"stock_{t}", "inequality", used[t] - inst.stock[t], "шт",
            f"взято {used[t]:.9f} из {inst.stock[t]} шт "
            f"(труба {inst.L[t]/1000:.1f} м), остаток {inst.stock[t]-used[t]:.9f}")

    # --- 3. физическая допустимость шаблонов (целые мм) ---
    wgt = inst.l + C.KERF_MM
    cap = inst.L[inst.pipe_type] + C.KERF_MM
    add("pattern_capacity", "inequality",
        float(np.max(inst.A @ wgt - cap)), "мм",
        "sum (l_i+w)*a_i <= L+w для всех шаблонов (целая арифметика)")
    add("pattern_integrality", "bound",
        0.0 if np.equal(inst.A, np.round(inst.A)).all() else np.inf, "шт",
        "число деталей в шаблоне целое")

    # --- 4. пересчёт целевой функции из длин, а не из CSV ---
    waste_recomputed = inst.L[inst.pipe_type] - inst.A @ inst.l   # мм/труба
    if objective == "waste":
        c_recomputed = waste_recomputed.astype(float); unit = "мм"
    elif objective == "cost":
        c_recomputed = inst.price[inst.pipe_type].astype(float); unit = "руб"
    elif objective == "pipes":
        c_recomputed = np.ones(inst.n_patterns); unit = "шт"
    else:
        raise ValueError(objective)
    obj_recomputed = float(c_recomputed @ x)

    if objective_value is not None:
        # смешанный допуск: абсолютный 1e-7 плюс относительный 1e-7
        t_obj = tol * max(1.0, abs(obj_recomputed))
        add("objective_value", "objective",
            abs(obj_recomputed - float(objective_value)), unit,
            f"солвер {float(objective_value):.9f}, пересчёт {obj_recomputed:.9f}",
            tolerance=t_obj)

    # --- 5. балансовое тождество: отход = металл - детали ---
    metal_mm = float(inst.L[inst.pipe_type] @ x)
    parts_mm = float(inst.l @ inst.d)
    if objective == "waste":
        add("balance_identity", "identity",
            abs(metal_mm - parts_mm - obj_recomputed), "мм",
            f"металл {metal_mm/1000:.6f} м - детали {parts_mm/1000:.6f} м "
            f"= отход {obj_recomputed/1000:.6f} м",
            tolerance=tol * max(1.0, metal_mm))

    passed = all(c.ok for c in checks)
    metrics = {
        "objective_recomputed": obj_recomputed,
        "objective_unit": unit,
        "pipes_total": float(x.sum()),
        "metal_used_m": metal_mm / 1000.0,
        "parts_length_m": parts_mm / 1000.0,
        "waste_m": float(waste_recomputed @ x) / 1000.0,
        "waste_share_pct": 100.0 * float(waste_recomputed @ x) / metal_mm,
        "kerf_loss_m": float(C.KERF_MM * (inst.parts @ x - x.sum())) / 1000.0,
        "nonzero_vars": int((x > 1e-9).sum()),
        "max_demand_violation": float(np.max(np.abs(produced - inst.d))),
        "max_stock_violation": float(np.max(used - inst.stock)),
        "min_x": float(x.min()),
        "tol": tol,
        "passed": passed,
    }
    return {"checks": checks, "metrics": metrics, "passed": passed,
            "produced": produced, "used": used}


def checks_frame(report: dict) -> pd.DataFrame:
    return pd.DataFrame([asdict(c) for c in report["checks"]])


def save_report(report: dict, out_dir: Path = C.OUT_DIR) -> None:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    checks_frame(report).to_csv(out_dir / "verification.csv", index=False)
    payload = {"metrics": report["metrics"],
               "checks": [asdict(c) for c in report["checks"]]}
    (out_dir / "verification.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def print_report(report: dict) -> None:
    df = checks_frame(report)
    print(df[["name", "kind", "violation", "tol", "unit", "ok"]].to_string(index=False))
    m = report["metrics"]
    print(f"\nМакс. невязка спроса: {m['max_demand_violation']:.3e} шт")
    print(f"Макс. превышение склада: {m['max_stock_violation']:.3e} шт")
    print(f"Пересчитанная цель: {m['objective_recomputed']:.6f} {m['objective_unit']}")
    print(f"Отход: {m['waste_m']:.6f} м ({m['waste_share_pct']:.4f}% металла), "
          f"в т.ч. пропилы {m['kerf_loss_m']:.6f} м")
    print("ИТОГ:", "ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if report["passed"] else "ЕСТЬ НАРУШЕНИЯ")


def main() -> None:
    ap = argparse.ArgumentParser(description="Независимая проверка решения из CSV")
    ap.add_argument("--solution", default=str(C.OUT_DIR / "solution.csv"))
    ap.add_argument("--objective", choices=["waste", "cost", "pipes"], default="waste")
    ap.add_argument("--tol", type=float, default=C.TOL)
    args = ap.parse_args()

    inst = load_instance()
    sol = pd.read_csv(args.solution)
    if not {"pattern_id", "x_pipes"} <= set(sol.columns):
        raise ValueError("в CSV нужны колонки pattern_id и x_pipes")
    sol = sol.sort_values("pattern_id")
    if not np.array_equal(sol["pattern_id"].to_numpy(), np.arange(inst.n_patterns)):
        raise ValueError("набор pattern_id в CSV не совпадает с данными варианта")
    obj = None
    if "waste_total_mm" in sol.columns and args.objective == "waste":
        obj = float(sol["waste_total_mm"].sum())

    print(f"Проверка файла {args.solution} (объект солвера не используется)\n")
    rep = verify_solution(inst, sol["x_pipes"].to_numpy(float),
                          objective_value=obj, objective=args.objective, tol=args.tol)
    print_report(rep)
    save_report(rep)
    print(f"\nОтчёт проверки: {C.OUT_DIR / 'verification.csv'}")
    if not rep["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
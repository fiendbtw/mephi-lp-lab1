"""Точка входа: сборка и решение базового сценария.

    python -m src.run_lp
    python -m src.run_lp --algorithm ipm --presolve off
    python -m src.run_lp --objective cost
"""
import argparse

import numpy as np

from . import config as C
from .data_io import load_instance
from .model import build_model
from .solve import solve, explain_status


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР-1, вариант 19: ЛП-модель раскроя труб")
    ap.add_argument("--algorithm", choices=["simplex", "ipm"], default="simplex")
    ap.add_argument("--backend", choices=["highspy", "scipy"], default="highspy")
    ap.add_argument("--presolve", choices=["on", "off"], default="on")
    ap.add_argument("--objective", choices=["waste", "cost", "pipes"], default="waste")
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--no-cross-check", action="store_true")
    args = ap.parse_args()

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    inst = load_instance()
    model = build_model(inst, objective=args.objective)

    print(f"Вариант {C.VARIANT} | seed {C.SEED} | {C.STUDENT}, {C.GROUP}")
    print(f"Модель: {model.n} переменных, {model.m} строк "
          f"({inst.n_orders} равенств спроса + {inst.n_types} неравенств склада), "
          f"nnz = {model.A.nnz}")
    print(f"Цель: min {model.objective_name} [{model.objective_unit}]\n")

    log_path = C.OUT_DIR / f"highs_{args.objective}_{args.algorithm}.log"
    res = solve(model, algorithm=args.algorithm, backend=args.backend,
                log_path=log_path, time_limit=args.time_limit, presolve=args.presolve)

    print("\n" + "=" * 70)
    print(f"Статус: {res.status} ({res.status_text})")
    print("Толкование:", explain_status(res))
    if not res.ok:
        print("Решение не получено — таблицы и проверка не выполняются.")
        return

    print(f"Цель = {res.objective:.6f} {model.objective_unit}")
    if args.objective == "waste":
        print(f"     = {res.objective / 1000:.6f} м отхода")
    print(f"Итераций: {res.iterations} | время: {res.wall_time * 1000:.1f} мс "
          f"| солвер: {res.solver_version}")

    used = np.bincount(inst.pipe_type, weights=res.x, minlength=inst.n_types)
    print("\nТруб израсходовано по типам:")
    for t in range(inst.n_types):
        slack = inst.stock[t] - used[t]
        mark = "  <-- склад исчерпан" if abs(slack) < 1e-7 else ""
        print(f"  L={inst.L[t]/1000:5.1f} м: {used[t]:9.4f} из {inst.stock[t]:3d} "
              f"(остаток {slack:8.4f}){mark}")
    print(f"Всего труб: {res.x.sum():.4f} | металла израсходовано: "
          f"{(inst.L[inst.pipe_type] @ res.x) / 1000:.4f} м")
    nz = int((res.x > 1e-9).sum())
    print(f"Ненулевых переменных: {nz} из {model.n} "
          f"(остальные шаблоны не используются)")

    if not args.no_cross_check and args.backend == "highspy":
        alt = solve(model, algorithm=args.algorithm, backend="scipy")
        diff = abs(alt.objective - res.objective)
        print(f"\nКросс-проверка scipy.optimize.linprog: {alt.status}, "
              f"цель {alt.objective:.6f}, |разница| = {diff:.3e}")
        assert diff < 1e-6, "два интерфейса HiGHS дали разный оптимум"
    print(f"\nЛог солвера: {log_path}")


if __name__ == "__main__":
    main()
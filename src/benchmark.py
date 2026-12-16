"""Дополнительное задание ЛР-1 (п.1) + задание «со звёздочкой» №2:
сравнение симплекс-метода и метода внутренней точки на 10 задачах
растущей размерности.

    python -m src.benchmark
    python -m src.benchmark --repeats 5 --presolve off
    python -m src.benchmark --backend scipy

Семейство задач: тот же раскрой труб, но растёт ЧИСЛО ПОЗИЦИЙ ЗАКАЗА m = 3..12.
Длины берутся из фиксированной «лестницы» (вложенные множества), поэтому
множество шаблонов только расширяется и число столбцов растёт монотонно.
Склад строится от жадного плана -> каждая задача допустима по построению.
Модель собирается ТЕМ ЖЕ build_model, что и основная лабораторная.
"""
import argparse
import statistics
import time

import numpy as np
import pandas as pd

from . import config as C
from .data_io import Instance
from .greedy import greedy_reference_plan
from .model import build_model
from .patterns import build_pattern_table
from .solve import solve

ORDER_SCALES = tuple(range(3, 13))   # 10 задач: m = 3,4,...,12
BENCH_PRICE_PER_M = 210.0            # руб/м; на цель (отход) не влияет


def length_ladder() -> np.ndarray:
    """Фиксированная перестановка сетки длин. Первые m элементов = заказ задачи m."""
    grid = np.array(C.ORDER_LENGTH_GRID_MM, dtype=np.int64)
    return np.random.default_rng(C.SEED).choice(grid, size=len(grid), replace=False)


def demand_ladder() -> np.ndarray:
    return np.random.default_rng(C.SEED + 1).integers(
        C.DEMAND_MIN, C.DEMAND_MAX + 1, size=len(C.ORDER_LENGTH_GRID_MM))


def make_instance(m: int, ladder: np.ndarray, demands: np.ndarray) -> Instance:
    L = np.array(C.PIPE_LENGTHS_MM, dtype=np.int64)
    l = np.sort(ladder[:m]).astype(np.int64)
    d = demands[:m].astype(np.int64)
    if l.max() > L.min():
        raise RuntimeError("деталь не влезает в короткую трубу")

    pat = build_pattern_table(tuple(L), tuple(l), C.KERF_MM)
    if len(pat) > C.MAX_PATTERNS:
        raise RuntimeError(f"слишком много шаблонов: {len(pat)}")
    A = pat[[f"a_{i}" for i in range(m)]].to_numpy(np.int64)
    waste = pat["waste_mm"].to_numpy(np.int64)
    parts = pat["parts"].to_numpy(np.int64)
    ptype = pat["pipe_type"].to_numpy(np.int64)

    usage, plan = greedy_reference_plan(A, waste, parts, ptype, L, d)
    stock = np.maximum(usage, C.STOCK_FLOOR)
    x_ref = np.bincount(plan, minlength=len(pat)).astype(np.int64)
    if not np.array_equal(A.T @ x_ref, d):
        raise RuntimeError("жадный план не выполняет заказ — задача может быть несовместна")

    price = np.round(BENCH_PRICE_PER_M * L / 1000.0, 2)
    pipes = pd.DataFrame({"pipe_type": np.arange(len(L)), "length_mm": L,
                          "price_rub": price, "stock_qty": stock})
    orders = pd.DataFrame({"order_id": np.arange(m), "length_mm": l, "demand_qty": d})
    meta = {"seed": C.SEED, "variant": C.VARIANT, "bench_orders": m}
    return Instance(pipes, orders, pat, meta, L, price, stock, l, d,
                    A, waste, parts, ptype)


def independent_check(inst: Instance, x: np.ndarray, objective: float) -> dict:
    """NumPy-проверка без обращения к объекту солвера (ТЗ п.1.2.6)."""
    produced = inst.A.T.astype(float) @ x
    used = np.array([x[inst.pipe_type == t].sum() for t in range(inst.n_types)])
    waste_recalc = float((inst.L[inst.pipe_type] - inst.A @ inst.l) @ x)
    dv = float(np.max(np.abs(produced - inst.d)))
    sv = float(np.max(used - inst.stock))
    ov = abs(waste_recalc - objective)
    ok = (np.isfinite(x).all() and x.min() >= -C.TOL and dv <= C.TOL
          and sv <= C.TOL and ov <= 1e-6 * max(1.0, abs(objective)))
    return {"demand_viol": dv, "stock_viol": sv, "obj_diff": ov,
            "obj_recalc_mm": waste_recalc, "check_ok": bool(ok)}


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР-1: бенчмарк симплекс vs внутренней точки")
    ap.add_argument("--backend", choices=["highspy", "scipy"], default="highspy")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--presolve", choices=["on", "off"], default="on")
    ap.add_argument("--verbose-solver", action="store_true",
                    help="печатать лог HiGHS для всех задач, а не только для самой большой")
    args = ap.parse_args()
    if args.repeats < 1:
        raise SystemExit("repeats должен быть >= 1")

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    ladder, demands = length_ladder(), demand_ladder()
    print(f"Вариант {C.VARIANT} | seed {C.SEED} | задач: {len(ORDER_SCALES)} | "
          f"повторов: {args.repeats} | presolve: {args.presolve} | backend: {args.backend}")
    print("Семейство: раскрой труб, растёт число позиций заказа m = 3..12")
    print("Лестница длин (мм), первые 12:", ladder[:12].tolist(), "\n")

    rows, runs = [], []
    for k, m in enumerate(ORDER_SCALES, start=1):
        t_build = time.perf_counter()
        inst = make_instance(m, ladder, demands)
        model = build_model(inst)
        build_s = time.perf_counter() - t_build

        entry = {"task": k, "orders": m, "rows": model.m, "cols": model.n,
                 "nnz": int(model.A.nnz), "build_s": build_s}
        objs = {}
        for algo in ("simplex", "ipm"):
            times, iters = [], []
            for rep in range(1, args.repeats + 1):
                console = args.verbose_solver or (k == len(ORDER_SCALES) and rep == 1)
                log = C.OUT_DIR / f"bench_{k:02d}_{algo}.log"
                res = solve(model, algorithm=algo, backend=args.backend,
                            log_path=log, presolve=args.presolve,
                            threads=1, console=console)
                if not res.ok:
                    raise RuntimeError(f"задача {k}, {algo}: статус {res.status}")
                chk = independent_check(inst, res.x, res.objective)
                if not chk["check_ok"]:
                    raise RuntimeError(f"задача {k}, {algo}: независимая проверка не пройдена")
                times.append(res.wall_time * 1000.0)
                iters.append(res.iterations)
                runs.append({"task": k, "orders": m, "cols": model.n, "algorithm": algo,
                             "repeat": rep, "time_ms": res.wall_time * 1000.0,
                             "iterations": res.iterations, "objective_mm": res.objective,
                             "demand_viol": chk["demand_viol"],
                             "stock_viol": chk["stock_viol"],
                             "obj_diff": chk["obj_diff"]})
            med = statistics.median(times)
            entry[f"{algo}_time_ms"] = med
            entry[f"{algo}_time_min_ms"] = min(times)
            entry[f"{algo}_time_max_ms"] = max(times)
            entry[f"{algo}_iterations"] = iters[0]
            entry[f"{algo}_ms_per_iter"] = med / max(1, iters[0])
            entry[f"{algo}_objective_mm"] = res.objective
            entry[f"{algo}_check_ok"] = chk["check_ok"]
            objs[algo] = res.objective

        gap = abs(objs["simplex"] - objs["ipm"])
        if gap > 1e-6 * max(1.0, abs(objs["simplex"])):
            raise RuntimeError(f"задача {k}: алгоритмы дали разные оптимумы, разница {gap:.3e}")
        entry["objective_gap_mm"] = gap
        entry["speedup_ipm_over_simplex"] = entry["simplex_time_ms"] / max(1e-9, entry["ipm_time_ms"])
        rows.append(entry)
        print(f"задача {k:2d} | m={m:2d} | строк {model.m:2d} | столбцов {model.n:5d} | "
              f"nnz {model.A.nnz:6d} | симплекс {entry['simplex_time_ms']:7.2f} мс / "
              f"{entry['simplex_iterations']:3d} ит | IPM {entry['ipm_time_ms']:7.2f} мс / "
              f"{entry['ipm_iterations']:3d} ит | зазор {gap:.2e}")

    df = pd.DataFrame(rows)
    df.to_csv(C.OUT_DIR / "benchmark.csv", index=False)
    pd.DataFrame(runs).to_csv(C.OUT_DIR / "benchmark_runs.csv", index=False)

    print("\n=== СВОДКА (медиана по повторам) ===")
    print(df[["task", "orders", "rows", "cols", "simplex_time_ms", "ipm_time_ms",
              "simplex_iterations", "ipm_iterations", "objective_gap_mm"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    first, last = df.iloc[0], df.iloc[-1]
    print("\n=== ВЫВОДЫ ===")
    print(f"Размер вырос: столбцы {int(first.cols)} -> {int(last.cols)} "
          f"(x{last.cols/first.cols:.1f}), строки {int(first.rows)} -> {int(last.rows)}")
    print(f"Итерации симплекса: {int(first.simplex_iterations)} -> {int(last.simplex_iterations)}; "
          f"IPM: {int(first.ipm_iterations)} -> {int(last.ipm_iterations)}")
    print(f"Время симплекса: {first.simplex_time_ms:.2f} -> {last.simplex_time_ms:.2f} мс; "
          f"IPM: {first.ipm_time_ms:.2f} -> {last.ipm_time_ms:.2f} мс")
    faster = "симплекс" if df.simplex_time_ms.sum() < df.ipm_time_ms.sum() else "IPM"
    print(f"Суммарно быстрее: {faster} "
          f"({df.simplex_time_ms.sum():.1f} мс против {df.ipm_time_ms.sum():.1f} мс)")
    print("Число итераций IPM почти не растёт с размером — это его характерное свойство;")
    print("но цена одной итерации растёт, поэтому на 'узких' задачах (мало строк, много")
    print("столбцов) двойственный симплекс выигрывает по времени.")
    print(f"Максимальный зазор целей между алгоритмами: {df.objective_gap_mm.max():.3e} мм")
    print("Все решения прошли независимую NumPy-проверку.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        ax[0].plot(df.cols, df.simplex_time_ms, "o-", label="двойственный симплекс")
        ax[0].plot(df.cols, df.ipm_time_ms, "s-", label="внутренняя точка (IPM)")
        ax[0].set_xscale("log"); ax[0].set_yscale("log")
        ax[0].set_xlabel("число столбцов (шаблонов)"); ax[0].set_ylabel("время, мс")
        ax[0].set_title("Время решения"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
        ax[1].plot(df.cols, df.simplex_iterations, "o-", label="симплекс")
        ax[1].plot(df.cols, df.ipm_iterations, "s-", label="IPM")
        ax[1].set_xscale("log")
        ax[1].set_xlabel("число столбцов"); ax[1].set_ylabel("итераций")
        ax[1].set_title("Итерации"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
        ax[2].plot(df.cols, df.simplex_ms_per_iter, "o-", label="симплекс")
        ax[2].plot(df.cols, df.ipm_ms_per_iter, "s-", label="IPM")
        ax[2].set_xscale("log")
        ax[2].set_xlabel("число столбцов"); ax[2].set_ylabel("мс на итерацию")
        ax[2].set_title("Цена одной итерации"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
        fig.suptitle(f"ЛР-1, вариант {C.VARIANT}: симплекс против внутренней точки "
                     f"(presolve {args.presolve}, медиана {args.repeats} прогонов)")
        fig.tight_layout()
        fig.savefig(C.OUT_DIR / "benchmark.png", dpi=150)
        print(f"\nГрафик: {C.OUT_DIR / 'benchmark.png'}")
    except Exception as exc:
        print("график не построен:", exc)

    print(f"Таблицы: {C.OUT_DIR / 'benchmark.csv'}, benchmark_runs.csv")


if __name__ == "__main__":
    main()
"""Предметное представление решения + независимая проверка (ЛР-1, эксперименты 1, 2, 6).

    python -m src.report_solution
    python -m src.report_solution --algorithm ipm
    python -m src.report_solution --objective cost

Пишет: out/solution.csv (полный вектор), out/solution_active.csv (ненулевые),
       out/solution_by_order.csv, out/solution_by_type.csv,
       out/cutting_patterns.png, out/verification.csv, out/verification.json
"""
import argparse

import numpy as np
import pandas as pd

from . import config as C
from .data_io import load_instance
from .model import build_model
from .solve import solve, explain_status
from .verify import verify_solution, save_report, print_report

ACTIVE = 1e-9


def composition(inst, p) -> str:
    """Текстовый состав шаблона: '2x2.85 + 1x3.25'."""
    terms = [f"{inst.A[p, i]}x{inst.l[i]/1000:.2f}"
             for i in range(inst.n_orders) if inst.A[p, i] > 0]
    return " + ".join(terms)


def ascii_bar(inst, p, scale_mm_per_char: int = 200) -> str:
    """Схема одной трубы: цифры = номера заказов, '|' = пропил, '.' = обрезок."""
    segs = []
    for i in range(inst.n_orders):
        for _ in range(int(inst.A[p, i])):
            n = max(1, int(round(inst.l[i] / scale_mm_per_char)))
            segs.append(str(i) * n)
    body = "|".join(segs)
    trim = int(inst.patterns.iloc[p]["trim_mm"])
    tail = "." * max(0, int(round(trim / scale_mm_per_char)))
    return "[" + body + ("|" + tail if tail else "") + "]"


def draw_patterns(inst, active: pd.DataFrame, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(figsize=(11, 0.75 * len(active) + 2.0))
    for row, (_, r) in enumerate(active.iterrows()):
        p = int(r["pattern_id"])
        left = 0.0
        for i in range(inst.n_orders):
            for _ in range(int(inst.A[p, i])):
                length = inst.l[i] / 1000.0
                ax.barh(row, length, left=left, height=0.6,
                        color=colors[i % 10], edgecolor="black", linewidth=0.6)
                ax.text(left + length / 2, row, f"{i}", ha="center", va="center",
                        fontsize=8, color="white", fontweight="bold")
                left += length
        L = inst.L[int(r["pipe_type"])] / 1000.0
        ax.barh(row, L - left, left=left, height=0.6, color="0.85",
                hatch="///", edgecolor="black", linewidth=0.6)
        ax.text(L + 0.15, row, f"x = {r['x_pipes']:.4f} труб", va="center", fontsize=9)
    ax.set_yticks(range(len(active)))
    ax.set_yticklabels([f"шаблон {int(r['pattern_id'])}\nтруба {inst.L[int(r['pipe_type'])]/1000:.0f} м"
                        for _, r in active.iterrows()], fontsize=8)
    ax.set_xlabel("длина, м")
    ax.set_xlim(0, 15.5)
    ax.invert_yaxis()
    ax.set_title(f"Вариант {C.VARIANT}: шаблоны резки в оптимальном плане\n"
                 "цифра = номер заказа, штриховка = обрезок; "
                 "пропилы 5 мм учтены в отходе (на масштабе не видны)", fontsize=10)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Таблица решения в предметных терминах")
    ap.add_argument("--algorithm", choices=["simplex", "ipm"], default="simplex")
    ap.add_argument("--backend", choices=["highspy", "scipy"], default="highspy")
    ap.add_argument("--objective", choices=["waste", "cost", "pipes"], default="waste")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    inst = load_instance()
    model = build_model(inst, objective=args.objective)
    res = solve(model, algorithm=args.algorithm, backend=args.backend,
                log_path=C.OUT_DIR / f"highs_{args.objective}_{args.algorithm}.log")
    print(f"Статус: {res.status} — {explain_status(res)}")
    if not res.ok:
        return
    x = res.x

    # ---------- 1. полный вектор решения в CSV ----------
    sol = inst.patterns.copy()
    sol["pipe_length_m"] = inst.L[inst.pipe_type] / 1000.0
    sol["x_pipes"] = x
    sol["waste_total_mm"] = inst.waste_mm * x
    sol.to_csv(C.OUT_DIR / "solution.csv", index=False)

    nz = np.where(x > ACTIVE)[0]
    active = pd.DataFrame({
        "pattern_id": nz,
        "pipe_type": inst.pipe_type[nz],
        "pipe_length_m": inst.L[inst.pipe_type[nz]] / 1000.0,
        "composition": [composition(inst, p) for p in nz],
        "parts_per_pipe": inst.parts[nz],
        "waste_per_pipe_mm": inst.waste_mm[nz],
        "x_pipes": x[nz],
        "waste_total_mm": inst.waste_mm[nz] * x[nz],
    })
    active.to_csv(C.OUT_DIR / "solution_active.csv", index=False)

    print(f"\n=== ПЛАН РЕЗКИ ({len(nz)} шаблонов из {inst.n_patterns}) ===")
    print(active.to_string(index=False))
    print("\nСхемы резки (1 символ ~ 200 мм, цифра = номер заказа, '.' = обрезок):")
    for _, r in active.iterrows():
        p = int(r["pattern_id"])
        print(f"  #{p:3d} {ascii_bar(inst, p)}  x {r['x_pipes']:.4f}")

    # ---------- 2. выполнение заказа ----------
    produced = inst.A.T.astype(float) @ x
    by_order = pd.DataFrame({
        "order_id": np.arange(inst.n_orders),
        "length_m": inst.l / 1000.0,
        "demand_qty": inst.d,
        "produced_qty": produced,
        "difference": produced - inst.d,
    })
    by_order.to_csv(C.OUT_DIR / "solution_by_order.csv", index=False)
    print("\n=== ВЫПОЛНЕНИЕ ЗАКАЗА ===")
    print(by_order.to_string(index=False))

    # ---------- 3. расход склада ----------
    used = np.bincount(inst.pipe_type, weights=x, minlength=inst.n_types)
    by_type = pd.DataFrame({
        "pipe_type": np.arange(inst.n_types),
        "length_m": inst.L / 1000.0,
        "stock_qty": inst.stock,
        "used_qty": used,
        "free_qty": inst.stock - used,
        "active": np.abs(inst.stock - used) <= 1e-7,
    })
    by_type.to_csv(C.OUT_DIR / "solution_by_type.csv", index=False)
    print("\n=== РАСХОД СКЛАДА ===")
    print(by_type.to_string(index=False))

    metal_m = float(inst.L[inst.pipe_type] @ x) / 1000.0
    print(f"\nВсего труб: {x.sum():.6f} | металл: {metal_m:.6f} м | "
          f"детали: {float(inst.l @ inst.d)/1000:.6f} м | "
          f"отход: {float(inst.waste_mm @ x)/1000:.6f} м "
          f"({100*float(inst.waste_mm @ x)/1000/metal_m:.4f}%)")

    # ---------- 4. НЕЗАВИСИМАЯ ПРОВЕРКА ----------
    print("\n=== НЕЗАВИСИМАЯ ПРОВЕРКА (NumPy, допуск 1e-7) ===")
    rep = verify_solution(inst, x, objective_value=res.objective, objective=args.objective)
    print_report(rep)
    save_report(rep)
    if not rep["passed"]:
        raise SystemExit("Проверка не пройдена — решение нельзя использовать в отчёте")

    # ---------- 5. почему остальные переменные нулевые (данные солвера) ----------
    rc = res.col_dual
    zero = np.where(x <= ACTIVE)[0]
    print("\n=== ПОЧЕМУ ОСТАЛЬНЫЕ ШАБЛОНЫ НЕ ИСПОЛЬЗУЮТСЯ ===")
    print(f"Нулевых переменных: {len(zero)} из {inst.n_patterns}")
    print(f"Приведённая стоимость (reduced cost) нулевых шаблонов: "
          f"min {rc[zero].min():.4f} мм, max {rc[zero].max():.4f} мм")
    print(f"Максимальная |rc| среди используемых шаблонов: {np.abs(rc[nz]).max():.3e} "
          f"(условие дополняющей нежёсткости)")
    alt = int((np.abs(rc[zero]) < 1e-9).sum())
    print(f"Нулевых шаблонов с rc = 0: {alt} "
          f"{'-> есть альтернативные оптимумы' if alt else '-> оптимум по базису единственный'}")
    worst = int(np.argmax(rc))
    print(f"Худший шаблон #{worst}: {composition(inst, worst)}, "
          f"отход {inst.waste_mm[worst]} мм, rc = {rc[worst]:.4f} мм "
          f"(на столько мм вырос бы отход при принудительном использовании)")

    if not args.no_figure:
        fig_path = C.OUT_DIR / "cutting_patterns.png"
        draw_patterns(inst, active, fig_path)
        print(f"\nСхема резки: {fig_path}")
    print(f"Таблицы: {C.OUT_DIR / 'solution.csv'}, solution_active.csv, "
          f"solution_by_order.csv, solution_by_type.csv")


if __name__ == "__main__":
    main()
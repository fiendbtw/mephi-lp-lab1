"""Задание «со звёздочкой» № 3: диагностика несовместности (эластичный фильтр).

    python -m src.elastic
    python -m src.elastic --penalty-mult 0.9    # демонстрация точки безразличия
    python -m src.elastic --algorithm ipm

Фаза 1: min суммарное взвешенное нарушение ограничений (задача всегда допустима).
Фаза 2: применяем найденный ремонт к правым частям и минимизируем отход.

Диагностика конфликта — ДВА РАЗНЫХ инструмента, их нельзя смешивать:
  * носитель эластичного решения показывает, где ДЕШЕВЛЕ ослабить ограничения
    (используется только как эвристика порядка удаления строк);
  * deletion filter, стартующий с ПОЛНОЙ несовместной системы, даёт IIS —
    неприводимое несовместное подмножество. Инвариант: текущий набор всегда
    несовместен; оба свойства IIS проверяются в конце.

Моделирующее допущение: неустойка за непоставленную деталь считается по СРЕДНЕЙ
цене метра труб (pbar), а не по цене конкретного типоразмера — деталь не привязана
к трубе заранее. Это осознанное упрощение, оно вынесено в раздел «допущения» отчёта.
"""
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from . import config as C
from .data_io import load_instance, Instance
from .model import build_model, LPModel
from .solve import solve
from .scenarios import make_scenarios

PENALTY_MULT = 3.0      # неустойка за непоставленную деталь, в стоимостях её металла
ELASTIC_EPS = 1e-7      # порог «резинка ненулевая»


@dataclass
class Weights:
    name: str
    unit: str
    short: np.ndarray   # (6,) штраф за недопоставку детали
    over: np.ndarray    # (6,) штраф за перепроизводство
    buy: np.ndarray     # (5,) цена докупки трубы


def make_weights(inst: Instance, scheme: str, penalty_mult: float) -> Weights:
    ppm = inst.price / (inst.L / 1000.0)          # руб/м по каждому типоразмеру
    pbar = float(ppm.mean())
    metal_value = pbar * inst.l / 1000.0          # руб за металл одной детали
    if scheme == "units":
        return Weights("units", "шт", np.ones(inst.n_orders),
                       np.ones(inst.n_orders), np.ones(inst.n_types))
    if scheme == "metal":
        return Weights("metal", "мм", inst.l.astype(float),
                       inst.l.astype(float), inst.L.astype(float))
    if scheme == "money":
        return Weights("money", "руб", penalty_mult * metal_value,
                       metal_value, inst.price.astype(float))
    raise ValueError(f"неизвестная схема весов: {scheme}")


def build_elastic_model(inst: Instance, demand, stock, w: Weights,
                        elastic=None) -> LPModel:
    """Столбцы: x (909) | short (6) | over (6) | buy (5). Строки те же 11."""
    d = np.asarray(demand, float)
    s = np.asarray(stock, float)
    n, ni, nt = inst.n_patterns, inst.n_orders, inst.n_types
    if elastic is None:
        elastic = np.ones(ni + nt, dtype=bool)
    elastic = np.asarray(elastic, dtype=bool)

    D = sparse.csr_matrix(inst.A.T.astype(float))
    S = sparse.csr_matrix((np.ones(n), (inst.pipe_type, np.arange(n))),
                          shape=(nt, n))
    Ii = sparse.eye(ni, format="csr")
    It = sparse.eye(nt, format="csr")
    Zit = sparse.csr_matrix((ni, nt))
    Zti = sparse.csr_matrix((nt, ni))

    # produced + short - over = d ;  used - buy <= s
    top = sparse.hstack([D, Ii, -Ii, Zit], format="csr")
    bot = sparse.hstack([S, Zti, Zti, -It], format="csr")
    A = sparse.vstack([top, bot], format="csc")

    c = np.concatenate([np.zeros(n), w.short, w.over, w.buy])
    rl = np.concatenate([d, np.full(nt, -np.inf)])
    ru = np.concatenate([d, s])
    cl = np.zeros(n + 2 * ni + nt)
    cu = np.full(n + 2 * ni + nt, np.inf)

    # жёсткие строки: их резинки зафиксированы в нуле
    for i in range(ni):
        if not elastic[i]:
            cu[n + i] = 0.0
            cu[n + ni + i] = 0.0
    for t in range(nt):
        if not elastic[ni + t]:
            cu[n + 2 * ni + t] = 0.0

    rn = ([f"demand_{i}" for i in range(ni)] + [f"stock_{t}" for t in range(nt)])
    cn = ([f"x_{p}" for p in range(n)] + [f"short_{i}" for i in range(ni)]
          + [f"over_{i}" for i in range(ni)] + [f"buy_{t}" for t in range(nt)])
    return LPModel(c, A, rl, ru, rn, cn,
                   f"суммарное нарушение ({w.name})", w.unit,
                   col_lower=cl, col_upper=cu)


def unpack(inst: Instance, v: np.ndarray):
    n, ni = inst.n_patterns, inst.n_orders
    return (v[:n], v[n:n + ni], v[n + ni:n + 2 * ni], v[n + 2 * ni:])


def repair_cost_rub(inst: Instance, short, buy, penalty_mult: float) -> float:
    """Денежная стоимость ремонта — считается одинаково для любой схемы весов."""
    pbar = float((inst.price / (inst.L / 1000.0)).mean())
    return float(inst.price @ buy + penalty_mult * pbar * (inst.l / 1000.0) @ short)


def subset_feasible(inst: Instance, demand, stock, keep_rows, algorithm) -> bool:
    """Совместна ли подсистема из выбранных строк?

    При c = 0 цель ограничена нулём, поэтому возможны ровно два исхода:
    optimal (совместна) или infeasible (несовместна). Любой другой статус —
    сбой солвера, и выдавать его за «несовместно» НЕЛЬЗЯ: вывод об IIS
    стал бы недостоверным.
    """
    full = build_model(inst, demand=demand, stock=stock)
    idx = np.where(np.asarray(keep_rows, dtype=bool))[0]
    if idx.size == 0:
        return True          # пустая подсистема совместна: x = 0
    A = full.A.tocsr()[idx].tocsc()
    sub = LPModel(np.zeros(full.n), A, full.row_lower[idx], full.row_upper[idx],
                  [full.row_names[k] for k in idx], full.col_names,
                  "проверка совместности", "—")
    r = solve(sub, algorithm=algorithm, backend="scipy")
    if r.status == "optimal":
        return True
    if r.status == "infeasible":
        return False
    raise RuntimeError(
        f"неожиданный статус при проверке совместности: {r.status} "
        f"({r.status_text}); вывод об IIS был бы недостоверным")


def elastic_candidates(inst, demand, stock, w, algorithm):
    """Эластичная фаза даёт ПРИОРИТЕТ удаления строк, а не готовый IIS.

    Носитель эластичного решения показывает, где ДЕШЕВЛЕ ослабить ограничения,
    а не какие строки КОНФЛИКТУЮТ. Поэтому результат используется только как
    эвристика порядка; корректность обеспечивает deletion filter, стартующий
    с полной несовместной системы.
    """
    res = solve(build_elastic_model(inst, demand, stock, w),
                algorithm=algorithm, backend="scipy")
    if not res.ok:
        raise RuntimeError(f"эластичная задача должна быть допустима: {res.status}")
    _, short, over, buy = unpack(inst, res.x)
    e = np.concatenate([short + over, buy])
    names = ([f"demand_{i}" for i in range(inst.n_orders)]
             + [f"stock_{t}" for t in range(inst.n_types)])
    hist = pd.DataFrame({"row": names, "elastic_value": e,
                         "positive": e > ELASTIC_EPS})
    # эвристика Чиннека: сначала пробуем удалить строки с нулевой резинкой
    order = np.argsort(-(e <= ELASTIC_EPS).astype(int), kind="stable")
    return [int(k) for k in order], hist, float(res.objective)


def deletion_filter(inst, demand, stock, order, algorithm):
    """Приводим ПОЛНУЮ несовместную систему к IIS.

    Инвариант: текущий набор всегда несовместен. Строку удаляем навсегда,
    только если без неё система остаётся несовместной. В конце проверяем
    оба свойства IIS: несовместность и неприводимость.
    """
    ni, nt = inst.n_orders, inst.n_types
    names = ([f"demand_{i}" for i in range(ni)] + [f"stock_{t}" for t in range(nt)])

    def mask_of(rows):
        m = np.zeros(ni + nt, dtype=bool)
        m[list(rows)] = True
        return m

    if subset_feasible(inst, demand, stock, mask_of(range(ni + nt)), algorithm):
        raise RuntimeError("deletion filter вызван на совместной системе")

    cand = list(order)
    log = []
    for k in list(cand):
        trial = [j for j in cand if j != k]
        without_k_infeasible = not subset_feasible(
            inst, demand, stock, mask_of(trial), algorithm)
        log.append({"row": names[k],
                    "removed_permanently": bool(without_k_infeasible),
                    "rows_left": len(trial) if without_k_infeasible else len(cand)})
        if without_k_infeasible:
            cand.remove(k)

    # --- инварианты IIS (raise, а не assert: работает и при python -O) ---
    if subset_feasible(inst, demand, stock, mask_of(cand), algorithm):
        raise RuntimeError("IIS обязан быть несовместным")
    for k in cand:
        trial = [j for j in cand if j != k]
        if not subset_feasible(inst, demand, stock, mask_of(trial), algorithm):
            raise RuntimeError(
                f"IIS неприводим: удаление {names[k]} должно давать совместность")
    return cand, pd.DataFrame(log)


def analyze(inst: Instance, sc, penalty_mult: float, algorithm: str):
    d, s = sc.demand, sc.stock
    ni, nt = inst.n_orders, inst.n_types
    need = float(inst.l @ d) / 1000.0
    have = float(inst.L @ s) / 1000.0
    parts = float(d.sum())
    max_parts = int(inst.parts.max())
    min_waste_m = float(inst.waste_mm.min()) / 1000.0
    n_min = parts / max_parts
    extra_lb = need + min_waste_m * n_min - have
    # для ОТМЕНЫ граница слабее: снятие деталей уменьшает и число труб
    coef = min_waste_m / max_parts / (float(inst.l.min()) / 1000.0)
    cancel_lb = extra_lb / (1.0 + coef)

    print("=" * 78)
    print(f"{sc.name} — {sc.title}")
    print(f"  металла: склад {have:.3f} м, заказ {need:.3f} м, дефицит {need-have:.3f} м")
    print(f"  СТРОГАЯ ГРАНИЦА: деталей {parts:.0f} шт, макс {max_parts} шт/трубу, "
          f"мин отход {min_waste_m*1000:.0f} мм/трубу")
    print(f"    => труб >= {n_min:.3f}, отход >= {min_waste_m*n_min:.3f} м")
    print(f"    => граница для ДОКУПКИ >= {extra_lb:.3f} м, "
          f"для ОТМЕНЫ >= {cancel_lb:.3f} м (дефицита по длине НЕДОСТАТОЧНО)")

    rows, plans = [], []
    for scheme in ("units", "metal", "money"):
        w = make_weights(inst, scheme, penalty_mult)
        model = build_elastic_model(inst, d, s, w)
        log = C.OUT_DIR / f"highs_elastic_{sc.name}_{scheme}.log"
        res = solve(model, algorithm=algorithm, backend="highspy", log_path=log)
        if not res.ok:
            raise RuntimeError(f"{scheme}: {res.status}")
        _, short, over, buy = unpack(inst, res.x)
        cost = repair_cost_rub(inst, short, buy, penalty_mult)

        # --- фаза 2: ремонт применён, минимизируем отход ---
        d2, s2 = d - short + over, s + buy
        p2 = solve(build_model(inst, demand=d2, stock=s2),
                   algorithm=algorithm, backend="scipy")
        if not p2.ok:
            raise RuntimeError("фаза 2 не решилась — ремонт не восстановил допустимость")

        # --- независимые проверки (объект солвера не используется) ---
        produced = inst.A.T @ p2.x
        used = np.array([p2.x[inst.pipe_type == t].sum() for t in range(nt)])
        viol_d = float(np.max(np.abs(produced - d2)))
        viol_s = float(np.max(used - s2))
        if viol_d > C.TOL or viol_s > C.TOL:
            raise RuntimeError("план после ремонта недопустим")
        if float(np.max(over)) > ELASTIC_EPS:
            raise RuntimeError("перепроизводство в оптимуме ненулевое — модель ошибок")

        # отход ПЕРЕСЧИТЫВАЕМ из длин в целых мм, а не берём из цели солвера
        buy_m = float(inst.L @ buy) / 1000.0
        short_m = float(inst.l @ short) / 1000.0
        over_m = float(inst.l @ over) / 1000.0
        waste_recalc_mm = float((inst.L[inst.pipe_type] - inst.A @ inst.l) @ p2.x)
        waste_m = waste_recalc_mm / 1000.0
        if abs(waste_recalc_mm - p2.objective) > 1e-6 * max(1.0, abs(p2.objective)):
            raise RuntimeError("пересчёт отхода не совпал с целью солвера")

        # баланс металла: остаток не может быть отрицательным
        metal_left = have + buy_m - (need - short_m + over_m) - waste_m
        if metal_left < -1e-6:
            raise RuntimeError("отрицательный остаток металла — нарушен баланс")

        rows.append({"scenario": sc.name, "scheme": scheme, "unit": w.unit,
                     "elastic_objective": res.objective,
                     "repair_cost_rub": cost,
                     "short_parts": float(short.sum()),
                     "short_length_m": short_m,
                     "buy_pipes": float(buy.sum()),
                     "buy_length_m": buy_m,
                     "over_parts": float(over.sum()),
                     "phase2_waste_m": waste_m,
                     "phase2_pipes": float(p2.x.sum()),
                     "metal_left_m": metal_left,
                     "check_demand": viol_d, "check_stock": viol_s})
        print(f"\n  [{scheme}] цель = {res.objective:.4f} {w.unit} | "
              f"стоимость ремонта = {cost:.2f} руб")
        print(f"    снять с заказа: {short.sum():.4f} шт ({short_m:.3f} м) | "
              f"докупить: {buy.sum():.4f} шт ({buy_m:.3f} м) | "
              f"перепроизводство {over.sum():.2e}")
        print("    недопоставка по позициям: "
              + ", ".join(f"{inst.l[i]/1000:g} м: {short[i]:.3f}" for i in range(ni)))
        print("    докупка по типам:        "
              + ", ".join(f"{inst.L[t]/1000:g} м: {buy[t]:.3f}" for t in range(nt)))
        print(f"    фаза 2: отход {waste_m:.6f} м, труб {p2.x.sum():.4f}, "
              f"остаток металла {metal_left:.2e} м (проверки пройдены)")
        if scheme == "metal":
            print(f"    связь с сертификатом: цель - дефицит = "
                  f"{res.objective - (need-have)*1000:.4f} мм "
                  f"= неизбежный отход (остаток металла = {metal_left:.1e} м)")
        for p in np.where(p2.x > 1e-9)[0]:
            plans.append({"scenario": sc.name, "scheme": scheme,
                          "pattern_id": int(p), "pipe_type": int(inst.pipe_type[p]),
                          "x_pipes": p2.x[p],
                          "waste_per_pipe_mm": int(inst.waste_mm[p])})

    # --- что дешевле: докупить или снять часть заказа (в рублях) ---
    w_money = make_weights(inst, "money", penalty_mult)
    only_buy = np.concatenate([np.zeros(ni, bool), np.ones(nt, bool)])
    only_short = np.concatenate([np.ones(ni, bool), np.zeros(nt, bool)])
    rb = solve(build_elastic_model(inst, d, s, w_money, only_buy),
               algorithm=algorithm, backend="scipy")
    rs = solve(build_elastic_model(inst, d, s, w_money, only_short),
               algorithm=algorithm, backend="scipy")
    if not rb.ok or not rs.ok:
        raise RuntimeError("эластичные подзадачи должны быть допустимы")
    _, _, _, bb = unpack(inst, rb.x)
    _, ss, _, _ = unpack(inst, rs.x)
    cost_buy = float(inst.price @ bb)
    cost_short = repair_cost_rub(inst, ss, np.zeros(nt), penalty_mult)

    # контрольное решение при k = 1: стоимость отмены обязана быть линейна по k
    w1 = make_weights(inst, "money", 1.0)
    r1 = solve(build_elastic_model(inst, d, s, w1, only_short),
               algorithm=algorithm, backend="scipy")
    if not r1.ok:
        raise RuntimeError("контрольная задача при k=1 не решена")
    _, s1, _, _ = unpack(inst, r1.x)
    cost_short_k1 = repair_cost_rub(inst, s1, np.zeros(nt), 1.0)
    if abs(cost_short_k1 * penalty_mult - cost_short) > 1e-6 * max(1.0, cost_short):
        raise RuntimeError("стоимость отмены должна быть линейна по k — проверь веса")
    breakeven = cost_buy / cost_short_k1 if cost_short_k1 > 0 else np.nan

    print("\n  === ЧТО ДЕШЕВЛЕ (только один вид вмешательства) ===")
    print(f"    только докупка: {bb.sum():.4f} труб ({float(inst.L@bb)/1000:.3f} м) "
          f"= {cost_buy:.2f} руб")
    print(f"    только отмена:  {ss.sum():.4f} деталей "
          f"({float(inst.l@ss)/1000:.3f} м) = {cost_short:.2f} руб при k={penalty_mult:g}")
    print(f"    линейность по k подтверждена: {cost_short_k1:.4f} * {penalty_mult:g} "
          f"= {cost_short_k1*penalty_mult:.4f} руб")
    print(f"    точка безразличия: k* = {breakeven:.4f} "
          f"(при неустойке ниже {breakeven:.3f} стоимости металла выгоднее отменять)")
    print(f"    ВЫВОД: {'докупать трубы' if cost_buy < cost_short else 'отменять часть заказа'}"
          f" дешевле в {max(cost_buy,cost_short)/max(1e-9,min(cost_buy,cost_short)):.2f} раза")

    comp = pd.DataFrame([
        {"scenario": sc.name, "option": "buy_only", "pipes": float(bb.sum()),
         "parts_cancelled": 0.0, "cost_rub": cost_buy},
        {"scenario": sc.name, "option": "cancel_only", "pipes": 0.0,
         "parts_cancelled": float(ss.sum()), "cost_rub": cost_short},
        {"scenario": sc.name, "option": "breakeven_penalty_mult", "pipes": np.nan,
         "parts_cancelled": np.nan, "cost_rub": breakeven}])

    # --- диагностика: эластичный приоритет + deletion filter до IIS ---
    w_u = make_weights(inst, "units", penalty_mult)
    order, hist, obj_e = elastic_candidates(inst, d, s, w_u, algorithm)
    print(f"\n  === ЭЛАСТИЧНАЯ ФАЗА (цель {obj_e:.4f} {w_u.unit}) ===")
    print("  Носитель решения = где дешевле ослабить, а НЕ какие строки конфликтуют")
    print(hist.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    iis, dlog = deletion_filter(inst, d, s, order, algorithm)
    names = [f"demand_{k}" if k < ni else f"stock_{k-ni}" for k in iis]
    print(f"\n  === DELETION FILTER (старт с полной системы, {ni+nt} строк) ===")
    print(dlog.to_string(index=False))
    print(f"  IIS ({len(iis)} строк): {', '.join(names)}")
    print("  Инварианты проверены: набор несовместен и неприводим")

    return rows, plans, comp, hist, dlog, names


def main() -> None:
    ap = argparse.ArgumentParser(description="ЛР-1: эластичный фильтр (звёздочка 3)")
    ap.add_argument("--algorithm", choices=["simplex", "ipm"], default="simplex")
    ap.add_argument("--penalty-mult", type=float, default=PENALTY_MULT)
    args = ap.parse_args()
    if args.penalty_mult <= 0:
        raise SystemExit("penalty-mult должен быть > 0: иначе веса вырождаются")

    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    inst = load_instance()
    print(f"Вариант {C.VARIANT} | seed {C.SEED} | неустойка k = {args.penalty_mult:g}")

    bad = []
    for sc in make_scenarios(inst):
        r = solve(build_model(inst, sc.demand, sc.stock), backend="scipy")
        if r.status == "infeasible":
            bad.append(sc)
        elif not r.ok:
            raise RuntimeError(f"{sc.name}: статус {r.status} — это не несовместность")
    print(f"Несовместных сценариев: {len(bad)} -> {[s.name for s in bad]}\n")
    if not bad:
        print("Все сценарии совместны — диагностировать нечего.")
        return

    all_rows, all_plans, all_comp, all_hist, all_iis, all_del = [], [], [], [], [], []
    for sc in bad:
        rows, plans, comp, hist, dlog, names = analyze(
            inst, sc, args.penalty_mult, args.algorithm)
        all_rows += rows
        all_plans += plans
        all_comp += comp.to_dict("records")
        for r in hist.to_dict("records"):
            r["scenario"] = sc.name
            all_hist.append(r)
        for r in dlog.to_dict("records"):
            r["scenario"] = sc.name
            all_del.append(r)
        for nm in names:
            all_iis.append({"scenario": sc.name, "row": nm, "in_iis": True})

    rep = pd.DataFrame(all_rows)
    rep.to_csv(C.OUT_DIR / "elastic_repairs.csv", index=False)
    pd.DataFrame(all_plans).to_csv(C.OUT_DIR / "elastic_repaired_plans.csv", index=False)
    pd.DataFrame(all_comp).to_csv(C.OUT_DIR / "elastic_comparison.csv", index=False)
    pd.DataFrame(all_hist).to_csv(C.OUT_DIR / "elastic_filter_history.csv", index=False)
    pd.DataFrame(all_iis).to_csv(C.OUT_DIR / "elastic_iis.csv", index=False)
    pd.DataFrame(all_del).to_csv(C.OUT_DIR / "elastic_deletion_log.csv", index=False)

    print("\n" + "=" * 78)
    print("СВОДКА ПО РЕМОНТАМ:")
    print(rep[["scenario", "scheme", "elastic_objective", "repair_cost_rub",
               "short_parts", "buy_pipes", "phase2_waste_m", "metal_left_m"]]
          .to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        m = rep[rep.scheme == "money"]
        axes[0].bar(m.scenario, m.repair_cost_rub, color="#4c72b0")
        axes[0].set_ylabel("Стоимость минимального ремонта, руб")
        axes[0].set_title("Смешанный ремонт (схема money)")
        cmp_df = pd.DataFrame(all_comp)
        cmp_df = cmp_df[cmp_df.option.isin(["buy_only", "cancel_only"])]
        for j, (sc_name, grp) in enumerate(cmp_df.groupby("scenario")):
            axes[1].bar(np.arange(2) + 0.35 * j - 0.175, grp.cost_rub,
                        width=0.35, label=sc_name)
        axes[1].set_xticks([0, 1])
        axes[1].set_xticklabels(["только докупка", "только отмена"])
        axes[1].set_ylabel("руб")
        axes[1].set_title(f"Что дешевле (неустойка k = {args.penalty_mult:g})")
        axes[1].legend(fontsize=8)
        fig.suptitle(f"ЛР-1, вариант {C.VARIANT}: восстановление допустимости")
        fig.tight_layout()
        fig.savefig(C.OUT_DIR / "elastic_repair.png", dpi=150)
        print(f"\nГрафик: {C.OUT_DIR / 'elastic_repair.png'}")
    except Exception as exc:
        print("график не построен:", exc)

    print(f"Таблицы: {C.OUT_DIR / 'elastic_repairs.csv'}, elastic_comparison.csv, "
          f"elastic_filter_history.csv, elastic_iis.csv, elastic_deletion_log.csv, "
          f"elastic_repaired_plans.csv")


if __name__ == "__main__":
    main()
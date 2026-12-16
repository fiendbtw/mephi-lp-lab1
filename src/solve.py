"""Обёртка над HiGHS: два интерфейса (highspy и scipy), одна структура результата."""
from dataclasses import dataclass, field
from pathlib import Path
import time

import numpy as np

from .model import LPModel

STATUS_HELP = {
    "optimal": "Найден глобальный оптимум ЛП. Значение цели — точная нижняя граница "
               "для всех допустимых планов (математическая гарантия).",
    "infeasible": "Допустимых планов нет: ограничения противоречат друг другу. "
                  "Нужно найти конфликтующий набор (эластичный фильтр / сертификат "
                  "Фаркаша) и ослабить конкретное ограничение, а не подбирать числа.",
    "unbounded": "Цель не ограничена снизу на допустимом множестве. Для нашей задачи "
                 "это признак ошибки модели (потеряно ограничение или неверный знак), "
                 "а не свойства предметной области.",
    "time_limit": "Останов по лимиту времени: это НЕ оптимум. Годен только как "
                  "допустимый план с оценкой зазора; для отчёта лимит надо поднять.",
    "other": "См. текст статуса солвера; результат использовать нельзя до выяснения причины.",
}


@dataclass
class SolveResult:
    backend: str
    algorithm: str
    status: str
    status_text: str
    objective: float
    x: np.ndarray
    row_value: np.ndarray
    row_dual: np.ndarray
    col_dual: np.ndarray
    iterations: int
    wall_time: float
    solver_version: str = ""
    log_path: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "optimal"


def _map_inf(values, inf_const):
    """NumPy-бесконечности -> константа бесконечности HiGHS."""
    return [(-inf_const if v == -np.inf else (inf_const if v == np.inf else float(v)))
            for v in values]


def _solve_highspy(model, algorithm, log_path, time_limit, presolve, threads, console):
    import highspy

    h = highspy.Highs()
    h.setOptionValue("output_flag", True)
    h.setOptionValue("log_to_console", bool(console))   # лог в терминал (можно выключить)
    h.setOptionValue("log_file", str(log_path))         # и всегда в файл (ТЗ п.1.3.5)
    h.setOptionValue("threads", int(threads))           # 1 поток -> воспроизводимость
    h.setOptionValue("random_seed", 0)
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("presolve", presolve)
    h.setOptionValue("solver", "ipm" if algorithm == "ipm" else "simplex")
    h.setOptionValue("primal_feasibility_tolerance", 1e-9)
    h.setOptionValue("dual_feasibility_tolerance", 1e-9)

    Acsc = model.A.tocsc()
    lp = highspy.HighsLp()
    lp.num_col_ = model.n
    lp.num_row_ = model.m
    lp.col_cost_ = model.c.tolist()
    lp.col_lower_ = _map_inf(model.col_lower, highspy.kHighsInf)
    lp.col_upper_ = _map_inf(model.col_upper, highspy.kHighsInf)
    lp.row_lower_ = _map_inf(model.row_lower, highspy.kHighsInf)
    lp.row_upper_ = _map_inf(model.row_upper, highspy.kHighsInf)
    lp.sense_ = (highspy.ObjSense.kMaximize if model.sense == "max"
                 else highspy.ObjSense.kMinimize)
    lp.offset_ = 0.0
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = Acsc.indptr.tolist()
    lp.a_matrix_.index_ = Acsc.indices.tolist()
    lp.a_matrix_.value_ = Acsc.data.tolist()
    h.passModel(lp)

    t0 = time.perf_counter()
    h.run()
    wall = time.perf_counter() - t0

    st = h.getModelStatus()
    text = h.modelStatusToString(st)
    if st == highspy.HighsModelStatus.kOptimal:
        status = "optimal"
    elif st == highspy.HighsModelStatus.kInfeasible:
        status = "infeasible"
    elif st in (highspy.HighsModelStatus.kUnbounded,
                highspy.HighsModelStatus.kUnboundedOrInfeasible):
        status = "unbounded"
    elif st == highspy.HighsModelStatus.kTimeLimit:
        status = "time_limit"
    else:
        status = "other"

    try:
        version = h.version()
    except Exception:
        version = "highspy"
    info = h.getInfo()
    iters = int(info.ipm_iteration_count if algorithm == "ipm"
                else info.simplex_iteration_count)

    if status != "optimal":
        return SolveResult("highspy", algorithm, status, text, float("nan"),
                           np.zeros(model.n), np.zeros(model.m), np.zeros(model.m),
                           np.zeros(model.n), iters, wall, version, str(log_path))

    sol = h.getSolution()
    return SolveResult("highspy", algorithm, status, text,
                       float(info.objective_function_value),
                       np.array(sol.col_value, float),
                       np.array(sol.row_value, float),
                       np.array(sol.row_dual, float),
                       np.array(sol.col_dual, float),
                       iters, wall, version, str(log_path))


def _solve_scipy(model, algorithm, time_limit, presolve="on"):
    from scipy.optimize import linprog
    import scipy

    eq = model.is_equality()
    method = "highs-ipm" if algorithm == "ipm" else "highs-ds"
    t0 = time.perf_counter()
    res = linprog(model.c,
                  A_ub=model.A[~eq], b_ub=model.row_upper[~eq],
                  A_eq=model.A[eq], b_eq=model.row_upper[eq],
                  bounds=list(zip(model.col_lower.tolist(), model.col_upper.tolist())),
                  method=method,
                  options={"time_limit": float(time_limit),
                           "presolve": presolve == "on"})
    wall = time.perf_counter() - t0
    status = {0: "optimal", 2: "infeasible", 3: "unbounded",
              4: "other"}.get(res.status, "other")

    row_dual = np.zeros(model.m)
    if status == "optimal":
        row_dual[eq] = res.eqlin.marginals
        row_dual[~eq] = res.ineqlin.marginals
        x = np.asarray(res.x, float)
        row_value = model.A @ x
        col_dual = (np.asarray(res.lower.marginals, float)
                    + np.asarray(res.upper.marginals, float))
        obj = float(res.fun)
    else:
        x = np.zeros(model.n); row_value = np.zeros(model.m)
        col_dual = np.zeros(model.n); obj = float("nan")
    return SolveResult("scipy", algorithm, status, res.message, obj, x, row_value,
                       row_dual, col_dual, int(res.nit), wall,
                       f"scipy {scipy.__version__} / HiGHS")


def solve(model: LPModel, algorithm: str = "simplex", backend: str = "highspy",
          log_path: Path = None, time_limit: float = 60.0,
          presolve: str = "on", threads: int = 1, console: bool = True) -> SolveResult:
    if backend == "highspy":
        if log_path is None:
            raise ValueError("для highspy нужен путь к файлу лога")
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        return _solve_highspy(model, algorithm, Path(log_path), time_limit,
                              presolve, threads, console)
    if backend == "scipy":
        return _solve_scipy(model, algorithm, time_limit, presolve)
    raise ValueError(f"неизвестный backend: {backend}")


def explain_status(res: SolveResult) -> str:
    return STATUS_HELP.get(res.status, STATUS_HELP["other"])
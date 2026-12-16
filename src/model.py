"""Построение ЛП-модели: min c^T x, row_lower <= A x <= row_upper, x >= 0."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .data_io import Instance

INF = np.inf


@dataclass
class LPModel:
    c: np.ndarray
    A: sparse.csc_matrix
    row_lower: np.ndarray
    row_upper: np.ndarray
    row_names: list
    col_names: list
    objective_name: str
    objective_unit: str
    col_lower: np.ndarray = None     
    col_upper: np.ndarray = None     
    sense: str = "min"                

    def __post_init__(self):
        if self.col_lower is None:
            self.col_lower = np.zeros(self.A.shape[1])
        if self.col_upper is None:
            self.col_upper = np.full(self.A.shape[1], INF)

    @property
    def n(self) -> int:
        return self.A.shape[1]

    @property
    def m(self) -> int:
        return self.A.shape[0]

    def is_equality(self) -> np.ndarray:
        return self.row_lower == self.row_upper


def build_model(inst: Instance, demand=None, stock=None,
                objective: str = "waste") -> LPModel:
    """demand/stock=None -> базовый сценарий; иначе подменяем правые части."""
    d = inst.d if demand is None else np.asarray(demand, float) 
    s = inst.stock if stock is None else np.asarray(stock, float)
    n = inst.n_patterns

    if objective == "waste":
        c = inst.waste_mm.astype(float); unit, name = "мм", "суммарный отход"
    elif objective == "cost":
        c = inst.price[inst.pipe_type].astype(float); unit, name = "руб", "стоимость труб"
    elif objective == "pipes":
        c = np.ones(n); unit, name = "шт", "число труб"
    else:
        raise ValueError(f"неизвестная цель: {objective}")

    # блок равенств спроса: A^T x = d   (6 строк)
    D = sparse.csr_matrix(inst.A.T.astype(float))
    # блок наличия: сумма x по каждому типу <= s_t   (5 строк)
    S = sparse.csr_matrix((np.ones(n), (inst.pipe_type, np.arange(n))),
                          shape=(inst.n_types, n))
    A = sparse.vstack([D, S], format="csc")

    row_lower = np.concatenate([d.astype(float), np.full(inst.n_types, -INF)])
    row_upper = np.concatenate([d.astype(float), s.astype(float)])
    row_names = ([f"demand_{i}" for i in range(inst.n_orders)]
                 + [f"stock_{t}" for t in range(inst.n_types)])
    col_names = [f"x_{p}" for p in range(n)]
    return LPModel(c, A, row_lower, row_upper, row_names, col_names, name, unit)
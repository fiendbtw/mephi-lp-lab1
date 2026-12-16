"""Загрузка данных варианта. Этот модуль ничего не знает о солвере."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class Instance:
    pipes: pd.DataFrame
    orders: pd.DataFrame
    patterns: pd.DataFrame
    meta: dict
    L: np.ndarray          # (5,)  длина трубы, мм
    price: np.ndarray      # (5,)  цена трубы, руб
    stock: np.ndarray      # (5,)  наличие, шт
    l: np.ndarray          # (6,)  длина детали, мм
    d: np.ndarray          # (6,)  спрос, шт
    A: np.ndarray          # (909, 6) деталей из одной трубы, шт
    waste_mm: np.ndarray   # (909,) отход трубы, мм
    parts: np.ndarray      # (909,) деталей в паттерне, шт
    pipe_type: np.ndarray  # (909,) тип трубы

    @property
    def n_types(self) -> int:
        return len(self.L)

    @property
    def n_orders(self) -> int:
        return len(self.l)

    @property
    def n_patterns(self) -> int:
        return len(self.A)


def load_instance(data_dir: Path = C.DATA_DIR) -> Instance:
    data_dir = Path(data_dir)
    pipes = pd.read_csv(data_dir / "pipes.csv")
    orders = pd.read_csv(data_dir / "orders.csv")
    patterns = pd.read_csv(data_dir / "patterns.csv")
    meta = json.loads((data_dir / "params.json").read_text(encoding="utf-8"))

    if meta["seed"] != C.SEED or meta["variant"] != C.VARIANT:
        raise ValueError("данные не от того варианта/seed — перегенерируйте")

    L = pipes["length_mm"].to_numpy(np.int64)
    price = pipes["price_rub"].to_numpy(float)
    stock = pipes["stock_qty"].to_numpy(np.int64)
    l = orders["length_mm"].to_numpy(np.int64)
    d = orders["demand_qty"].to_numpy(np.int64)
    a_cols = [f"a_{i}" for i in range(len(orders))]
    A = patterns[a_cols].to_numpy(np.int64)
    waste = patterns["waste_mm"].to_numpy(np.int64)
    parts = patterns["parts"].to_numpy(np.int64)
    ptype = patterns["pipe_type"].to_numpy(np.int64)

    # --- контроль целостности данных: целочисленный, без солвера ---
    assert len(L) == 5 and len(l) == 6, "масштаб не соответствует варианту 19"
    assert l.max() <= L.min(), "деталь не влезает в короткую трубу"
    assert (d > 0).all() and (stock >= 0).all()
    assert np.array_equal(parts, A.sum(axis=1))
    assert np.array_equal(waste, L[ptype] - A @ l), "отход в CSV не сходится с длинами"
    assert (A @ (l + C.KERF_MM) <= L[ptype] + C.KERF_MM).all(), "недопустимый паттерн"
    assert (waste >= 0).all()

    return Instance(pipes, orders, patterns, meta, L, price, stock, l, d,
                    A, waste, parts, ptype)
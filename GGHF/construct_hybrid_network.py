"""Crop expression to the supplied hybrid network. Edges are not recomputed."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

_GGHF_DIR = Path(__file__).resolve().parent
_DATA_DIR = _GGHF_DIR / "data"
_NETWORK_PATH = _GGHF_DIR / "network" / "cor_network.csv"


def process() -> None:
    if not _NETWORK_PATH.exists():
        raise FileNotFoundError(f"Hybrid network not found: {_NETWORK_PATH}")

    expr = pd.read_csv(_DATA_DIR / "data.csv", index_col=0)
    expr.columns = expr.columns.astype(str).str.strip()
    network = pd.read_csv(_NETWORK_PATH, index_col=0)
    network.index = network.index.astype(str).str.strip()
    network.columns = network.columns.astype(str).str.strip()
    if list(network.index) != list(network.columns):
        raise ValueError("Row and column names of the hybrid network differ.")

    missing = [gene for gene in network.index if gene not in expr.columns]
    if missing:
        raise ValueError(
            f"Preprocessed expression is missing {len(missing)} network nodes, e.g. {missing[:8]}"
        )

    values = network.to_numpy(dtype=float)
    if values.shape[0] != 6000:
        raise ValueError(f"Hybrid network should have 6000 nodes, got {values.shape[0]}")
    if not np.array_equal(np.diag(values), np.ones(values.shape[0])):
        raise ValueError("Hybrid network diagonal is not 1.")
    if not np.array_equal(values, values.T):
        raise ValueError("Hybrid network is not symmetric.")

    expr_out = expr.loc[:, network.index]
    expr_out.index.name = "id"
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    expr_out.to_csv(_DATA_DIR / "data.csv")
    shutil.copy2(_NETWORK_PATH, _DATA_DIR / "cor_network.csv")

    off_diagonal = int((values > 0).sum() - values.shape[0])
    print(f"Hybrid network nodes: {values.shape[0]}; off-diagonal links: {off_diagonal}")
    print(f"Aligned expression: {expr_out.shape[0]} samples, {expr_out.shape[1]} genes")
    print(f"Wrote: {_DATA_DIR / 'data.csv'}, {_DATA_DIR / 'cor_network.csv'}")


if __name__ == "__main__":
    process()

"""Squared 2-Wasserstein distance on each neighborhood, divided by its size. Not called by the runner."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import sqrtm

SEED = 39
N_REF_PER_CLASS = 10

_GGHF_DIR = Path(__file__).resolve().parent
_DATA_DIR = _GGHF_DIR / "data"


def calc_w2_distance(mean_ref, mean_per, cov_ref, cov_per) -> float:
    cov_ref_sqrt = sqrtm(cov_ref)
    mix_cov = cov_ref_sqrt @ cov_per @ cov_ref_sqrt
    mix_cov_sqrt = sqrtm(mix_cov)
    mean_term = np.sum((mean_ref - mean_per) ** 2)
    cov_term = np.trace(cov_ref + cov_per - 2 * mix_cov_sqrt)
    return float(mean_term + max(float(np.real(cov_term)), 0.0))


def select_reference_cohorts(labels: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    nd_all = labels.index[labels["label"] == 0].astype(str).tolist()
    t2d_all = labels.index[labels["label"] == 2].astype(str).tolist()
    if len(nd_all) < N_REF_PER_CLASS or len(t2d_all) < N_REF_PER_CLASS:
        raise ValueError(f"Fewer than {N_REF_PER_CLASS} ND or T2D samples.")
    rng = np.random.default_rng(SEED)
    ref_nd = rng.choice(nd_all, size=N_REF_PER_CLASS, replace=False).tolist()
    ref_t2d = rng.choice(t2d_all, size=N_REF_PER_CLASS, replace=False).tolist()
    ref_union = set(ref_nd) | set(ref_t2d)
    test_ids = [str(sample_id) for sample_id in labels.index if str(sample_id) not in ref_union]
    return ref_nd, ref_t2d, test_ids


def gene_neighbors(network: np.ndarray) -> list[list[int]]:
    neighbors = []
    for row in network:
        neighbors.append([i for i, value in enumerate(row) if value == 1])
    return neighbors


def distance_against_reference(
    expression: pd.DataFrame,
    network: np.ndarray,
    neighbors: list[list[int]],
    ref_ids: list[str],
    test_ids: list[str],
) -> pd.DataFrame:
    genes = list(expression.columns)
    ref = expression.loc[ref_ids]
    mean_ref = ref.mean(axis=0).to_numpy()
    cov_ref = np.cov(ref.to_numpy(), rowvar=False) * network
    rows = []
    for sample_id in test_ids:
        mixed = pd.concat([ref, expression.loc[[sample_id]]])
        mean_per = mixed.mean(axis=0).to_numpy()
        cov_per = np.cov(mixed.to_numpy(), rowvar=False) * network
        values = []
        for local_ids in neighbors:
            if not local_ids:
                values.append(np.nan)
                continue
            idx = np.array(local_ids)
            local = calc_w2_distance(
                mean_ref[idx],
                mean_per[idx],
                cov_ref[np.ix_(idx, idx)],
                cov_per[np.ix_(idx, idx)],
            )
            values.append(local / len(local_ids))
        rows.append(values)
        print(f"Sample: {sample_id}")
    result = pd.DataFrame(rows, index=test_ids, columns=[f"{gene}_DNB" for gene in genes])
    result.index.name = "id"
    return result


def write_reference_ids(ref_nd: list[str], ref_t2d: list[str]) -> None:
    frame = pd.DataFrame(
        {
            "id": ref_nd + ref_t2d,
            "reference": ["ND"] * len(ref_nd) + ["T2D"] * len(ref_t2d),
        }
    )
    frame.to_csv(_DATA_DIR / "reference_ids.csv", index=False)


def process() -> None:
    expression = pd.read_csv(_DATA_DIR / "data.csv", index_col=0)
    labels = pd.read_csv(_DATA_DIR / "label.csv", index_col=0)
    labels["label"] = labels["label"].astype(int)
    network_df = pd.read_csv(_DATA_DIR / "cor_network.csv", index_col=0)
    common = [gene for gene in network_df.index.astype(str) if gene in expression.columns]
    expression = expression.loc[:, common]
    network = network_df.loc[common, common].to_numpy()
    neighbors = gene_neighbors(network)
    ref_nd, ref_t2d, test_ids = select_reference_cohorts(labels)
    write_reference_ids(ref_nd, ref_t2d)
    print(f"Reference set (seed={SEED}), {N_REF_PER_CLASS} per class")
    print("ND reference:", ref_nd)
    print("T2D reference:", ref_t2d)
    print("Test samples:", len(test_ids))

    print("Computing: test samples vs ND reference")
    distance_against_reference(expression, network, neighbors, ref_nd, test_ids).to_csv(
        _DATA_DIR / "distance_to_ND_result.csv"
    )
    print("Computing: test samples vs T2D reference")
    distance_against_reference(expression, network, neighbors, ref_t2d, test_ids).to_csv(
        _DATA_DIR / "distance_to_T2D_result.csv"
    )
    print(f"Wrote: {_DATA_DIR / 'distance_to_ND_result.csv'}")
    print(f"Wrote: {_DATA_DIR / 'distance_to_T2D_result.csv'}")


if __name__ == "__main__":
    process()

"""Leave-one-out within the reference set, for the robust-z null. Not called by the runner."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from calc_distance import (
    distance_against_reference,
    gene_neighbors,
    select_reference_cohorts,
)

_DATA_DIR = Path(__file__).resolve().parent / "data"


def loo_distances(expression: pd.DataFrame, network, neighbors, cohort_ids: list[str], name: str) -> pd.DataFrame:
    rows = []
    for i, held_out in enumerate(cohort_ids, start=1):
        ref_ids = [sample_id for sample_id in cohort_ids if sample_id != held_out]
        print(f"[{name}] LOO {i}/{len(cohort_ids)}: held-out={held_out}, ref_n={len(ref_ids)}")
        one = distance_against_reference(expression, network, neighbors, ref_ids, [held_out])
        rows.append(one)
    return pd.concat(rows, axis=0).reindex(cohort_ids)


def process() -> None:
    expression = pd.read_csv(_DATA_DIR / "data.csv", index_col=0)
    labels = pd.read_csv(_DATA_DIR / "label.csv", index_col=0)
    labels["label"] = labels["label"].astype(int)
    network_df = pd.read_csv(_DATA_DIR / "cor_network.csv", index_col=0)
    common = [gene for gene in network_df.index.astype(str) if gene in expression.columns]
    expression = expression.loc[:, common]
    network = network_df.loc[common, common].to_numpy()
    neighbors = gene_neighbors(network)
    ref_nd, ref_t2d, _ = select_reference_cohorts(labels)

    loo_distances(expression, network, neighbors, ref_nd, "ND").to_csv(
        _DATA_DIR / "distance_ref_ND_loo_result.csv"
    )
    loo_distances(expression, network, neighbors, ref_t2d, "T2D").to_csv(
        _DATA_DIR / "distance_ref_T2D_loo_result.csv"
    )
    print(f"Wrote: {_DATA_DIR / 'distance_ref_ND_loo_result.csv'}")
    print(f"Wrote: {_DATA_DIR / 'distance_ref_T2D_loo_result.csv'}")


if __name__ == "__main__":
    process()
